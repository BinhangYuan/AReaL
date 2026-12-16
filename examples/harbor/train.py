# SPDX-License-Identifier: Apache-2.0
"""GRPO/PPO training entrypoint for Harbor tasks using AReaL's proxy workflow."""

from __future__ import annotations

import asyncio
import functools
import logging as stdlib_logging
import os
import secrets
import sys
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from examples.harbor.dataset import (
    build_hf_dataset,
    check_train_eval_overlap,
    load_harbor_task_records,
    load_manifest_ordered_tasks,
    prebuild_docker_images,
    split_task_records,
)
from examples.harbor.workflow import validate_harbor_runtime_config

try:
    from areal.utils import logging as areal_logging

    logger = areal_logging.getLogger("HarborTrain")
except Exception:
    logger = stdlib_logging.getLogger("HarborTrain")

WORKFLOW_PATH = "examples.harbor.workflow.HarborAgentWorkflow"


def validate_dynamic_filter_config(
    should_accept_fn: str | None,
    n_samples: int,
) -> None:
    """Reject incompatible ``should_accept_fn`` / ``gconfig.n_samples`` combinations."""
    if (
        should_accept_fn
        and should_accept_fn.strip().endswith("filter_mixed_reward_group")
        and int(n_samples) < 2
    ):
        raise ValueError(
            "filter_mixed_reward_group requires gconfig.n_samples >= 2 so groups "
            f"can exhibit mixed reward outcomes, got n_samples={n_samples}."
        )


class CollectionStallWatchdog:
    """Driver-side watchdog armed strictly during ``prepare_batch`` collection.

    Polls ``staleness_manager.get_stats().accepted`` locally (zero RPCs) using a
    monotonic clock and resets its deadline on every accepted training group.
    If no group is accepted for ``max_stall_seconds``, triggers
    ``dispatcher.fail(RuntimeError(...))`` to wake the blocked collector cleanly.
    """

    def __init__(
        self,
        *,
        staleness_manager: Any,
        dispatcher: Any,
        max_stall_seconds: float,
        poll_interval_seconds: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._staleness_manager = staleness_manager
        self._dispatcher = dispatcher
        self._max_stall_seconds = float(max_stall_seconds)
        self._poll_interval_seconds = float(poll_interval_seconds)
        self._clock = clock
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.triggered = False
        self.trigger_error: RuntimeError | None = None

    def _run_loop(self) -> None:
        baseline = self._staleness_manager.get_stats()
        last_accepted = int(baseline.accepted)
        last_progress = self._clock()
        wait_step = min(
            self._poll_interval_seconds,
            max(0.01, self._max_stall_seconds / 4.0),
        )

        while not self._stop_event.wait(wait_step):
            stats = self._staleness_manager.get_stats()
            accepted = int(stats.accepted)
            now = self._clock()
            if accepted > last_accepted:
                last_accepted = accepted
                last_progress = now
                continue

            elapsed = now - last_progress
            if elapsed >= self._max_stall_seconds:
                err = RuntimeError(
                    "Harbor training batch collection stalled for "
                    f"{elapsed:.1f}s (limit={self._max_stall_seconds:.1f}s) "
                    "without accepting a training group "
                    f"(accepted={stats.accepted}, rejected={stats.rejected}, "
                    f"running={stats.running}, enqueued={stats.enqueued})."
                )
                self.triggered = True
                self.trigger_error = err
                logger.error("%s", err)
                self._dispatcher.fail(err)
                return

    def __enter__(self) -> CollectionStallWatchdog:
        if self._max_stall_seconds > 0:
            self._thread = threading.Thread(
                target=self._run_loop,
                name="harbor-collection-stall-watchdog",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


def install_collection_stall_watchdog(
    trainer: Any,
    *,
    max_stall_seconds: float,
    poll_interval_seconds: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Wrap ``trainer.actor.prepare_batch`` so the watchdog runs only during collection.

    Evaluation rollouts and model weight updates never arm the watchdog.
    Returns a state dict holding ``last_watchdog`` and ``restore()``.
    """
    state: dict[str, Any] = {
        "last_watchdog": None,
        "armed_calls": 0,
    }
    if max_stall_seconds <= 0:
        state["restore"] = lambda: None
        return state

    original_prepare_batch = trainer.actor.prepare_batch

    @functools.wraps(original_prepare_batch)
    def _guarded_prepare_batch(*args: Any, **kwargs: Any) -> Any:
        watchdog = CollectionStallWatchdog(
            staleness_manager=trainer.rollout.staleness_manager,
            dispatcher=trainer.rollout.dispatcher,
            max_stall_seconds=max_stall_seconds,
            poll_interval_seconds=poll_interval_seconds,
            clock=clock,
        )
        state["last_watchdog"] = watchdog
        state["armed_calls"] += 1
        with watchdog:
            return original_prepare_batch(*args, **kwargs)

    trainer.actor.prepare_batch = _guarded_prepare_batch

    def _restore() -> None:
        trainer.actor.prepare_batch = original_prepare_batch

    state["restore"] = _restore
    return state


def resolve_min_train_items(
    num_records: int,
    *,
    manifest: bool,
    min_train_items: int,
    batch_size: int,
    drop_last: bool,
) -> int:
    """Preserve manifest indices and reject an empty training dataloader."""
    minimum = min_train_items or (0 if manifest else batch_size)
    if drop_last and max(num_records, minimum) < batch_size:
        raise ValueError(
            f"Harbor has {num_records} training rows with harbor.min_train_items="
            f"{minimum}, below train_dataset.batch_size={batch_size}. With "
            "drop_last=true no batch would be produced. Reduce the batch size "
            "or explicitly raise harbor.min_train_items to allow cyclic padding."
        )
    return minimum


def main(args: list[str]) -> None:
    from examples.harbor.ppo_config import HarborPPOConfig

    from areal import PPOTrainer
    from areal.api.cli_args import load_expr_config

    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

    config, _ = load_expr_config(args, HarborPPOConfig)
    validate_dynamic_filter_config(
        config.should_accept_fn,
        config.gconfig.n_samples,
    )
    if (
        config.rollout.agent is not None
        and config.rollout.agent.mode != "online"
        and config.rollout.agent.admin_api_key == "areal-admin-key"
    ):
        config.rollout.agent.admin_api_key = f"harbor-{secrets.token_urlsafe(24)}"
    harbor_cfg = config.harbor
    validate_harbor_runtime_config(
        harbor_cfg,
        sampling_temperature=config.actor.temperature,
    )

    if (
        config.actor.mb_spec.max_tokens_per_mb is not None
        and config.gconfig.max_tokens is not None
        and config.actor.mb_spec.max_tokens_per_mb < config.gconfig.max_tokens
    ):
        logger.warning(
            "actor.mb_spec.max_tokens_per_mb (%d) is smaller than gconfig.max_tokens "
            "(%d); long trajectories may fail micro-batch packing.",
            config.actor.mb_spec.max_tokens_per_mb,
            config.gconfig.max_tokens,
        )

    train_source = harbor_cfg.dataset_source or config.train_dataset.path
    if not train_source:
        raise ValueError(
            "Specify a Harbor task directory or registry dataset via "
            "harbor.dataset_source (or train_dataset.path)."
        )

    if harbor_cfg.manifest_parquet:
        train_records = load_manifest_ordered_tasks(
            harbor_cfg.manifest_parquet,
            train_source,
            task_column=harbor_cfg.manifest_task_column,
        )
    else:
        train_records = load_harbor_task_records(
            train_source,
            source_type=harbor_cfg.source_type,
            cache_dir=harbor_cfg.registry_cache_dir or None,
        )

    eval_records: list[dict] = []
    eval_source = harbor_cfg.eval_dataset_source or (
        config.valid_dataset.path if config.valid_dataset is not None else ""
    )
    if eval_source:
        eval_source_type = (
            "local"
            if Path(eval_source).expanduser().exists()
            else harbor_cfg.source_type
        )
        eval_records = load_harbor_task_records(
            eval_source,
            source_type=eval_source_type,
            cache_dir=harbor_cfg.registry_cache_dir or None,
        )
        check_train_eval_overlap(train_records, eval_records)
    elif harbor_cfg.val_split_ratio > 0.0:
        train_records, eval_records = split_task_records(
            train_records,
            val_split_ratio=harbor_cfg.val_split_ratio,
            seed=config.seed,
        )

    min_train_items = resolve_min_train_items(
        len(train_records),
        manifest=bool(harbor_cfg.manifest_parquet),
        min_train_items=harbor_cfg.min_train_items,
        batch_size=config.train_dataset.batch_size,
        drop_last=config.train_dataset.drop_last,
    )
    if (
        harbor_cfg.prebuild_images
        and harbor_cfg.environment_type.strip().lower() == "docker"
    ):
        logger.info("Pre-building Docker images before starting PPOTrainer ...")
        asyncio.run(
            prebuild_docker_images(
                train_records + eval_records,
                concurrency=harbor_cfg.prebuild_concurrency,
                timeout_sec=harbor_cfg.prebuild_timeout_sec,
            )
        )

    train_dataset = build_hf_dataset(train_records, min_items=min_train_items)
    valid_dataset = build_hf_dataset(eval_records) if eval_records else None

    logger.info(
        "Prepared Harbor datasets: %d train rows (%d unique tasks), %d eval rows",
        len(train_dataset),
        len(train_records),
        len(valid_dataset) if valid_dataset is not None else 0,
    )

    trials_root = harbor_cfg.trials_root or os.path.join(
        config.cluster.fileroot,
        config.experiment_name,
        config.trial_name,
        "harbor_trials",
    )

    harbor_cfg_dict = asdict(harbor_cfg)
    # Use a fresh identity even when restarting the same experiment on warm workers.
    run_key = f"{config.experiment_name}/{config.trial_name}/{secrets.token_hex(8)}"
    workflow_kwargs = dict(
        run_key=run_key,
        harbor_config=harbor_cfg_dict,
        gen_args=dict(
            temperature=config.gconfig.temperature,
            top_p=config.gconfig.top_p,
            max_completion_tokens=config.gconfig.max_new_tokens,
        ),
        trials_root=trials_root,
    )

    eval_gconfig = config.eval_gconfig or config.gconfig
    eval_temperature = 0.0 if eval_gconfig.greedy else eval_gconfig.temperature
    eval_workflow_kwargs = dict(
        harbor_config=harbor_cfg_dict,
        gen_args=dict(
            temperature=eval_temperature,
            top_p=eval_gconfig.top_p,
            max_completion_tokens=eval_gconfig.max_new_tokens,
        ),
        trials_root=os.path.join(trials_root, "eval"),
    )

    dynamic_filter_kwargs = dict(config.should_accept_kwargs or {})
    if (
        config.should_accept_fn
        and config.should_accept_fn.strip().endswith("filter_mixed_reward_group")
        and "run_key" not in dynamic_filter_kwargs
    ):
        dynamic_filter_kwargs["run_key"] = run_key

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        watchdog_handle = install_collection_stall_watchdog(
            trainer,
            max_stall_seconds=harbor_cfg.max_collection_stall_seconds,
        )
        try:
            trainer.train(
                workflow=WORKFLOW_PATH,
                workflow_kwargs=workflow_kwargs,
                eval_workflow=WORKFLOW_PATH if valid_dataset is not None else None,
                eval_workflow_kwargs=eval_workflow_kwargs,
                dynamic_filter_fn=config.should_accept_fn,
                dynamic_filter_kwargs=dynamic_filter_kwargs,
            )
        finally:
            watchdog_handle["restore"]()


if __name__ == "__main__":
    main(sys.argv[1:])
