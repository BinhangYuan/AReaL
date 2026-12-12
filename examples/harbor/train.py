# SPDX-License-Identifier: Apache-2.0
"""GRPO/PPO training entrypoint for Harbor tasks using AReaL's proxy workflow."""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

from examples.harbor.dataset import (
    build_hf_dataset,
    load_harbor_task_records,
    load_manifest_ordered_tasks,
    prebuild_docker_images,
    split_task_records,
)
from examples.harbor.ppo_config import HarborPPOConfig
from examples.harbor.workflow import validate_harbor_runtime_config

from areal.api.cli_args import load_expr_config
from areal.utils import logging

logger = logging.getLogger("HarborTrain")

WORKFLOW_PATH = "examples.harbor.workflow.HarborAgentWorkflow"


def main(args: list[str]) -> None:
    from areal import PPOTrainer

    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

    config, _ = load_expr_config(args, HarborPPOConfig)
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
    elif harbor_cfg.val_split_ratio > 0.0:
        train_records, eval_records = split_task_records(
            train_records,
            val_split_ratio=harbor_cfg.val_split_ratio,
            seed=config.seed,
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

    # When a manifest defines exact row order for reproducible DistributedSampler
    # shuffling, preserve exact dataset length unless min_train_items is explicit.
    if harbor_cfg.manifest_parquet:
        min_train_items = harbor_cfg.min_train_items
    else:
        min_train_items = harbor_cfg.min_train_items or config.train_dataset.batch_size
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
    workflow_kwargs = dict(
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

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow=WORKFLOW_PATH,
            workflow_kwargs=workflow_kwargs,
            eval_workflow=WORKFLOW_PATH if valid_dataset is not None else None,
            eval_workflow_kwargs=eval_workflow_kwargs,
            dynamic_filter_fn=config.should_accept_fn,
            dynamic_filter_kwargs=config.should_accept_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
