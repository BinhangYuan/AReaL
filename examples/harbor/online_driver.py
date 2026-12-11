# SPDX-License-Identifier: Apache-2.0
"""Decoupled driver for running Harbor trials against AReaL's online proxy mode.

Start an AReaL trainer with ``rollout.agent.mode=online`` (e.g.
``examples/openclaw/train.py`` or ``examples/hermes/train.py``), note the printed
gateway URL, then run this driver from any CPU machine to submit concurrent
Harbor rollouts and report verifier rewards back to AReaL.
"""

from __future__ import annotations

import argparse
import asyncio
import logging as stdlib_logging
import os
import sys
import uuid
from typing import Any

import httpx

from examples.harbor.config import HarborConfig
from examples.harbor.dataset import load_harbor_task_records
from examples.harbor.workflow import (
    HarborAgentWorkflow,
    HarborModelFailureError,
    HarborSystemError,
)

try:
    from areal.utils import logging as areal_logging

    logger = areal_logging.getLogger("HarborOnlineDriver")
except Exception:
    logger = stdlib_logging.getLogger("HarborOnlineDriver")


class AReaLOnlineGatewayClient:
    """Async HTTP client for AReaL's online proxy session lifecycle endpoints."""

    def __init__(
        self,
        gateway_url: str,
        admin_api_key: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        retry_429_max_wait_sec: float = 120.0,
    ) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        self.admin_api_key = admin_api_key
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=60.0)
        self.retry_429_max_wait_sec = retry_429_max_wait_sec

    async def __aenter__(self) -> AReaLOnlineGatewayClient:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health_check(self) -> dict[str, Any]:
        resp = await self._client.get(f"{self.gateway_url}/health")
        resp.raise_for_status()
        return resp.json()

    async def start_session(self, task_id: str) -> tuple[str, str]:
        """Mint a per-trial ``(session_id, session_api_key)`` with 429 backoff."""
        url = f"{self.gateway_url}/rl/start_session"
        headers = {"Authorization": f"Bearer {self.admin_api_key}"}
        payload = {"task_id": task_id, "api_key": None}

        delay = 1.0
        elapsed = 0.0
        while True:
            resp = await self._client.post(url, json=payload, headers=headers)
            if resp.status_code == 429:
                if elapsed >= self.retry_429_max_wait_sec:
                    resp.raise_for_status()
                logger.info(
                    "Gateway capacity full (HTTP 429) for %s; retrying in %.1fs",
                    task_id,
                    delay,
                )
                await asyncio.sleep(delay)
                elapsed += delay
                delay = min(delay * 1.5, 10.0)
                continue
            resp.raise_for_status()
            data = resp.json()
            return str(data["session_id"]), str(data["api_key"])

    async def set_reward(
        self,
        session_api_key: str,
        reward: float,
        *,
        interaction_id: str | None = None,
    ) -> None:
        url = f"{self.gateway_url}/rl/set_reward"
        headers = {"Authorization": f"Bearer {session_api_key}"}
        payload: dict[str, Any] = {"reward": float(reward)}
        if interaction_id is not None:
            payload["interaction_id"] = interaction_id
        resp = await self._client.post(url, json=payload, headers=headers)
        resp.raise_for_status()

    async def end_session(self, session_api_key: str) -> None:
        url = f"{self.gateway_url}/rl/end_session"
        headers = {"Authorization": f"Bearer {session_api_key}"}
        resp = await self._client.post(url, json={}, headers=headers)
        resp.raise_for_status()


async def run_online_episode(
    gateway: AReaLOnlineGatewayClient,
    workflow: HarborAgentWorkflow,
    record: dict[str, Any],
) -> tuple[str, float | None, str | None]:
    """Execute one Harbor trial against the online gateway and report its reward."""
    task_id = str(record["task_id"])
    unique_task_id = f"{task_id}-{uuid.uuid4().hex[:8]}"

    session_id: str | None = None
    session_api_key: str | None = None
    reward: float | None = None
    error_reason: str | None = None
    try:
        session_id, session_api_key = await gateway.start_session(unique_task_id)
        computed_reward = await workflow.run(
            record,
            base_url=gateway.gateway_url,
            api_key=session_api_key,
            session_id=session_id,
        )
        try:
            await gateway.set_reward(session_api_key, computed_reward)
            reward = computed_reward
        except Exception as exc:
            error_reason = f"set_reward_failed:{type(exc).__name__}"
            logger.warning("Failed to report reward for %s: %s", unique_task_id, exc)
    except HarborModelFailureError as exc:
        error_reason = f"model_failure:{exc.exception_type or type(exc).__name__}"
        logger.warning("Harbor model failure for %s: %s", unique_task_id, exc)
        if session_api_key is not None:
            try:
                await gateway.set_reward(session_api_key, 0.0)
                reward = 0.0
            except Exception as report_exc:
                error_reason = f"set_reward_failed:{type(report_exc).__name__}"
                logger.warning(
                    "Failed to report zero reward for %s: %s",
                    unique_task_id,
                    report_exc,
                )
    except HarborSystemError as exc:
        error_reason = f"system_failure:{exc.exception_type or type(exc).__name__}"
        logger.warning(
            "Harbor system failure for %s (skipping reward): %s", unique_task_id, exc
        )
    except Exception as exc:
        error_reason = f"unexpected:{type(exc).__name__}"
        logger.warning("Unexpected error for %s: %s", unique_task_id, exc)
    finally:
        if session_api_key is not None:
            try:
                await gateway.end_session(session_api_key)
            except Exception as exc:
                logger.warning("Failed to end session %s: %s", session_id, exc)

    return task_id, reward, error_reason


async def run_online_loop(args: argparse.Namespace) -> None:
    records = load_harbor_task_records(
        args.dataset,
        source_type=args.source_type,
        cache_dir=args.registry_cache_dir or None,
    )

    harbor_cfg = HarborConfig(
        dataset_source=args.dataset,
        source_type=args.source_type,
        agent_name=args.agent,
        model_name=args.model,
        environment_type=args.env,
        max_concurrent_trials=args.concurrency,
        trial_timeout_sec=args.timeout,
        keep_trial_artifacts=args.keep_artifacts,
        proxy_public_base_url=args.proxy_public_base_url,
    )
    workflow = HarborAgentWorkflow(harbor_config=harbor_cfg)
    semaphore = asyncio.Semaphore(args.concurrency)

    if not args.admin_key:
        raise ValueError(
            "An admin API key is required for online proxy mode. Pass --admin-key "
            "or set AREAL_ADMIN_API_KEY to match rollout.agent.admin_api_key."
        )

    async with AReaLOnlineGatewayClient(args.gateway_url, args.admin_key) as gateway:
        health = await gateway.health_check()
        logger.info("Connected to AReaL online gateway: %s", health)

        async def _bounded_episode(rec: dict[str, Any]):
            async with semaphore:
                return await run_online_episode(gateway, workflow, rec)

        for epoch in range(args.epochs):
            raw_results = await asyncio.gather(
                *[_bounded_episode(r) for r in records],
                return_exceptions=True,
            )
            scored: list[float] = []
            for item in raw_results:
                if isinstance(item, BaseException):
                    logger.warning(
                        "Online episode raised unhandled exception: %s", item
                    )
                    continue
                _, rew, _ = item
                if rew is not None:
                    scored.append(rew)
            avg = sum(scored) / len(scored) if scored else 0.0
            logger.info(
                "Epoch %d/%d finished: %d/%d scored, mean_reward=%.4f",
                epoch + 1,
                args.epochs,
                len(scored),
                len(raw_results),
                avg,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gateway-url",
        required=True,
        help="Base URL of AReaL's online proxy gateway (e.g. http://host:8090).",
    )
    parser.add_argument(
        "--admin-key",
        default=os.environ.get("AREAL_ADMIN_API_KEY", ""),
        help=(
            "Admin API key matching rollout.agent.admin_api_key "
            "(defaults to AREAL_ADMIN_API_KEY env var)."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Local Harbor task directory or Harbor registry dataset spec.",
    )
    parser.add_argument(
        "--source-type",
        choices=["auto", "local", "registry"],
        default="auto",
    )
    parser.add_argument("--registry-cache-dir", default="")
    parser.add_argument("--agent", default="terminus-2")
    parser.add_argument("--model", default="")
    parser.add_argument("--env", default="docker")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument(
        "--keep-artifacts",
        choices=["none", "failed", "all"],
        default="failed",
    )
    parser.add_argument("--proxy-public-base-url", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_online_loop(args))


if __name__ == "__main__":
    main(sys.argv[1:])
