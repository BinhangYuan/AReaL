# SPDX-License-Identifier: Apache-2.0
"""CPU integration tests requiring AReaL. Only Harbor-specific tests need Harbor."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import yaml

# Ensure AReaL repo root is importable when running via `python -m unittest`.
_AREAL_ROOT = Path(__file__).resolve().parents[1]
if str(_AREAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_AREAL_ROOT))

from areal.api.cli_args import load_expr_config  # noqa: E402

try:
    import harbor.trial.trial as harbor_trial_mod
except ModuleNotFoundError as exc:
    # Only a missing top-level package is optional. Surface broken installations.
    if exc.name != "harbor":
        raise
    harbor_trial_mod = None  # type: ignore[assignment]

HAS_HARBOR = harbor_trial_mod is not None

if HAS_HARBOR:
    from examples.harbor.camel_harbor_agent import (  # noqa: E402
        CAMEL_TERMINAL_TOOL_SCHEMAS,
        CamelHarborAgent,
        detect_tool_call_parse_error,
    )
    from examples.harbor.tb1_pass_ratio_verifier import (  # noqa: E402
        TB1PassRatioVerifier,
        compute_pass_ratio_rewards,
        parse_pytest_stdout_pass_ratio,
    )
else:
    CAMEL_TERMINAL_TOOL_SCHEMAS = []  # type: ignore[assignment]
    CamelHarborAgent = None  # type: ignore[assignment]
    detect_tool_call_parse_error = None  # type: ignore[assignment]
    TB1PassRatioVerifier = None  # type: ignore[assignment]
    compute_pass_ratio_rewards = None  # type: ignore[assignment]
    parse_pytest_stdout_pass_ratio = None  # type: ignore[assignment]

from examples.harbor.config import HarborConfig  # noqa: E402
from examples.harbor.dataset import (  # noqa: E402
    discover_local_tasks,
    download_registry_tasks,
    load_harbor_task_records,
    load_manifest_ordered_tasks,
    normalize_task_records,
    prebuild_docker_images,
    split_task_records,
)
from examples.harbor.scripts.compare_tbench_alignment import (  # noqa: E402
    audit_rollouts,
    load_harbor_trial_rewards,
    load_rollout_records,
    write_audit_outputs,
)
from examples.harbor.workflow import (  # noqa: E402
    HarborAgentWorkflow,
    HarborModelFailureError,
    HarborSystemError,
    _build_agent_connection_fields,
    extract_reward,
    resolve_api_format,
    resolve_api_key_env_name,
    resolve_model_name,
    resolve_proxy_endpoint,
)


def _test_credential(case: unittest.TestCase, token: str) -> str:
    """Mirror the workflow's scoped registration for standalone config tests."""
    from examples.harbor.camel_harbor_agent import (
        register_ephemeral_credential,
        release_ephemeral_credential,
    )

    ref = register_ephemeral_credential(token)
    case.addCleanup(release_ephemeral_credential, ref)
    return ref


def _write_minimal_task(
    root: Path,
    name: str,
    *,
    difficulty: str = "easy",
    category: str = "coding",
    multi_step: bool = False,
) -> Path:
    task_dir = root / name
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    (task_dir / "tests" / "test.sh").write_text(
        "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n"
    )

    if multi_step:
        toml_body = (
            'schema_version = "1.1"\n'
            "[task]\n"
            f'name = "demo/{name}"\n'
            "[metadata]\n"
            f'difficulty = "{difficulty}"\n'
            f'category = "{category}"\n'
            "[[steps]]\n"
            'name = "step1"\n'
        )
    else:
        (task_dir / "instruction.md").write_text("Solve the task.\n")
        toml_body = (
            'version = "1.0"\n'
            "[metadata]\n"
            f'difficulty = "{difficulty}"\n'
            f'category = "{category}"\n'
        )
    (task_dir / "task.toml").write_text(toml_body)
    return task_dir


def _make_fake_trial_result(
    *,
    rewards: dict[str, float | int] | None = None,
    exception_type: str | None = None,
    exception_message: str = "boom",
) -> SimpleNamespace:
    now = datetime.now(UTC)
    timing = SimpleNamespace(started_at=now, finished_at=now + timedelta(seconds=1.5))
    verifier_result = SimpleNamespace(rewards=rewards) if rewards is not None else None
    exception_info = (
        SimpleNamespace(
            exception_type=exception_type,
            exception_message=exception_message,
        )
        if exception_type is not None
        else None
    )
    return SimpleNamespace(
        verifier_result=verifier_result,
        exception_info=exception_info,
        environment_setup=timing,
        agent_setup=timing,
        agent_execution=timing,
        verifier=timing,
    )


class TestHarborConfig(unittest.TestCase):
    def test_harbor_config_defaults_are_valid(self) -> None:
        cfg = HarborConfig()
        self.assertEqual(cfg.agent_name, "terminus-2")
        self.assertEqual(cfg.environment_type, "docker")
        self.assertEqual(cfg.keep_trial_artifacts, "failed")
        self.assertTrue(cfg.delete_environment)

    def test_harbor_config_rejects_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            HarborConfig(source_type="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HarborConfig(model_api_format="bedrock")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HarborConfig(keep_trial_artifacts="always")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HarborConfig(val_split_ratio=1.0)
        with self.assertRaises(ValueError):
            HarborConfig(val_split_ratio=-0.1)
        with self.assertRaises(ValueError):
            HarborConfig(max_concurrent_trials=0)
        with self.assertRaises(ValueError):
            HarborConfig(trial_timeout_sec=0)
        with self.assertRaises(ValueError):
            HarborConfig(reward_weights={"correctness": float("nan")})
        with self.assertRaises(ValueError):
            HarborConfig(reward_weights={"correctness": float("inf")})


class TestHarborDataset(unittest.IsolatedAsyncioTestCase):
    def test_discover_local_tasks_single_and_multi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t1 = _write_minimal_task(root, "alpha", difficulty="easy", category="math")
            _write_minimal_task(
                root, "beta", difficulty="hard", category="swe", multi_step=True
            )

            single = discover_local_tasks(t1)
            self.assertEqual(len(single), 1)
            self.assertEqual(single[0]["task_id"], "alpha")
            self.assertFalse(single[0]["has_steps"])

            all_tasks = discover_local_tasks(root)
            self.assertEqual(len(all_tasks), 2)
            by_dir = {r["task_dir_name"]: r for r in all_tasks}
            self.assertEqual(by_dir["alpha"]["difficulty"], "easy")
            self.assertEqual(by_dir["beta"]["task_id"], "demo/beta")
            self.assertTrue(by_dir["beta"]["has_steps"])

    def test_discover_local_tasks_on_harbor_cookbook_recipes_if_present(self) -> None:
        cookbook_recipes = (
            _AREAL_ROOT.parent / "harbor-cookbook" / "harbor_cookbook" / "recipes"
        )
        if not cookbook_recipes.is_dir():
            self.skipTest("Sibling harbor-cookbook checkout not present")
        records = discover_local_tasks(cookbook_recipes)
        names = {r["task_dir_name"] for r in records}
        self.assertIn("simple-task", names)
        self.assertIn("multi-reward", names)
        self.assertIn("multi-step", names)
        multi_step = next(r for r in records if r["task_dir_name"] == "multi-step")
        self.assertTrue(multi_step["has_steps"])

    def test_discover_local_tasks_errors_on_missing_or_empty_dir(self) -> None:
        with self.assertRaises(FileNotFoundError):
            discover_local_tasks("/nonexistent/path/to/harbor/tasks")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                discover_local_tasks(tmp)

    def test_split_and_normalize_task_records(self) -> None:
        records = [{"task_id": f"t{i}", "task_path": f"/tmp/t{i}"} for i in range(10)]
        train, val = split_task_records(records, val_split_ratio=0.2, seed=7)
        self.assertEqual(len(train), 8)
        self.assertEqual(len(val), 2)
        self.assertEqual(
            {r["task_id"] for r in train} | {r["task_id"] for r in val},
            {f"t{i}" for i in range(10)},
        )

        # Zero split keeps all records in train
        train_all, val_empty = split_task_records(records, val_split_ratio=0.0)
        self.assertEqual(len(train_all), 10)
        self.assertEqual(val_empty, [])

        # Padding + union schema normalization
        heterogeneous = [
            {"task_id": "a", "task_path": "/a"},
            {"task_id": "b", "task_path": "/b", "extra": "v"},
        ]
        padded = normalize_task_records(heterogeneous, min_items=5)
        self.assertEqual(len(padded), 5)
        for row in padded:
            self.assertEqual(set(row.keys()), {"extra", "task_id", "task_path"})

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_download_registry_tasks_async_and_sync_clients(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t1 = _write_minimal_task(root, "tb-1")
            item = SimpleNamespace(
                downloaded_path=t1,
                id=SimpleNamespace(name="terminal-bench/tb-1"),
            )

            class AsyncClient:
                async def download_dataset(
                    self, name: str, output_dir: Path | None = None
                ):
                    return [item]

            with patch(
                "harbor.registry.client.RegistryClientFactory.create",
                return_value=AsyncClient(),
            ):
                records = await download_registry_tasks(
                    "terminal-bench@2.0", cache_dir=root / "cache"
                )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["task_id"], "terminal-bench/tb-1")
            self.assertEqual(records[0]["dataset_name"], "terminal-bench@2.0")

            class SyncClient:
                def download_dataset(self, name: str):
                    return [item]

            with patch(
                "harbor.registry.client.RegistryClientFactory.create",
                return_value=SyncClient(),
            ):
                records_sync = await download_registry_tasks("terminal-bench@2.0")
            self.assertEqual(len(records_sync), 1)

    def test_load_harbor_task_records_auto_detects_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t1 = _write_minimal_task(Path(tmp), "local-task")
            records = load_harbor_task_records(str(t1), source_type="auto")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["task_id"], "local-task")

        # Non-existent local paths without '@' fail fast instead of hitting the registry.
        with patch("examples.harbor.dataset.download_registry_tasks") as mock_download:
            with self.assertRaises(FileNotFoundError):
                load_harbor_task_records(
                    "/nonexistent/local/harbor-tasks", source_type="auto"
                )
            mock_download.assert_not_called()

        # Non-existent specs containing '@' resolve to the Harbor registry.
        fake_records = [{"task_id": "reg-1", "task_path": "/tmp/reg-1"}]
        with patch(
            "examples.harbor.dataset.download_registry_tasks",
            new=AsyncMock(return_value=fake_records),
        ) as mock_download:
            records = load_harbor_task_records("terminal-bench@2.0", source_type="auto")
            self.assertEqual(records, fake_records)
            mock_download.assert_awaited_once_with("terminal-bench@2.0", cache_dir=None)

    async def test_prebuild_docker_images_dedup_compose_failure_and_timeout(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_df = _write_minimal_task(root, "df-task")
            t_compose = _write_minimal_task(root, "compose-task")
            (t_compose / "environment" / "docker-compose.yaml").write_text(
                "services: {}\n"
            )
            t_timeout = _write_minimal_task(root, "timeout-task")

            seen_cmds: list[tuple[str, ...]] = []

            class FakeProc:
                def __init__(self, *, returncode: int = 0, hang: bool = False) -> None:
                    self.returncode = returncode
                    self._hang = hang
                    self.killed = False

                async def communicate(self):
                    if self._hang:
                        await asyncio.sleep(5)
                    return b"", b"build err" if self.returncode else b""

                def kill(self) -> None:
                    self.killed = True

                async def wait(self) -> int:
                    return -9

            killed_procs: list[FakeProc] = []

            async def fake_exec(*cmd, cwd=None, env=None, stdout=None, stderr=None):
                seen_cmds.append(tuple(str(c) for c in cmd))
                if "timeout-task" in str(cwd):
                    proc = FakeProc(hang=True)
                    killed_procs.append(proc)
                    return proc
                if "compose-task" in str(cwd):
                    return FakeProc(returncode=1)
                return FakeProc(returncode=0)

            records = [
                {"task_id": "df-task", "task_path": str(t_df)},
                # Duplicate path should be deduplicated
                {"task_id": "df-task-dup", "task_path": str(t_df)},
                {"task_id": "compose-task", "task_path": str(t_compose)},
                {"task_id": "timeout-task", "task_path": str(t_timeout)},
            ]

            with patch(
                "examples.harbor.dataset.asyncio.create_subprocess_exec",
                side_effect=fake_exec,
            ):
                results = await prebuild_docker_images(
                    records, concurrency=2, timeout_sec=0.05
                )

            self.assertEqual(len(seen_cmds), 3)
            self.assertTrue(any(c[:2] == ("docker", "build") for c in seen_cmds))
            self.assertTrue(any(c[:2] == ("docker", "compose") for c in seen_cmds))
            self.assertTrue(results["df-task"])
            self.assertFalse(results["compose-task"])
            self.assertFalse(results["timeout-task"])
            self.assertEqual(len(killed_procs), 1)
            self.assertTrue(killed_procs[0].killed)

    def test_load_manifest_ordered_tasks_preserves_exact_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks_dir = root / "tasks"
            for name in ("alpha", "middle", "zebra"):
                _write_minimal_task(tasks_dir, name)

            manifest_path = root / "manifest.jsonl"
            manifest_rows = [
                {
                    "task_name": "zebra",
                    "instruction": "Solve zebra",
                    "parser_name": "pytest",
                },
                {
                    "task_name": "alpha",
                    "instruction": "Solve alpha",
                    "parser_name": "pytest",
                },
                {
                    "task_name": "middle",
                    "instruction": "Solve middle",
                    "parser_name": "pytest",
                },
            ]
            manifest_path.write_text(
                "\n".join(json.dumps(r) for r in manifest_rows) + "\n",
                encoding="utf-8",
            )

            ordered = load_manifest_ordered_tasks(manifest_path, tasks_dir)
            self.assertEqual(
                [r["task_id"] for r in ordered], ["zebra", "alpha", "middle"]
            )
            self.assertEqual([r["manifest_index"] for r in ordered], [0, 1, 2])
            self.assertNotIn("manifest_instruction", ordered[0])
            self.assertEqual(ordered[0]["parser_name"], "pytest")

            # Missing task in manifest fails fast
            bad_manifest = root / "bad.json"
            bad_manifest.write_text(json.dumps([{"task_name": "does-not-exist"}]))
            with self.assertRaises(FileNotFoundError):
                load_manifest_ordered_tasks(bad_manifest, tasks_dir)


class TestProxyRoutingAndRewards(unittest.TestCase):
    def test_protocol_and_model_resolution(self) -> None:
        self.assertEqual(resolve_api_format("terminus-2"), "openai_chat_completions")
        self.assertEqual(resolve_api_format("claude-code"), "anthropic_messages")
        self.assertEqual(resolve_api_format("codex"), "openai_responses")
        self.assertEqual(
            resolve_api_format("terminus-2", "openai_responses"), "openai_responses"
        )
        self.assertEqual(
            resolve_model_name("", "anthropic_messages"), "anthropic/default"
        )
        self.assertEqual(
            resolve_model_name("", "openai_chat_completions"), "openai/default"
        )
        self.assertEqual(
            resolve_model_name("openai/qwen3", "openai_responses"), "openai/qwen3"
        )
        self.assertEqual(
            resolve_api_key_env_name("anthropic_messages"), "ANTHROPIC_API_KEY"
        )
        self.assertEqual(
            resolve_api_key_env_name("openai_chat_completions"), "OPENAI_API_KEY"
        )

    def test_resolve_proxy_endpoint_tier1_and_tier2(self) -> None:
        # Tier 1 host-side agent on cloud sandbox keeps direct worker proxy URL
        url, host = resolve_proxy_endpoint(
            base_url="http://10.0.0.5:9001",
            api_format="openai_chat_completions",
            environment_type="daytona",
            installed_agent=False,
            agent_name="terminus-2",
        )
        self.assertEqual(url, "http://10.0.0.5:9001/v1")
        self.assertEqual(host, "10.0.0.5")

        # Tier 2 installed agent on local docker rewrites loopback + strips /v1 for Anthropic
        url, host = resolve_proxy_endpoint(
            base_url="http://127.0.0.1:9001/v1",
            api_format="anthropic_messages",
            environment_type="docker",
            installed_agent=True,
            agent_name="claude-code",
            container_proxy_host="host.docker.internal",
        )
        self.assertEqual(url, "http://host.docker.internal:9001")
        self.assertEqual(host, "host.docker.internal")

        # OpenAI Responses appends /responses to the unversioned proxy root
        url, host = resolve_proxy_endpoint(
            base_url="http://localhost:9001",
            api_format="openai_responses",
            environment_type="docker",
            installed_agent=True,
            agent_name="codex",
            container_proxy_host="172.17.0.1",
        )
        self.assertEqual(url, "http://172.17.0.1:9001")
        self.assertEqual(host, "172.17.0.1")

        # Tier 2 installed agent on remote sandbox without public proxy URL fails fast
        with self.assertRaises(HarborSystemError) as ctx:
            resolve_proxy_endpoint(
                base_url="http://10.0.0.5:9001",
                api_format="anthropic_messages",
                environment_type="daytona",
                installed_agent=True,
                agent_name="claude-code",
            )
        self.assertEqual(
            ctx.exception.exception_type, "UnsupportedInstalledAgentNetworking"
        )

        # Tier 2 installed agent on remote sandbox WITH public proxy URL succeeds
        url, host = resolve_proxy_endpoint(
            base_url="http://10.0.0.5:9001",
            api_format="anthropic_messages",
            environment_type="modal",
            installed_agent=True,
            agent_name="claude-code",
            proxy_public_base_url="https://proxy.example.com/v1",
        )
        self.assertEqual(url, "https://proxy.example.com")
        self.assertEqual(host, "proxy.example.com")

    def test_codex_endpoint_matches_registered_worker_route(self) -> None:
        from areal.experimental.openai.proxy.proxy_rollout_server import app

        for suffix in ("", "/v1/"):
            base, _ = resolve_proxy_endpoint(
                base_url=f"http://localhost:9001{suffix}",
                api_format=resolve_api_format("codex"),
                environment_type="docker",
                installed_agent=True,
                agent_name="codex",
                container_proxy_host="172.17.0.1",
            )
            path = httpx.URL(base + "/responses").path
            self.assertIn(
                path, {r.path for r in app.routes if "POST" in (r.methods or set())}
            )

    def test_extract_reward_single_multi_and_errors(self) -> None:
        self.assertAlmostEqual(extract_reward({"reward": 1.0}), 1.0)
        self.assertAlmostEqual(extract_reward({"score": 0.5}), 0.5)
        self.assertAlmostEqual(
            extract_reward(
                {"correctness": 1.0, "performance": 0.5},
                reward_weights={"correctness": 0.7, "performance": 0.3},
            ),
            0.85,
        )
        self.assertAlmostEqual(
            extract_reward(
                {"correctness": 1.0, "performance": 0.5},
                reward_key="correctness",
            ),
            1.0,
        )
        with self.assertRaises(HarborSystemError):
            extract_reward({})
        with self.assertRaises(HarborSystemError):
            extract_reward({"a": 1.0, "b": 0.0}, reward_key="missing")
        with self.assertRaises(HarborSystemError):
            extract_reward({"reward": float("nan")})


class TestHarborAgentWorkflow(unittest.IsolatedAsyncioTestCase):
    def test_agent_connection_fields_modern_vs_legacy_schema(self) -> None:
        class ModernAgentConfig:
            model_fields = {
                "base_url": None,
                "model_api_key_name": None,
                "model_api_format": None,
                "skip_model_parsing": None,
            }

        class LegacyAgentConfig:
            model_fields = {"env": None, "kwargs": None}

        class FakeTerminusOptions:
            model_fields = {
                "api_base": None,
                "llm_kwargs": None,
                "use_responses_api": None,
                "credential_ref": None,
            }

        class FakeTerminusAgent:
            options_model = FakeTerminusOptions

        class FakeEnum(str):
            pass

        # Terminus-2 uses a process-local reference on both connection schemas.
        conn, env, kwargs = _build_agent_connection_fields(
            agent_config_cls=ModernAgentConfig,
            agent_cls=FakeTerminusAgent,
            base_kwargs={"max_turns": 10},
            base_env={"EXTRA": "1"},
            resolved_base_url="http://10.0.0.2:8888",
            api_format="openai_responses",
            key_env_name="OPENAI_API_KEY",
            api_key="sk-sess-modern",
            credential_ref="ref-modern",
            skip_model_parsing=True,
            installed_agent=False,
            model_api_format_cls=FakeEnum,
        )
        self.assertEqual(conn["base_url"], "http://10.0.0.2:8888")
        self.assertNotIn("model_api_key_name", conn)
        self.assertEqual(conn["model_api_format"], "openai_responses")
        self.assertTrue(conn["skip_model_parsing"])
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["EXTRA"], "1")
        self.assertEqual(kwargs["credential_ref"], "ref-modern")
        self.assertNotIn("sk-sess-modern", json.dumps(kwargs))
        self.assertNotIn("api_base", kwargs)

        # Tier 2 installed agent keeps model_api_key_name + env[OPENAI_API_KEY]
        conn_inst, env_inst, _ = _build_agent_connection_fields(
            agent_config_cls=ModernAgentConfig,
            agent_cls=FakeTerminusAgent,
            base_kwargs={},
            base_env={"EXTRA": "ok"},
            resolved_base_url="http://172.17.0.1:8888/v1",
            api_format="openai_chat_completions",
            key_env_name="OPENAI_API_KEY",
            api_key="sk-sess-installed",
            skip_model_parsing=False,
            installed_agent=True,
            model_api_format_cls=FakeEnum,
        )
        self.assertEqual(conn_inst["model_api_key_name"], "OPENAI_API_KEY")
        self.assertEqual(env_inst["OPENAI_API_KEY"], "sk-sess-installed")

        self.assertEqual(env_inst["EXTRA"], "ok")

        # Legacy Harbor 0.24.x schema delivers URL/reference via Terminus options
        # without injecting OPENAI_API_KEY into container env.
        conn_l, env_l, kwargs_l = _build_agent_connection_fields(
            agent_config_cls=LegacyAgentConfig,
            agent_cls=FakeTerminusAgent,
            base_kwargs={"max_turns": 10},
            base_env={},
            resolved_base_url="http://10.0.0.2:8888",
            api_format="openai_responses",
            key_env_name="OPENAI_API_KEY",
            api_key="sk-sess-legacy",
            credential_ref="ref-legacy",
            skip_model_parsing=False,
            installed_agent=False,
        )
        self.assertEqual(conn_l, {})
        self.assertNotIn("OPENAI_API_KEY", env_l)
        self.assertEqual(kwargs_l["api_base"], "http://10.0.0.2:8888")
        self.assertEqual(kwargs_l["credential_ref"], "ref-legacy")
        self.assertNotIn("sk-sess-legacy", json.dumps(kwargs_l))
        self.assertTrue(kwargs_l["use_responses_api"])

        with self.assertRaisesRegex(ValueError, "api_base"):
            _build_agent_connection_fields(
                agent_config_cls=LegacyAgentConfig,
                agent_cls=FakeTerminusAgent,
                base_kwargs={"api_base": "https://stale.invalid"},
                base_env={},
                resolved_base_url="http://10.0.0.2:8888/v1",
                api_format="openai_chat_completions",
                key_env_name="OPENAI_API_KEY",
                api_key="sk-sess-legacy",
                skip_model_parsing=False,
                credential_ref="ref-legacy",
            )

        with self.assertRaisesRegex(ValueError, "credential_ref"):
            _build_agent_connection_fields(
                agent_config_cls=ModernAgentConfig,
                agent_cls=None,
                base_kwargs={},
                base_env={},
                resolved_base_url="http://10.0.0.2:8888/v1",
                api_format="openai_chat_completions",
                key_env_name="OPENAI_API_KEY",
                api_key="sk-sess-host",
                skip_model_parsing=False,
            )

        # Legacy installed Anthropic client needs both the URL and the key.
        conn_a, env_a, _ = _build_agent_connection_fields(
            agent_config_cls=LegacyAgentConfig,
            agent_cls=None,
            base_kwargs={},
            base_env={},
            resolved_base_url="http://host.docker.internal:8888",
            api_format="anthropic_messages",
            key_env_name="ANTHROPIC_API_KEY",
            api_key="sk-sess-anth",
            installed_agent=True,
            skip_model_parsing=False,
        )
        self.assertEqual(conn_a, {})
        self.assertEqual(
            env_a["ANTHROPIC_BASE_URL"], "http://host.docker.internal:8888"
        )
        self.assertEqual(env_a["ANTHROPIC_API_KEY"], "sk-sess-anth")

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    def test_build_trial_config_real_harbor_agents_without_env_mutation(self) -> None:
        from harbor.agents.factory import AgentFactory
        from harbor.models.trial.config import AgentConfig

        has_modern_fields = "base_url" in AgentConfig.model_fields

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "sample")
            orig_openai = os.environ.get("OPENAI_API_KEY")
            orig_anthropic = os.environ.get("ANTHROPIC_API_KEY")

            # Tier 1: Terminus2
            wf_t2 = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="daytona",
                    agent_kwargs={"max_turns": 15},
                ),
                gen_args={"temperature": 0.8},
            )
            tc_t2 = wf_t2.build_trial_config(
                task_path=task_dir,
                task_id="sample",
                trials_dir=root / "trials",
                base_url="http://10.0.0.2:8888",
                api_key="sk-sess-t2",
                credential_ref=_test_credential(self, "sk-sess-t2"),
                session_id="sess-1",
            )
            self.assertNotIn("OPENAI_API_KEY", tc_t2.agent.env)
            self.assertIn("credential_ref", tc_t2.agent.kwargs)
            self.assertNotIn("sk-sess-t2", tc_t2.model_dump_json())
            self.assertEqual(tc_t2.agent.extra_allowed_hosts, ["10.0.0.2"])
            self.assertFalse(tc_t2.agent.kwargs["enable_summarize"])
            self.assertAlmostEqual(tc_t2.agent.kwargs["temperature"], 0.8)
            self.assertEqual(tc_t2.agent.kwargs["max_turns"], 15)

            if has_modern_fields:
                self.assertEqual(tc_t2.agent.base_url, "http://10.0.0.2:8888/v1")
                self.assertIsNone(getattr(tc_t2.agent, "model_api_key_name", None))
            else:
                self.assertEqual(
                    tc_t2.agent.kwargs["api_base"], "http://10.0.0.2:8888/v1"
                )

            # Actually instantiate real Harbor Terminus2 from the generated AgentConfig
            # and confirm its LiteLLM backend receives the isolated endpoint + session key.
            t2_logs = root / "t2_agent_logs"
            t2_logs.mkdir()
            t2_agent = AgentFactory.create_agent_from_config(
                tc_t2.agent, logs_dir=t2_logs
            )
            self.assertEqual(t2_agent._llm._api_base, "http://10.0.0.2:8888/v1")
            self.assertEqual(t2_agent._llm._llm_kwargs.get("api_key"), "sk-sess-t2")

            # Tier 2: ClaudeCode on local docker (no unsupported temperature injected)
            wf_cc = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="claude-code",
                    environment_type="docker",
                    container_proxy_host="host.docker.internal",
                ),
                gen_args={"temperature": 0.9},
            )
            tc_cc = wf_cc.build_trial_config(
                task_path=task_dir,
                task_id="sample",
                trials_dir=root / "trials-cc",
                base_url="http://127.0.0.1:8888/v1",
                api_key="sk-sess-cc",
                session_id="sess-2",
            )
            self.assertEqual(tc_cc.agent.env["ANTHROPIC_API_KEY"], "sk-sess-cc")
            self.assertNotIn("temperature", tc_cc.agent.kwargs)
            self.assertEqual(tc_cc.agent.extra_allowed_hosts, ["host.docker.internal"])
            if has_modern_fields:
                self.assertEqual(
                    tc_cc.agent.base_url, "http://host.docker.internal:8888"
                )
                self.assertEqual(tc_cc.agent.model_api_key_name, "ANTHROPIC_API_KEY")
            else:
                self.assertEqual(
                    tc_cc.agent.env["ANTHROPIC_BASE_URL"],
                    "http://host.docker.internal:8888",
                )

            # Tier 2: Codex on local docker (OpenAI Responses protocol)
            wf_codex = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="codex",
                    environment_type="docker",
                    container_proxy_host="172.17.0.1",
                ),
            )
            tc_codex = wf_codex.build_trial_config(
                task_path=task_dir,
                task_id="sample",
                trials_dir=root / "trials-codex",
                base_url="http://localhost:8888",
                api_key="sk-sess-codex",
                session_id="sess-3",
            )
            self.assertEqual(tc_codex.agent.env["OPENAI_API_KEY"], "sk-sess-codex")
            self.assertEqual(tc_codex.agent.extra_allowed_hosts, ["172.17.0.1"])
            if has_modern_fields:
                self.assertEqual(tc_codex.agent.base_url, "http://172.17.0.1:8888")
            else:
                self.assertEqual(
                    tc_codex.agent.env["OPENAI_BASE_URL"], "http://172.17.0.1:8888"
                )

            # Verify os.environ was never touched
            self.assertEqual(os.environ.get("OPENAI_API_KEY"), orig_openai)
            self.assertEqual(os.environ.get("ANTHROPIC_API_KEY"), orig_anthropic)

    def test_areal_proxy_workflow_contract(self) -> None:
        wf = HarborAgentWorkflow()
        self.assertTrue(inspect.iscoroutinefunction(wf.run))
        for hook in (
            "classify_proxy_failure",
            "should_reject_failed_sample",
            "get_episode_metadata",
            "record_episode_metrics",
            "record_failure_disposition",
        ):
            self.assertTrue(callable(getattr(wf, hook, None)), f"Missing hook: {hook}")
        # Metadata must always be strictly JSON-serializable (no NaN/Inf)
        json.dumps(wf.get_episode_metadata(), allow_nan=False)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_concurrent_rollouts_isolation_semaphore_and_metadata(self) -> None:
        from examples.harbor.camel_harbor_agent import resolve_ephemeral_credential

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "concurrent-task")
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    max_concurrent_trials=3,
                    keep_trial_artifacts="none",
                ),
                trials_root=str(root / "trials"),
            )

            active = 0
            peak_active = 0
            seen_keys: list[str] = []
            seen_refs: list[str] = []

            class FakeTrial:
                def __init__(self, config):
                    self.config = config
                    self.stopped = False

                async def run(self):
                    nonlocal active, peak_active
                    active += 1
                    peak_active = max(peak_active, active)
                    try:
                        await asyncio.sleep(0.02)
                        assert "OPENAI_API_KEY" not in self.config.agent.env
                        ref = self.config.agent.kwargs["credential_ref"]
                        seen_refs.append(ref)
                        key = resolve_ephemeral_credential(ref)
                        assert key not in self.config.model_dump_json()
                        seen_keys.append(key)
                        idx = int(key.rsplit("-", 1)[-1])
                        return _make_fake_trial_result(
                            rewards={"reward": float(idx) / 10.0}
                        )
                    finally:
                        active -= 1

            async def fake_create(config):
                return FakeTrial(config)

            async def run_one(i: int) -> tuple[float, dict, dict]:
                from examples.harbor.workflow import _EPISODE_METRICS

                raw_outcome = await wf.run(
                    {"task_id": f"task-{i}", "task_path": str(task_dir)},
                    base_url="http://10.0.0.1:9000",
                    api_key=f"sk-sess-{i}",
                    session_id=f"s-{i}",
                )
                score = (
                    float(raw_outcome.reward)
                    if hasattr(raw_outcome, "reward")
                    else float(raw_outcome)
                )
                return (
                    score,
                    wf.get_episode_metadata(),
                    dict(_EPISODE_METRICS.get() or {}),
                )

            with patch.object(
                harbor_trial_mod.Trial, "create", side_effect=fake_create
            ):
                results = await asyncio.gather(*[run_one(i) for i in range(8)])

            self.assertLessEqual(peak_active, 3)
            self.assertEqual(sorted(seen_keys), [f"sk-sess-{i}" for i in range(8)])
            for ref in seen_refs:
                with self.assertRaisesRegex(ValueError, "expired"):
                    resolve_ephemeral_credential(ref)
            for i, (score, meta, metrics) in enumerate(results):
                self.assertAlmostEqual(score, float(i) / 10.0)
                self.assertEqual(meta["harbor_task_id"], f"task-{i}")
                self.assertIn("harbor_rewards", meta)
                self.assertIn("harbor/semaphore_wait_sec", metrics)
                self.assertGreaterEqual(metrics["harbor/semaphore_wait_sec"], 0.0)

            # keep_trial_artifacts="none" cleaned up all trial directories
            trials_base = root / "trials"
            self.assertEqual(list(trials_base.iterdir()), [])

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_failure_classification_and_artifact_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "fail-task")
            trials_base = root / "trials"
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    keep_trial_artifacts="failed",
                    agent_timeout_as_zero=True,
                ),
                trials_root=str(trials_base),
            )

            async def run_with_exc(exc_type: str, *, verifier_started: bool = False):
                class FakeTrial:
                    def __init__(self, config):
                        self.config = config

                    async def run(self):
                        res = _make_fake_trial_result(exception_type=exc_type)
                        if not verifier_started:
                            res.verifier = None
                        return res

                async def fake_create(cfg):
                    return FakeTrial(cfg)

                with patch.object(
                    harbor_trial_mod.Trial,
                    "create",
                    side_effect=fake_create,
                ):
                    return await wf.run(
                        {"task_id": "fail-task", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-fail",
                    )

            # Pure model limit failure where verifier did not run -> HarborModelFailureError
            with self.assertRaises(HarborModelFailureError) as ctx:
                await run_with_exc("ContextWindowExceededError", verifier_started=False)
            self.assertEqual(
                wf.classify_proxy_failure(ctx.exception, interaction_count=3),
                "model_failure_zero",
            )
            self.assertFalse(
                wf.should_reject_failed_sample(ctx.exception, "model_failure_zero")
            )
            # Zero-turn model failure is rejected rather than rewarded 0
            self.assertEqual(
                wf.classify_proxy_failure(ctx.exception, interaction_count=0),
                "system_failure_reject",
            )

            # Both infrastructure errors and missing grades reject just this slot.
            for kind, started in (
                ("AgentTimeoutError", True),
                ("EnvironmentStartTimeoutError", False),
            ):
                rejected = await run_with_exc(kind, verifier_started=started)
                self.assertEqual(rejected.status, "env_error")
                self.assertEqual(rejected.reason, kind)
                self.assertIsNone(rejected.reward)
                self.assertEqual(rejected.metrics[f"harbor/error/{kind}"], 1.0)

            # keep_trial_artifacts="failed" retained failed trial directories
            self.assertGreaterEqual(len(list(trials_base.iterdir())), 3)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_verifier_rewards_preserved_on_agent_timeout_and_nonzero_exit(
        self,
    ) -> None:
        from examples.harbor.workflow import _EPISODE_METRICS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "partial-ok-task")
            trials_base = root / "trials"
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    keep_trial_artifacts="failed",
                    agent_timeout_as_zero=True,
                ),
                trials_root=str(trials_base),
            )

            async def run_case(exc_type: str, rewards: dict[str, float | int] | None):
                class FakeTrial:
                    def __init__(self, config):
                        self.config = config

                    async def run(self):
                        return _make_fake_trial_result(
                            rewards=rewards,
                            exception_type=exc_type,
                            exception_message=f"{exc_type} occurred",
                        )

                async def fake_create(cfg):
                    return FakeTrial(cfg)

                with patch.object(
                    harbor_trial_mod.Trial, "create", side_effect=fake_create
                ):
                    return await wf.run(
                        {"task_id": "partial-ok-task", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-preserve",
                    )

            # 1. AgentTimeoutError with valid verifier rewards preserves reward
            score = await run_case("AgentTimeoutError", {"reward": 0.75})
            self.assertEqual(score.status, "ok")
            self.assertAlmostEqual(score.reward, 0.75)
            meta = wf.get_episode_metadata()
            metrics = dict(_EPISODE_METRICS.get() or {})
            self.assertEqual(meta["harbor_exception_type"], "AgentTimeoutError")
            self.assertEqual(meta["harbor_rewards"], {"reward": 0.75})
            self.assertEqual(metrics["harbor/error/AgentTimeoutError"], 1.0)
            self.assertAlmostEqual(metrics["harbor/reward_final"], 0.75)

            # 2. NonZeroAgentExitCodeError with valid verifier rewards preserves reward
            score_nz = await run_case("NonZeroAgentExitCodeError", {"reward": 1.0})
            self.assertEqual(score_nz.status, "ok")
            self.assertAlmostEqual(score_nz.reward, 1.0)
            meta_nz = wf.get_episode_metadata()
            metrics_nz = dict(_EPISODE_METRICS.get() or {})
            self.assertEqual(
                meta_nz["harbor_exception_type"], "NonZeroAgentExitCodeError"
            )
            self.assertEqual(metrics_nz["harbor/error/NonZeroAgentExitCodeError"], 1.0)
            self.assertAlmostEqual(metrics_nz["harbor/reward_final"], 1.0)

            # 3. NonZeroAgentExitCodeError without verifier rewards -> system failure reject
            rejected = await run_case("NonZeroAgentExitCodeError", None)
            self.assertEqual(rejected.status, "env_error")
            self.assertEqual(rejected.reason, "NonZeroAgentExitCodeError")
            self.assertIsNone(rejected.reward)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_cancellation_stops_trial_environment_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "cancel-task")
            trials_base = root / "trials"
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    keep_trial_artifacts="none",
                ),
                trials_root=str(trials_base),
            )

            started = asyncio.Event()
            stopped = False

            class HangingTrial:
                def __init__(self, config):
                    self.config = config

                async def run(self):
                    started.set()
                    await asyncio.sleep(60)

                async def _stop_agent_environment(self):
                    nonlocal stopped
                    stopped = True

            async def fake_create(cfg):
                return HangingTrial(cfg)

            with patch.object(
                harbor_trial_mod.Trial,
                "create",
                side_effect=fake_create,
            ):
                task = asyncio.create_task(
                    wf.run(
                        {"task_id": "cancel-task", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-cancel",
                    )
                )
                wait_started = asyncio.create_task(started.wait())
                try:
                    done, _ = await asyncio.wait(
                        {task, wait_started},
                        timeout=5.0,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        task.cancel()
                        self.fail("Timed out waiting for HangingTrial.run() to start")
                    if task in done:
                        # Surface any early exception instead of hanging forever.
                        task.result()
                        self.fail(
                            "Workflow task finished unexpectedly before cancellation"
                        )
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                finally:
                    wait_started.cancel()

            self.assertTrue(stopped)
            self.assertEqual(list(trials_base.iterdir()), [])

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_wall_clock_timeout_stops_trial_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "timeout-task")
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    trial_timeout_sec=0.05,
                    agent_timeout_as_zero=True,
                    keep_trial_artifacts="none",
                ),
                trials_root=str(root / "trials"),
            )

            stopped = False

            class SlowTrial:
                def __init__(self, config):
                    self.config = config

                async def run(self):
                    await asyncio.sleep(5)

                async def _stop_agent_environment(self):
                    nonlocal stopped
                    stopped = True

            async def fake_create(cfg):
                return SlowTrial(cfg)

            with patch.object(
                harbor_trial_mod.Trial,
                "create",
                side_effect=fake_create,
            ):
                rejected = await wf.run(
                    {"task_id": "timeout-task", "task_path": str(task_dir)},
                    base_url="http://10.0.0.1:9000",
                    api_key="sk-sess-timeout",
                )
                self.assertEqual(rejected.status, "env_error")
                self.assertEqual(rejected.reason, "TrialWallClockTimeout")

            self.assertTrue(stopped)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_run_validation_multi_reward_timeout_as_system_and_keep_all(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "multi-reward-task")
            trials_base = root / "trials"

            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    reward_weights={"correctness": 0.6, "performance": 0.4},
                    keep_trial_artifacts="all",
                    agent_timeout_as_zero=False,
                ),
                trials_root=str(trials_base),
            )

            # Input validation guards
            with self.assertRaises(ValueError):
                await wf.run({"task_path": str(task_dir)}, api_key="k")
            with self.assertRaises(ValueError):
                await wf.run(
                    {"task_path": str(task_dir)}, base_url="http://10.0.0.1:9000"
                )
            with self.assertRaises(ValueError):
                await wf.run({}, base_url="http://10.0.0.1:9000", api_key="k")

            class MultiRewardTrial:
                def __init__(self, config):
                    self.config = config

                async def run(self):
                    return _make_fake_trial_result(
                        rewards={"correctness": 1.0, "performance": 0.25}
                    )

            async def fake_create_ok(cfg):
                return MultiRewardTrial(cfg)

            with patch.object(
                harbor_trial_mod.Trial, "create", side_effect=fake_create_ok
            ):
                raw_score = await wf.run(
                    {"task_id": "mr-1", "task_path": str(task_dir)},
                    base_url="http://10.0.0.1:9000",
                    api_key="sk-sess-mr",
                )
                score = (
                    float(raw_score.reward)
                    if hasattr(raw_score, "reward")
                    else float(raw_score)
                )
            self.assertAlmostEqual(score, 0.7)
            meta = wf.get_episode_metadata()
            self.assertEqual(
                meta["harbor_rewards"], {"correctness": 1.0, "performance": 0.25}
            )
            # keep_trial_artifacts="all" keeps successful trial directories
            self.assertEqual(len(list(trials_base.iterdir())), 1)

            # The timeout setting cannot override a missing grade.
            class TimeoutTrial:
                def __init__(self, config):
                    self.config = config

                async def run(self):
                    return _make_fake_trial_result(exception_type="AgentTimeoutError")

            async def fake_create_timeout(cfg):
                return TimeoutTrial(cfg)

            with patch.object(
                harbor_trial_mod.Trial, "create", side_effect=fake_create_timeout
            ):
                rejected = await wf.run(
                    {"task_id": "mr-timeout", "task_path": str(task_dir)},
                    base_url="http://10.0.0.1:9000",
                    api_key="sk-sess-to",
                )
                self.assertEqual(rejected.status, "env_error")
                self.assertEqual(rejected.reason, "AgentTimeoutError")

    def test_example_yaml_configs_validate_against_harbor_config(self) -> None:
        configs_dir = _AREAL_ROOT / "examples" / "harbor" / "configs"
        yaml_files = sorted(configs_dir.glob("*.yaml"))
        self.assertEqual(
            [p.name for p in yaml_files],
            ["harbor_1gpu.yaml", "tbench1_grpo_qwen35_4b_1gpu.yaml"],
        )
        for path in yaml_files:
            with path.open() as f:
                doc = yaml.safe_load(f)
            self.assertIn("harbor", doc, f"Missing 'harbor' section in {path.name}")
            cfg = HarborConfig(**doc["harbor"])
            self.assertTrue(cfg.agent_name)


class TestTerminalBenchAlignmentComponents(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_camel_harbor_agent_prompt_tools_parse_recovery_and_transcript(
        self,
    ) -> None:
        from harbor.models.agent.context import AgentContext

        tool_names = [t["function"]["name"] for t in CAMEL_TERMINAL_TOOL_SCHEMAS]
        self.assertEqual(
            tool_names,
            [
                "shell_exec",
                "shell_view",
                "shell_write_to_process",
                "shell_write_content_to_file",
            ],
        )
        self.assertIsNotNone(
            detect_tool_call_parse_error("<tool_call>\n{invalid_json\n</tool_call>")
        )
        self.assertIsNone(
            detect_tool_call_parse_error(
                '<tool_call>\n{"name": "shell_exec"}\n</tool_call>'
            )
        )
        # Qwen3.5 / qwen3_coder XML <tool_call> detection
        self.assertIsNone(
            detect_tool_call_parse_error(
                "<tool_call>\n<function=shell_exec>\n"
                "<parameter=id>main</parameter>\n"
                "<parameter=command>ls</parameter>\n"
                "</function>\n</tool_call>"
            )
        )
        self.assertIn(
            "XML parse error",
            detect_tool_call_parse_error(
                "<tool_call>\n<function=shell_exec>\n"
                "<parameter=id>main</parameter>\n</tool_call>"
            )
            or "",
        )
        self.assertIn(
            "XML parse error",
            detect_tool_call_parse_error(
                "<tool_call>\n<function=shell_exec>\n"
                "<parameter=id>main\n</function>\n</tool_call>"
            )
            or "",
        )
        self.assertIn(
            "unmatched",
            detect_tool_call_parse_error(
                "<tool_call>\n<function=shell_exec>\n<parameter=id>main</parameter>"
            )
            or "",
        )

        requests_seen: list[tuple[str, str, dict]] = []
        turn_counter = 0

        def proxy_handler(request: httpx.Request) -> httpx.Response:
            nonlocal turn_counter
            turn_counter += 1
            body = json.loads(request.content.decode("utf-8"))
            requests_seen.append(
                (
                    str(request.url),
                    request.headers.get("Authorization", ""),
                    body,
                )
            )
            if turn_counter == 1:
                # Turn 1: malformed <tool_call> triggers recovery feedback
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "<tool_call>\n{broken\n</tool_call>",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 12},
                    },
                )
            if turn_counter == 2:
                # Turn 2: valid tool calls for write file + shell_exec
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "shell_write_content_to_file",
                                                "arguments": json.dumps(
                                                    {
                                                        "file_path": "/app/out.txt",
                                                        "content": "hello\n",
                                                    }
                                                ),
                                            },
                                        },
                                        {
                                            "id": "call_2",
                                            "type": "function",
                                            "function": {
                                                "name": "shell_exec",
                                                "arguments": json.dumps(
                                                    {
                                                        "id": "main",
                                                        "command": "cat /app/out.txt",
                                                        "block": True,
                                                    }
                                                ),
                                            },
                                        },
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 140, "completion_tokens": 30},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Done writing /app/out.txt.",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 10},
                },
            )

        exec_commands: list[str] = []

        class FakeEnv:
            async def exec(self, *, command: str, **kwargs):
                exec_commands.append(command)
                return SimpleNamespace(stdout="hello\n", stderr="", return_code=0)

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "agent_logs"
            client = httpx.AsyncClient(transport=httpx.MockTransport(proxy_handler))
            agent = CamelHarborAgent(
                logs_dir=logs_dir,
                model_name="openai/default",
                extra_env={
                    "OPENAI_BASE_URL": "http://10.0.0.2:9001/v1",
                    "OPENAI_API_KEY": "sk-sess-camel",
                },
                http_client=client,
                fixed_date="2026-11-27",
                task_name="demo-tb1",
                non_think_mode=True,
                max_iteration=10,
            )

            init_msgs = agent.build_initial_messages("Write hello to /app/out.txt")
            self.assertEqual(init_msgs[0]["role"], "system")
            self.assertTrue(init_msgs[0]["content"].rstrip().endswith("/no_think"))
            self.assertEqual(
                init_msgs[1]["content"],
                "Task name:demo-tb1\nTask instruction: Write hello to /app/out.txt",
            )

            ctx = AgentContext()
            await agent.run("Write hello to /app/out.txt", FakeEnv(), ctx)  # type: ignore[arg-type]
            await client.aclose()

            self.assertEqual(len(requests_seen), 3)
            self.assertEqual(
                requests_seen[0][0], "http://10.0.0.2:9001/v1/chat/completions"
            )
            self.assertEqual(requests_seen[0][1], "Bearer sk-sess-camel")
            self.assertEqual(requests_seen[0][2]["model"], "default")
            self.assertEqual(len(exec_commands), 2)
            self.assertEqual(ctx.n_input_tokens, 420)
            self.assertEqual(ctx.n_output_tokens, 52)

            transcript = json.loads(
                (logs_dir / "camel_harbor_transcript.json").read_text(encoding="utf-8")
            )
            self.assertEqual(transcript["turns"], 3)
            self.assertEqual(transcript["parse_errors"], 1)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_tb1_pass_ratio_verifier_and_workflow_wiring(self) -> None:
        from harbor.models.verifier.result import VerifierResult
        from harbor.verifier.verifier import Verifier

        # 1. Pytest summary parsing
        self.assertEqual(
            parse_pytest_stdout_pass_ratio("===== 3 passed, 1 failed in 0.45s ====="),
            (3, 4),
        )
        self.assertEqual(
            parse_pytest_stdout_pass_ratio(
                "PASSED tests/test_a.py::test_1\nFAILED tests/test_a.py::test_2\n"
            ),
            (1, 2),
        )

        # 2. CTRF JSON precedence: generic 'reward' defaults to authoritative
        # binary all_passed; opt-in use_pass_ratio_as_reward=True exposes dense shaping.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrf = root / "ctrf.json"
            ctrf.write_text(
                json.dumps(
                    {"results": {"summary": {"tests": 4, "passed": 3, "failed": 1}}}
                )
            )
            res = compute_pass_ratio_rewards(
                test_output="", ctrf_path=ctrf, base_binary_reward=0.0
            )
            self.assertAlmostEqual(res["reward"], 0.0)
            self.assertAlmostEqual(res["pass_ratio"], 0.75)
            self.assertAlmostEqual(res["all_passed"], 0.0)
            self.assertAlmostEqual(res["verifier_disagreement"], 0.0)

            res_dense = compute_pass_ratio_rewards(
                test_output="",
                ctrf_path=ctrf,
                base_binary_reward=0.0,
                use_pass_ratio_as_reward=True,
            )
            self.assertAlmostEqual(res_dense["reward"], 0.75)

            res_full = compute_pass_ratio_rewards(
                test_output="=== 5 passed in 0.10s ===",
                base_binary_reward=1.0,
                encourage_completion_reward=True,
                use_pass_ratio_as_reward=True,
            )
            self.assertAlmostEqual(res_full["reward"], 2.0)
            self.assertAlmostEqual(res_full["pass_ratio"], 1.0)
            self.assertAlmostEqual(res_full["all_passed"], 1.0)

            # 3. TB1PassRatioVerifier.verify() writes reward.json with authoritative binary verdict
            from harbor.models.trial.paths import TrialPaths

            trial_paths = TrialPaths(trial_dir=root)
            trial_paths.mkdir()
            stdout_path = trial_paths.test_stdout_path
            reward_json_path = trial_paths.reward_json_path
            reward_text_path = trial_paths.reward_text_path

            verifier = TB1PassRatioVerifier(
                task=SimpleNamespace(),  # type: ignore[arg-type]
                trial_paths=trial_paths,
                environment=SimpleNamespace(),  # type: ignore[arg-type]
                parser_name="pytest",
            )

            async def fake_super_verify(self_arg):
                stdout_path.write_text("==== 2 passed, 2 failed in 0.20s ====\n")
                reward_text_path.write_text("0\n")
                return VerifierResult(rewards={"reward": 0.0})

            with patch.object(Verifier, "verify", fake_super_verify):
                v_result = await verifier.verify()

            self.assertAlmostEqual(v_result.rewards["reward"], 0.0)
            self.assertAlmostEqual(v_result.rewards["pass_ratio"], 0.5)
            self.assertAlmostEqual(v_result.rewards["all_passed"], 0.0)
            self.assertAlmostEqual(v_result.rewards["binary_reward"], 0.0)
            self.assertTrue(reward_json_path.is_file())

            # 3b. Missing/empty reward.txt MUST propagate (never synthesize 0.0)
            from harbor.verifier.verifier import (
                RewardFileEmptyError,
                RewardFileNotFoundError,
            )

            for err_cls in (RewardFileNotFoundError, RewardFileEmptyError):

                async def fake_super_missing(self_arg, _err_cls=err_cls):
                    stdout_path.write_text("==== 2 passed in 0.10s ====\n")
                    raise _err_cls("no reward.txt written")

                with patch.object(Verifier, "verify", fake_super_missing):
                    with self.assertRaises(err_cls):
                        await verifier.verify()

            # 4. HarborAgentWorkflow wires custom CamelHarborAgent + TB1PassRatioVerifier
            task_dir = _write_minimal_task(root, "tb1-task")
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="camel-harbor-agent",
                    agent_import_path="examples.harbor.camel_harbor_agent:CamelHarborAgent",
                    verifier_import_path="examples.harbor.tb1_pass_ratio_verifier:TB1PassRatioVerifier",
                    verifier_kwargs={"parser_name": "pytest"},
                    environment_type="docker",
                )
            )
            tc = wf.build_trial_config(
                task_path=task_dir,
                task_id="tb1-task",
                trials_dir=root / "trials",
                base_url="http://10.0.0.5:9001",
                api_key="sk-sess-tb1",
                credential_ref=_test_credential(self, "sk-sess-tb1"),
            )
            self.assertEqual(
                tc.agent.import_path,
                "examples.harbor.camel_harbor_agent:CamelHarborAgent",
            )
            self.assertEqual(
                tc.verifier.import_path,
                "examples.harbor.tb1_pass_ratio_verifier:TB1PassRatioVerifier",
            )
            self.assertEqual(tc.verifier.kwargs, {"parser_name": "pytest"})

    def test_rollout_audit_script_pass_and_failure_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout_dir = root / "rollout"
            for version, reward_vals in ((0, [0.25, 0.5]), (1, [0.5, 1.0])):
                vdir = rollout_dir / str(version)
                vdir.mkdir(parents=True)
                lines = []
                for idx, rew in enumerate(reward_vals):
                    lines.append(
                        json.dumps(
                            {
                                "task_id": idx,
                                "sample_idx": 0,
                                "seqlen": 256,
                                "prompt_len": 128,
                                "head_version": version,
                                "tail_version": version,
                                "reward": rew,
                                "prompt": "user prompt",
                                "completion": "assistant output",
                                "segments": [
                                    {"role": "prompt", "len": 128, "text": "p"},
                                    {"role": "gen", "len": 64, "text": "g1"},
                                    {"role": "gen", "len": 64, "text": "g2"},
                                ],
                            }
                        )
                    )
                (vdir / "batch.jsonl").write_text("\n".join(lines) + "\n")

            records = load_rollout_records(rollout_dir)
            summary = audit_rollouts(records, expected_min_versions=2)
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["versions"], [0, 1])
            self.assertAlmostEqual(summary["per_version"][0]["mean_reward"], 0.375)
            self.assertAlmostEqual(summary["per_version"][1]["mean_reward"], 0.75)
            self.assertAlmostEqual(summary["per_version"][1]["full_pass_rate"], 0.5)
            self.assertAlmostEqual(summary["per_version"][0]["mean_turns"], 2.0)

            out_dir = root / "audit_out"
            written = write_audit_outputs(summary, out_dir, plot_curve=False)
            self.assertTrue(Path(written["summary_json"]).is_file())
            self.assertTrue(Path(written["metrics_csv"]).is_file())

            # Harbor trial reward scanner
            trial_verifier = root / "harbor_trials" / "t1" / "verifier"
            trial_verifier.mkdir(parents=True)
            (trial_verifier / "reward.json").write_text(json.dumps({"reward": 0.75}))
            found_trials = load_harbor_trial_rewards(root / "harbor_trials")
            self.assertEqual(len(found_trials), 1)
            self.assertAlmostEqual(found_trials[0]["rewards"]["reward"], 0.75)

            # Corrupt rollout fails audit cleanly
            bad_summary = audit_rollouts(
                [
                    {
                        "_version_dir": 0,
                        "task_id": 0,
                        "seqlen": 100,
                        "prompt_len": 100,
                        "reward": float("nan"),
                        "completion": "",
                    }
                ],
                expected_min_versions=2,
            )
            self.assertFalse(bad_summary["passed"])
            self.assertGreaterEqual(len(bad_summary["errors"]), 3)

            # RL collapse detection flags repetition and malformed <tool_call> loops
            gibberish = "<tool_call> " + " ".join(["import dis import json"] * 25)
            collapsed = audit_rollouts(
                [
                    {
                        "_version_dir": 0,
                        "task_id": 0,
                        "seqlen": 500,
                        "prompt_len": 100,
                        "reward": 1.0,
                        "completion": "clean output",
                        "segments": [{"role": "gen", "text": "ls -la"}] * 10,
                    },
                    {
                        "_version_dir": 1,
                        "task_id": 0,
                        "seqlen": 500,
                        "prompt_len": 100,
                        "reward": 0.0,
                        "completion": gibberish,
                        "segments": [{"role": "gen", "text": gibberish}] * 4,
                    },
                ],
                expected_min_versions=2,
            )
            codes = {w["code"] for w in collapsed["collapse_warnings"]}
            self.assertIn("REPETITION_COLLAPSE", codes)
            self.assertIn("TOOL_CALL_SYNTAX_COLLAPSE", codes)
            self.assertIn("TURN_FLOOR_COLLAPSE", codes)

    def test_validated_1gpu_yaml_configs(self) -> None:
        configs_dir = (
            Path(__file__).resolve().parents[1] / "examples" / "harbor" / "configs"
        )

        for filename in ("harbor_1gpu.yaml", "tbench1_grpo_qwen35_4b_1gpu.yaml"):
            cfg = yaml.safe_load((configs_dir / filename).read_text(encoding="utf-8"))
            self.assertEqual(cfg["cluster"]["n_gpus_per_node"], 1, filename)
            self.assertFalse(cfg["enable_offload"], filename)
            self.assertEqual(cfg["rollout"]["backend"], "sglang:d1p1t1", filename)
            self.assertEqual(cfg["actor"]["backend"], "fsdp:d1p1t1", filename)
            self.assertNotIn("scheduling_strategy", cfg["rollout"], filename)
            self.assertEqual(cfg["actor"]["path"], "Qwen/Qwen3.5-4B", filename)
            self.assertEqual(
                cfg["rollout"]["agent"]["tool_call_parser"], "qwen3_coder", filename
            )
            self.assertEqual(
                cfg["rollout"]["agent"]["reasoning_parser"], "qwen3", filename
            )
            self.assertEqual(cfg["actor"]["weight_update_mode"], "disk", filename)
            self.assertTrue(cfg["actor"]["fsdp"]["offload_params"], filename)
            self.assertEqual(cfg["rollout"]["max_head_offpolicyness"], 0, filename)
            self.assertGreater(
                cfg["sglang"]["context_length"], cfg["gconfig"]["max_tokens"], filename
            )
            self.assertLessEqual(cfg["sglang"]["mem_fraction_static"], 0.35, filename)
            self.assertFalse(cfg["sglang"]["enable_memory_saver"], filename)
            self.assertNotIn("enable_weights_cpu_backup", cfg["sglang"], filename)
            self.assertTrue(cfg["actor"]["fsdp"]["per_layer_optim_step"], filename)
            self.assertEqual(cfg["actor"]["optimizer_dtype"], "float32", filename)
            self.assertEqual(cfg["actor"]["optimizer"]["type"], "adam", filename)
            self.assertTrue(cfg["actor"]["fsdp"]["memory_efficient_load"], filename)
            self.assertTrue(cfg["rollout"]["dump_to_file"], filename)
            self.assertEqual(cfg["harbor"]["keep_trial_artifacts"], "failed", filename)

    def test_all_example_yaml_configs_capacity_and_portability_invariants(self) -> None:
        configs_dir = (
            Path(__file__).resolve().parents[1] / "examples" / "harbor" / "configs"
        )
        yaml_files = sorted(configs_dir.glob("*.yaml"))
        self.assertEqual(
            [p.name for p in yaml_files],
            ["harbor_1gpu.yaml", "tbench1_grpo_qwen35_4b_1gpu.yaml"],
        )
        for ypath in yaml_files:
            cfg = yaml.safe_load(ypath.read_text(encoding="utf-8"))
            self.assertFalse(cfg["enable_offload"], ypath.name)
            self.assertNotIn("enable_weights_cpu_backup", cfg["sglang"], ypath.name)
            rollout_strat = cfg["rollout"].get("scheduling_strategy") or {}
            self.assertNotEqual(rollout_strat.get("type"), "colocation", ypath.name)
            max_tokens = cfg["gconfig"]["max_tokens"]
            mb_cap = cfg["actor"]["mb_spec"]["max_tokens_per_mb"]
            self.assertGreaterEqual(
                mb_cap,
                max_tokens,
                f"{ypath.name}: max_tokens_per_mb ({mb_cap}) < gconfig.max_tokens ({max_tokens})",
            )
            sglang_ctx = cfg["sglang"]["context_length"]
            if isinstance(sglang_ctx, int):
                self.assertGreaterEqual(sglang_ctx, max_tokens, ypath.name)
            for key in ("dataset_source", "manifest_parquet"):
                val = str(cfg["harbor"].get(key) or "")
                self.assertFalse(
                    val.startswith("/workspace/"),
                    f"{ypath.name}: VM-specific path in harbor.{key}={val!r}",
                )
            agent_kwargs = cfg["harbor"].get("agent_kwargs") or {}
            self.assertNotIn("fixed_date", agent_kwargs, ypath.name)
            self.assertEqual(
                cfg["stats_logger"]["wandb"]["mode"], "disabled", ypath.name
            )
            max_conc_rollouts = cfg["rollout"]["max_concurrent_rollouts"]
            max_conc_trials = cfg["harbor"]["max_concurrent_trials"]
            self.assertLessEqual(
                max_conc_rollouts,
                max_conc_trials,
                f"{ypath.name}: rollout.max_concurrent_rollouts ({max_conc_rollouts}) "
                f"> harbor.max_concurrent_trials ({max_conc_trials})",
            )

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    def test_terminus_alias_uses_safe_adapter_and_respects_custom_import(self):
        from examples.harbor.workflow import validate_harbor_runtime_config

        default = "examples.harbor.terminus_agent:ProxyTerminus2"
        custom = "examples.harbor.camel_harbor_agent:CamelHarborAgent"
        secret = "dummy-session-token"
        ref = _test_credential(self, secret)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _write_minimal_task(root, "alias")
            for name, path in (
                ("Terminus-2", None),
                (" terminus-2 ", None),
                (" TERMINUS-2 ", custom),
            ):
                with self.subTest(name=name, path=path):
                    config = HarborConfig(agent_name=name, agent_import_path=path)
                    validate_harbor_runtime_config(config)
                    trial = HarborAgentWorkflow(config).build_trial_config(
                        task_path=task,
                        task_id="alias",
                        trials_dir=root / "trials",
                        base_url="http://localhost:8888",
                        api_key=secret,
                        credential_ref=ref,
                    )
                    self.assertEqual(trial.agent.import_path, path or default)
                    self.assertEqual(trial.agent.kwargs["credential_ref"], ref)
                    self.assertNotIn(secret, trial.model_dump_json())

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    def test_proxy_env_is_reserved_before_host_and_installed_injection(self):
        from examples.harbor.workflow import validate_harbor_runtime_config

        reserved = (
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_API_BASE",
            "CODEX_API_KEY",
            "MSWEA_API_KEY",
        )
        secret = "dummy-session-token"
        ref = _test_credential(self, secret)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = dict(
                task_path=_write_minimal_task(root, "env"),
                task_id="env",
                trials_dir=root / "trials",
                base_url="http://localhost:8888",
                api_key=secret,
                credential_ref=ref,
            )
            for name in ("terminus-2", "mini-swe-agent"):
                for key in reserved:
                    with self.subTest(name=name, key=key):
                        config = HarborConfig(
                            agent_name=name,
                            agent_env={key: "private-value"},
                            container_proxy_host="host.docker.internal",
                        )
                        with self.assertRaisesRegex(ValueError, key) as startup:
                            validate_harbor_runtime_config(config)
                        with self.assertRaisesRegex(ValueError, key) as direct:
                            HarborAgentWorkflow(config).build_trial_config(**options)
                        for rejection in (startup, direct):
                            self.assertNotIn("private-value", str(rejection.exception))
                config = HarborConfig(agent_name=name, agent_env={"OPENAI_API_KEY": ""})
                with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                    validate_harbor_runtime_config(config)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    def test_validate_harbor_runtime_config_and_unique_trial_names(self) -> None:
        from examples.harbor.workflow import validate_harbor_runtime_config

        # Valid Tier 1 Docker config passes
        validate_harbor_runtime_config(
            HarborConfig(agent_name="terminus-2", environment_type="docker")
        )
        # Invalid environment_type fails fast
        with self.assertRaises(ValueError):
            validate_harbor_runtime_config(
                HarborConfig(agent_name="terminus-2", environment_type="nonexistent")
            )
        # Unknown agent_name fails fast
        with self.assertRaises(ValueError):
            validate_harbor_runtime_config(
                HarborConfig(agent_name="unknown-agent-xyz", environment_type="docker")
            )
        # Tier 2b installed agent on remote sandbox without proxy_public_base_url fails fast
        with self.assertRaises(ValueError):
            validate_harbor_runtime_config(
                HarborConfig(
                    agent_name="mini-swe-agent",
                    environment_type="daytona",
                    proxy_public_base_url="",
                )
            )

        # Temperature parity startup warning: silent for terminus-2, warns for Tier 2 agents
        with patch("examples.harbor.workflow.logger.warning") as mock_warn:
            validate_harbor_runtime_config(
                HarborConfig(agent_name="terminus-2", environment_type="docker"),
                sampling_temperature=1.0,
            )
            mock_warn.assert_not_called()

        with patch("examples.harbor.workflow.logger.warning") as mock_warn:
            validate_harbor_runtime_config(
                HarborConfig(agent_name="mini-swe-agent", environment_type="docker"),
                sampling_temperature=1.0,
            )
            mock_warn.assert_called_once()
            self.assertIn("temperature", mock_warn.call_args.args[0])

        # Identical session_id prefixes yield distinct trial_names
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "dup-session-task")
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2", environment_type="docker"
                )
            )
            tc1 = wf.build_trial_config(
                task_path=task_dir,
                task_id="dup-session-task",
                trials_dir=root / "t1",
                base_url="http://10.0.0.5:9001",
                api_key="sk-1",
                credential_ref=_test_credential(self, "sk-1"),
                session_id="shared-prefix-1234567890-a",
            )
            tc2 = wf.build_trial_config(
                task_path=task_dir,
                task_id="dup-session-task",
                trials_dir=root / "t2",
                base_url="http://10.0.0.5:9001",
                api_key="sk-2",
                credential_ref=_test_credential(self, "sk-2"),
                session_id="shared-prefix-1234567890-b",
            )
            self.assertNotEqual(tc1.trial_name, tc2.trial_name)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_camel_harbor_agent_factory_preflight_and_exact_task_and_parser_forwarding(
        self,
    ) -> None:
        from harbor.agents.factory import AgentFactory

        long_task_id = "terminal-bench-very-long-task-name-exceeding-36-characters-v1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, long_task_id)

            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="camel-harbor-agent",
                    agent_import_path="examples.harbor.camel_harbor_agent:CamelHarborAgent",
                    verifier_import_path="examples.harbor.tb1_pass_ratio_verifier:TB1PassRatioVerifier",
                    verifier_kwargs={"parser_name": "pytest"},
                    environment_type="docker",
                )
            )
            tc = wf.build_trial_config(
                task_path=task_dir,
                task_id=long_task_id,
                trials_dir=root / "trials",
                base_url="http://10.0.0.5:9001",
                api_key="sk-sess-camel-factory",
                credential_ref=_test_credential(self, "sk-sess-camel-factory"),
                session_id="sess-long",
                parser_name="swebench",
            )
            # Exact task_id and per-row parser_name are preserved even when trial_name truncates
            self.assertEqual(tc.agent.kwargs["task_name"], long_task_id)
            self.assertEqual(tc.verifier.kwargs["parser_name"], "swebench")

            # Verify Harbor AgentFactory preflight + instantiation succeed end-to-end
            if hasattr(AgentFactory, "run_preflight"):
                AgentFactory.run_preflight(tc.agent)
            agent_logs = root / "camel_factory_logs"
            agent_logs.mkdir()
            agent = AgentFactory.create_agent_from_config(tc.agent, logs_dir=agent_logs)
            self.assertIsInstance(agent, CamelHarborAgent)
            msgs = agent.build_initial_messages("Fix the parser.")
            self.assertIn(f"Task name:{long_task_id}\n", msgs[1]["content"])

            # Verify per-session cwd persistence + tmux interactive handling
            captured_cmds: list[str] = []

            class RecordingEnv:
                async def exec(self, *, command: str, **kwargs):
                    captured_cmds.append(command)
                    return SimpleNamespace(stdout="ok\n", stderr="", return_code=0)

            env = RecordingEnv()
            await agent._execute_tool(
                env,  # type: ignore[arg-type]
                "shell_exec",
                {"id": "s1", "command": "cd /app && pwd", "block": True},
            )
            await agent._execute_tool(
                env,  # type: ignore[arg-type]
                "shell_write_to_process",
                {"id": "s1", "command": "echo hi"},
            )
            self.assertIn(".cwd", captured_cmds[0])
            self.assertIn("pwd >", captured_cmds[0])
            self.assertIn("EXIT", captured_cmds[0])
            self.assertIn("tmux has-session", captured_cmds[1])

            # Without verifier_import_path, parser_name is not injected into VerifierConfig.kwargs
            wf_default_verifier = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                )
            )
            tc_default = wf_default_verifier.build_trial_config(
                task_path=task_dir,
                task_id=long_task_id,
                trials_dir=root / "trials-default",
                base_url="http://10.0.0.5:9001",
                api_key="sk-sess-default",
                credential_ref=_test_credential(self, "sk-sess-default"),
                parser_name="pytest",
            )
            self.assertEqual(getattr(tc_default.verifier, "kwargs", {}), {})

    def test_example_yaml_configs_load_with_harbor_ppo_config(self) -> None:
        from examples.harbor.ppo_config import HarborPPOConfig

        configs_dir = _AREAL_ROOT / "examples" / "harbor" / "configs"
        yaml_files = sorted(configs_dir.glob("*.yaml"))
        self.assertEqual(
            [p.name for p in yaml_files],
            ["harbor_1gpu.yaml", "tbench1_grpo_qwen35_4b_1gpu.yaml"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            fileroot = str(Path(tmp) / "experiments")
            nr_root = str(Path(tmp) / "name_resolve")
            for path in yaml_files:
                cfg, _ = load_expr_config(
                    [
                        "--config",
                        str(path),
                        f"cluster.fileroot={fileroot}",
                        f"cluster.name_resolve.nfs_record_root={nr_root}",
                    ],
                    HarborPPOConfig,
                )
                self.assertIsInstance(cfg, HarborPPOConfig)
                self.assertTrue(
                    cfg.harbor.agent_name, f"Empty agent_name in {path.name}"
                )

    def test_filter_agent_kwargs_max_completion_tokens_forwarding(self) -> None:
        from examples.harbor.workflow import _filter_agent_kwargs

        class FakeTerminus:
            class options_model:
                model_fields = {
                    "llm_kwargs": None,
                    "temperature": None,
                    "enable_summarize": None,
                }

        class FakeMiniSwe:
            class options_model:
                model_fields = {"max_tokens": None}

        class FakeCamel:
            class options_model:
                model_fields = {
                    "max_tokens_per_turn": None,
                    "llm_kwargs": None,
                    "task_name": None,
                }

        out_t = _filter_agent_kwargs(
            FakeTerminus,
            {},
            gen_args={"max_completion_tokens": 4096, "temperature": 0.7},
            agent_name="terminus-2",
        )
        self.assertEqual(out_t["llm_kwargs"]["max_tokens"], 4096)
        self.assertEqual(out_t["temperature"], 0.7)
        self.assertIs(out_t["enable_summarize"], False)

        out_m = _filter_agent_kwargs(
            FakeMiniSwe,
            {},
            gen_args={"max_completion_tokens": 4096},
            agent_name="mini-swe-agent",
        )
        self.assertEqual(out_m["max_tokens"], 4096)

        out_c = _filter_agent_kwargs(
            FakeCamel,
            {},
            gen_args={"max_completion_tokens": 4096},
            agent_name="camel-harbor-agent",
            task_id="my-task",
        )
        self.assertNotIn("llm_kwargs", out_c)
        self.assertEqual(out_c["task_name"], "my-task")

    async def test_prebuild_compose_sets_harbor_template_env_vars(self) -> None:
        from unittest.mock import AsyncMock, patch

        from examples.harbor.dataset import prebuild_docker_images

        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "compose-task"
            env_dir = task_dir / "environment"
            env_dir.mkdir(parents=True)
            (env_dir / "docker-compose.yaml").write_text(
                "services: {}\n", encoding="utf-8"
            )

            captured_env: dict[str, str] = {}

            class DummyProc:
                returncode = 0

                async def communicate(self):
                    return b"", b""

            async def fake_exec(*cmd, **kwargs):
                if kwargs.get("env"):
                    captured_env.update(kwargs["env"])
                return DummyProc()

            with patch(
                "asyncio.create_subprocess_exec", new=AsyncMock(side_effect=fake_exec)
            ):
                res = await prebuild_docker_images(
                    [{"task_id": "compose-task", "task_path": str(task_dir)}],
                    concurrency=1,
                )

            self.assertEqual(res, {"compose-task": True})
            self.assertEqual(captured_env["CPUS"], "1")
            self.assertEqual(captured_env["MEMORY"], "2048m")
            self.assertEqual(captured_env["CONTEXT_DIR"], str(env_dir))
            self.assertEqual(captured_env["MAIN_IMAGE_NAME"], "hb__compose-task")
            self.assertEqual(
                captured_env["T_BENCH_TASK_DOCKER_NAME_PREFIX"], "hb__compose-task"
            )

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_camel_harbor_agent_context_budget_and_400_recovery(self) -> None:
        import httpx

        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls <= 3:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"call_{calls}",
                                            "type": "function",
                                            "function": {
                                                "name": "shell_exec",
                                                "arguments": json.dumps(
                                                    {"id": "s1", "command": "echo hi"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        # Cumulative prompt tokens = 3 * 600 = 1800 > max_total_tokens=1000,
                        # yet single-turn context is 650 < 1000 so agent must continue until turn 4.
                        "usage": {"prompt_tokens": 600, "completion_tokens": 50},
                    },
                )
            return httpx.Response(
                400,
                text="Requested token count exceeds the model maximum context length.",
            )

        class DummyEnv:
            async def exec(self, *, command: str, **kwargs):
                return SimpleNamespace(stdout="hi\n", stderr="", return_code=0)

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "agent"
            logs_dir.mkdir()
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                agent = CamelHarborAgent(
                    logs_dir=logs_dir,
                    model_name="openai/default",
                    extra_env={
                        "OPENAI_BASE_URL": "http://127.0.0.1:9999/v1",
                        "OPENAI_API_KEY": "sk-test",
                    },
                    http_client=client,
                    max_total_tokens=1000,
                    max_iteration=10,
                )
                ctx = SimpleNamespace(n_input_tokens=0, n_output_tokens=0)
                await agent.run("Do task", DummyEnv(), ctx)  # type: ignore[arg-type]

        # Executed 3 full turns without prematurely stopping at cumulative>1000,
        # then exited gracefully on turn 4 HTTP 400 context-length response.
        self.assertEqual(calls, 4)
        self.assertEqual(ctx.n_input_tokens, 1800)
        self.assertEqual(ctx.n_output_tokens, 150)

        # Non-context HTTP 400 mentioning bare "exceeds" must raise rather than break.
        def bad_param_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                text="Invalid parameter: temperature exceeds allowed maximum 2.0.",
            )

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "agent_bad_400"
            logs_dir.mkdir()
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(bad_param_handler)
            ) as client:
                agent = CamelHarborAgent(
                    logs_dir=logs_dir,
                    model_name="openai/default",
                    extra_env={
                        "OPENAI_BASE_URL": "http://127.0.0.1:9999/v1",
                        "OPENAI_API_KEY": "sk-test",
                    },
                    http_client=client,
                )
                ctx2 = SimpleNamespace(n_input_tokens=0, n_output_tokens=0)
                with self.assertRaises(httpx.HTTPStatusError):
                    await agent.run("Do task", DummyEnv(), ctx2)  # type: ignore[arg-type]

    def test_filter_mixed_reward_group_and_tbench1_grpo_config(self) -> None:
        from examples.harbor.workflow import filter_mixed_reward_group

        self.assertTrue(filter_mixed_reward_group({"rewards": [1.0, 0.0, 1.0, 0.0]}))
        self.assertTrue(
            filter_mixed_reward_group({"original_rewards": [0.0, 0.667, 1.0, 0.0]})
        )
        self.assertFalse(filter_mixed_reward_group({"rewards": [0.0, 0.0, 0.0, 0.0]}))
        self.assertFalse(filter_mixed_reward_group({"rewards": [1.0, 1.0, 1.0, 1.0]}))
        self.assertFalse(filter_mixed_reward_group({"rewards": [0.5, 0.5, 0.5, 0.5]}))
        with self.assertRaises(ValueError):
            filter_mixed_reward_group({"rewards": [float("nan"), 1.0]})

        cfg_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "harbor"
            / "configs"
            / "tbench1_grpo_qwen35_4b_1gpu.yaml"
        )
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(
            cfg["should_accept_fn"],
            "examples.harbor.workflow.filter_mixed_reward_group",
        )
        self.assertEqual(cfg["actor"]["optimizer"]["warmup_steps"], 5)
        self.assertNotIn("warmup_steps_proportion", cfg["actor"]["optimizer"])
        self.assertEqual(cfg["harbor"]["agent_kwargs"]["prompt_style"], "clean")
        self.assertEqual(cfg["harbor"]["reward_key"], "all_passed")
        self.assertEqual(cfg["total_train_steps"], 25)
        self.assertEqual(cfg["evaluator"]["freq_steps"], 5)
        self.assertTrue(cfg["evaluator"]["eval_before_train"])
        self.assertEqual(cfg["eval_gconfig"]["n_samples"], 3)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_camel_harbor_agent_clean_prompt_bool_coercion_and_top_p(
        self,
    ) -> None:
        from examples.harbor.camel_harbor_agent import CamelHarborAgent, _coerce_bool
        from examples.harbor.workflow import _filter_agent_kwargs

        self.assertIs(_coerce_bool("false"), False)
        self.assertIs(_coerce_bool("False"), False)
        self.assertIs(_coerce_bool("0"), False)
        self.assertIs(_coerce_bool("true"), True)
        self.assertIs(_coerce_bool(None, default=True), True)

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "agent_clean"
            logs_dir.mkdir()
            agent = CamelHarborAgent(
                logs_dir=logs_dir,
                model_name="openai/default",
                prompt_style="clean",
                non_think_mode=False,
                top_p=0.95,
            )
            msgs = agent.build_initial_messages("Solve task")
            sys_prompt = msgs[0]["content"]
            self.assertNotIn("diverse tools", sys_prompt)
            self.assertNotIn("shell_kill_process", sys_prompt)
            self.assertNotIn("/no_think", sys_prompt)
            self.assertNotIn("block=True", sys_prompt)
            self.assertNotIn("shell_write_to_process(id, input)", sys_prompt)
            self.assertIn("`shell_write_to_process`", sys_prompt)
            self.assertIn("`command` (string)", sys_prompt)
            self.assertEqual(agent.options.top_p, 0.95)

            recorded: list[str] = []

            class DummyEnv:
                async def exec(self, *, command: str, **kwargs):
                    recorded.append(command)
                    return SimpleNamespace(stdout="ok\n", stderr="", return_code=0)

            env = DummyEnv()
            # String "false" for block must launch a background command, not block
            bg_out = await agent._execute_tool(
                env,  # type: ignore[arg-type]
                "shell_exec",
                {"id": "bg1", "command": "sleep 10", "block": "false"},
            )
            self.assertIn("Started background command", bg_out)
            self.assertIn("tmux new-session -d", recorded[0])

            # shell_write_to_process accepts schema parameter "command" and fallback "input"
            await agent._execute_tool(
                env,  # type: ignore[arg-type]
                "shell_write_to_process",
                {"id": "bg1", "command": "echo schema_ok"},
            )
            self.assertIn("schema_ok", recorded[1])
            await agent._execute_tool(
                env,  # type: ignore[arg-type]
                "shell_write_to_process",
                {"id": "bg1", "input": "echo fallback_ok"},
            )
            self.assertIn("fallback_ok", recorded[2])

        merged = _filter_agent_kwargs(
            CamelHarborAgent,
            {"prompt_style": "clean"},
            gen_args={"temperature": 1.0, "top_p": 1.0, "max_completion_tokens": 4096},
            agent_name="camel-harbor-agent",
            task_id="heterogeneous-dates",
        )
        self.assertEqual(merged["top_p"], 1.0)
        self.assertEqual(merged["temperature"], 1.0)

    def test_harbor_workflow_shares_semaphore_across_instances(self) -> None:
        from examples.harbor.workflow import HarborAgentWorkflow

        async def _check() -> None:
            w1 = HarborAgentWorkflow(harbor_config={"max_concurrent_trials": 3})
            w2 = HarborAgentWorkflow(harbor_config={"max_concurrent_trials": 3})
            w3 = HarborAgentWorkflow(harbor_config={"max_concurrent_trials": 5})
            self.assertIs(w1._get_semaphore(), w2._get_semaphore())
            self.assertIsNot(w1._get_semaphore(), w3._get_semaphore())
            self.assertFalse(hasattr(w1, "_semaphore_loop"))

        asyncio.run(_check())

    def test_compare_tbench_alignment_eval_rollout_summary(self) -> None:
        from examples.harbor.scripts.compare_tbench_alignment import (
            audit_rollouts,
            summarize_eval_rollouts,
            write_audit_outputs,
        )

        with tempfile.TemporaryDirectory() as tmp:
            eval_root = Path(tmp) / "eval-rollout"
            for upd, scores in ((0, [1.0, 0.0, 0.0]), (5, [1.0, 1.0, 0.0])):
                vdir = eval_root / str(upd)
                vdir.mkdir(parents=True)
                rows = [
                    json.dumps(
                        {
                            "task_id": 0,
                            "sample_idx": slot,
                            "reward": s,
                            "prompt_len": 100,
                            "seqlen": 200,
                            "completion": "ok",
                            "segments": [{"role": "gen", "text": "ok"}],
                            "metadata": {
                                "harbor_task_id": "t0",
                                "harbor_rewards": {"all_passed": s, "pass_ratio": s},
                            },
                        }
                    )
                    for slot, s in enumerate(scores)
                ]
                (vdir / "0.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

            ckpts = summarize_eval_rollouts(eval_root)
            self.assertEqual([c["update"] for c in ckpts], [0, 5])
            self.assertAlmostEqual(ckpts[0]["mean_pass1"], 1.0 / 3.0, places=4)
            self.assertAlmostEqual(ckpts[1]["mean_pass1"], 2.0 / 3.0, places=4)
            self.assertGreater(ckpts[0]["se_pass1"], 0.0)

            summary = audit_rollouts(
                [
                    {
                        "_version_dir": 0,
                        "task_id": 1,
                        "reward": 1.0,
                        "prompt_len": 10,
                        "seqlen": 30,
                        "completion": "done",
                        "metadata": {
                            "harbor_rewards": {"all_passed": 1.0, "pass_ratio": 1.0}
                        },
                    }
                ],
                expected_min_versions=1,
                eval_checkpoints=ckpts,
            )
            written = write_audit_outputs(summary, Path(tmp) / "out", plot_curve=False)
            self.assertIn("eval_metrics_csv", written)
            self.assertTrue(Path(written["eval_metrics_csv"]).is_file())


class TestV4RemediationHardening(unittest.IsolatedAsyncioTestCase):
    """Regression suite for all v4 remediation plan contracts (A1, A2, A3, C1–C3)."""

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_proxy_close_error_isolates_harbor_failure_to_one_slot(self) -> None:
        from examples.harbor.camel_harbor_agent import (
            HarborSandboxTransportError,
            resolve_ephemeral_credential,
        )

        from areal.experimental.openai.proxy import workflow as proxy
        from areal.infra.rollout_group import run_rollout_group
        from areal.infra.workflow_executor import WorkflowContractError

        disposition = "harbor/disposition/system_failure_reject"
        events = []

        def tracker(scope):
            return SimpleNamespace(
                scalar=lambda **metrics: events.append((scope, metrics))
            )

        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _write_minimal_task(Path(tmp), "proxy-test")
            data = {"task_id": "proxy-test", "task_path": str(task_dir)}
            agent = HarborAgentWorkflow(trials_root=str(Path(tmp) / "trials"))
            wf = proxy.OpenAIProxyWorkflow(
                mode="inline", agent=agent, proxy_addr="http://127.0.0.1:9000"
            )
            stop = AsyncMock()
            trial = SimpleNamespace(run=AsyncMock(), _stop_agent_environment=stop)
            with (
                patch.object(proxy, "OpenAIProxyClient") as mock_proxy,
                patch.object(proxy.workflow_context, "get_aiohttp_session"),
                patch.object(proxy.workflow_context, "get_httpx_client"),
                patch.object(wf, "_grant_capacity"),
                patch.object(proxy.stats_tracker, "get", side_effect=tracker),
                patch.object(
                    harbor_trial_mod.Trial, "create", return_value=trial
                ) as create,
            ):
                client = mock_proxy.return_value
                client.session_api_key = "unit-test-key"
                client.session_id = "unit-test-session"
                client.context_overflow = client.invalid_tool_json = False
                client.model_execution_timeout = False
                client.interaction_count = 1
                client.set_last_reward = AsyncMock()
                client.export_interactions = AsyncMock(return_value={})

                async def check_group(stage, fault, close_error):
                    events.clear()
                    client.system_error = False
                    stop.reset_mock()
                    create.side_effect = fault if stage == "create" else None
                    trial.run.side_effect = fault if stage == "run" else None
                    trial.run.return_value = _make_fake_trial_result(
                        exception_type="ApiInternalServerError"
                    )

                    async def close(*_args):
                        client.system_error = close_error

                    client.__aexit__.side_effect = close
                    completed = []
                    release = asyncio.Event()

                    async def member(idx):
                        if idx == 0:
                            proxy.workflow_context.set(
                                proxy.workflow_context.WorkflowContext(
                                    is_eval=close_error
                                )
                            )
                            result = await wf.arun_episode(None, data)
                            self.assertIsNone(result)
                            release.set()
                            return False
                        await release.wait()
                        completed.append(idx)
                        return True

                    pruned = await run_rollout_group(member, size=3, minimum=2)
                    self.assertFalse(pruned)
                    self.assertCountEqual(completed, [1, 2])
                    client.set_last_reward.assert_not_awaited()
                    client.export_interactions.assert_not_awaited()
                    self.assertEqual(stop.await_count, int(stage == "run"))
                    ref = create.await_args.args[0].agent.kwargs["credential_ref"]
                    with self.assertRaisesRegex(ValueError, "Missing or expired"):
                        resolve_ephemeral_credential(ref)

                    emitted = [(s, m) for s, m in events if disposition in m]
                    self.assertEqual(len(emitted), 1)
                    scope, metrics = emitted[0]
                    self.assertEqual(
                        scope, "eval-rollout" if close_error else "rollout"
                    )
                    reason = type(fault).__name__ if fault else "ApiInternalServerError"
                    self.assertEqual(metrics[disposition], 1.0)
                    self.assertEqual(metrics[f"harbor/error/{reason}"], 1.0)
                    self.assertIn("harbor/semaphore_wait_sec", metrics)

                for close_error in (False, True):
                    for stage, fault in (
                        ("create", ConnectionResetError()),
                        ("run", httpx.ReadError("backend closed")),
                        ("run", HarborSandboxTransportError()),
                        ("run", TimeoutError("backend timed out early")),
                        ("grade", None),
                    ):
                        with self.subTest(
                            stage=stage, fault=fault, close_error=close_error
                        ):
                            await check_group(stage, fault, close_error)

                # A successful grade has no failure disposition, even if
                # a separate proxy close error ultimately vetoes export.
                async def failed_close(*_args):
                    client.system_error = True

                events.clear()
                client.system_error = False
                client.__aexit__.side_effect = failed_close
                create.side_effect = trial.run.side_effect = None
                trial.run.return_value = _make_fake_trial_result(rewards={"reward": 1})
                self.assertIsNone(await wf.arun_episode(None, data))
                client.set_last_reward.assert_awaited_once_with(1.0)
                client.export_interactions.assert_not_awaited()
                client.system_error = False
                client.__aexit__.side_effect = None
                await wf.arun_episode(None, data)
                client.export_interactions.assert_awaited_once()
                self.assertFalse(any(disposition in m for _, m in events))

                # Even a previous overflow must not mask an unrelated fatal error.
                for error in (
                    WorkflowContractError("contract violation"),
                    ValueError("bad config"),
                    FileNotFoundError("missing task"),
                    RuntimeError("unexpected failure"),
                    httpx.UnsupportedProtocol("invalid URL"),
                ):
                    with self.subTest(error=error):
                        client.context_overflow = isinstance(error, RuntimeError)
                        trial.run.side_effect = error
                        with self.assertRaises(type(error)) as caught:
                            await wf.arun_episode(None, data)
                        self.assertIs(caught.exception, error)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_camel_backend_timeout_is_distinct_from_command_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = CamelHarborAgent(
                logs_dir=Path(tmp),
                model_name="openai/default",
                command_timeout_sec=0.05,
            )
            for tool in ("shell_exec", "shell_write_to_process"):
                with self.subTest(tool=tool):
                    args = {"id": "test", "command": "echo ok"}
                    env = SimpleNamespace(
                        exec=AsyncMock(
                            side_effect=TimeoutError("backend RPC timed out")
                        )
                    )
                    with self.assertRaisesRegex(TimeoutError, "backend RPC timed out"):
                        await agent._execute_tool(env, tool, args)

                    async def slow(**kwargs):
                        await asyncio.Event().wait()

                    env.exec = slow
                    result = await agent._execute_tool(env, tool, args)
                    self.assertIn("Command timed out after", result)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_a1_camel_sandbox_transport_error_vs_malformed_tool_args(
        self,
    ) -> None:
        from harbor.models.agent.context import AgentContext

        from examples.harbor.camel_harbor_agent import (
            SANDBOX_TRANSPORT_ERROR_CODE,
            HarborSandboxTransportError,
        )

        # 1. Malformed tool JSON stays model-recoverable (returned as tool output string)
        turn = {"n": 0}

        def _handler_malformed(request: httpx.Request) -> httpx.Response:
            turn["n"] += 1
            if turn["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_bad_json",
                                            "type": "function",
                                            "function": {
                                                "name": "shell_exec",
                                                "arguments": "{not valid json",
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                )
            body = json.loads(request.content.decode())
            self.assertIn("Tool execution error", body["messages"][-1]["content"])
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": "recovered"}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 4},
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            client = httpx.AsyncClient(
                transport=httpx.MockTransport(_handler_malformed)
            )
            agent = CamelHarborAgent(
                logs_dir=Path(tmp),
                model_name="openai/default",
                api_base="http://127.0.0.1:9000/v1",
                llm_kwargs={"api_key": "sk-test-a1"},
                http_client=client,
            )
            ctx_ok = AgentContext()
            await agent.run(
                "do task",
                SimpleNamespace(exec=AsyncMock()),  # type: ignore[arg-type]
                ctx_ok,
            )
            await client.aclose()
            self.assertIsNone(ctx_ok.metadata)

            # 2. Sandbox transport failure sets context.metadata (even when initially None)
            # and raises HarborSandboxTransportError out of run().
            def _handler_exec(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_crash",
                                            "type": "function",
                                            "function": {
                                                "name": "shell_exec",
                                                "arguments": json.dumps(
                                                    {"id": "s1", "command": "ls"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                )

            async def _crashing_exec(*args, **kwargs):
                raise OSError("docker daemon socket disconnected")

            client2 = httpx.AsyncClient(transport=httpx.MockTransport(_handler_exec))
            agent2 = CamelHarborAgent(
                logs_dir=Path(tmp) / "logs2",
                model_name="openai/default",
                api_base="http://127.0.0.1:9000/v1",
                llm_kwargs={"api_key": "sk-test-a1b"},
                http_client=client2,
            )
            ctx_crash = AgentContext()
            self.assertIsNone(ctx_crash.metadata)
            with self.assertRaises(HarborSandboxTransportError):
                await agent2.run(
                    "do task",
                    SimpleNamespace(exec=_crashing_exec),  # type: ignore[arg-type]
                    ctx_crash,
                )
            await client2.aclose()
            self.assertIsInstance(ctx_crash.metadata, dict)
            self.assertEqual(
                ctx_crash.metadata.get("harbor_infra_error_code"),
                SANDBOX_TRANSPORT_ERROR_CODE,
            )

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_a1_infra_error_precedence_over_rewards_and_model_penalties(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "a1-prec-task")
            wf = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="terminus-2",
                    environment_type="docker",
                    keep_trial_artifacts="none",
                    agent_timeout_as_zero=True,
                ),
                trials_root=str(root / "trials"),
            )

            async def _run_result(fake_result: Any):
                class StubTrial:
                    async def run(self):
                        return fake_result

                async def fake_create(cfg):
                    return StubTrial()

                with patch.object(
                    harbor_trial_mod.Trial, "create", side_effect=fake_create
                ):
                    return await wf.run(
                        {"task_id": "a1-prec-task", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-a1-prec",
                    )

            # 1. Harbor 0.25-0.27 reward_valid=False with populated reward -> rejected!
            r_invalid = _make_fake_trial_result(
                rewards={"reward": 1.0}, exception_type="ApiRateLimitError"
            )
            r_invalid.reward_valid = False

            async def assert_rejected(result, reason):
                outcome = await _run_result(result)
                self.assertEqual(outcome.status, "env_error")
                self.assertEqual(outcome.reason, reason)
                self.assertIsNone(outcome.reward)

            await assert_rejected(r_invalid, "ApiRateLimitError")

            # 2. Lost sandbox connection (HarborSandboxTransportError / OSError) EVEN WITH
            # reward_valid=True and populated reward=1.0 -> rejected!
            for exc_name in ("HarborSandboxTransportError", "OSError"):
                r_transport = _make_fake_trial_result(
                    rewards={"reward": 1.0}, exception_type=exc_name
                )
                r_transport.reward_valid = True
                await assert_rejected(r_transport, exc_name)

            # 3. Step-local agent_result.metadata infra error code with reward_valid=True -> rejected!
            r_step_meta = _make_fake_trial_result(rewards={"reward": 1.0})
            r_step_meta.reward_valid = True
            r_step_meta.step_results = [
                SimpleNamespace(
                    step_name="step0",
                    exception_info=None,
                    agent_result=SimpleNamespace(
                        metadata={"harbor_infra_error_code": "sandbox_transport_error"}
                    ),
                )
            ]
            await assert_rejected(r_step_meta, "sandbox_transport_error")

            # 4. Early model error + later step-level NetworkConnectionError -> rejected!
            r_early_model_late_net = _make_fake_trial_result(
                exception_type="ContextWindowExceededError"
            )
            r_early_model_late_net.verifier = None
            r_early_model_late_net.step_results = [
                SimpleNamespace(
                    step_name="step1",
                    exception_info=SimpleNamespace(
                        exception_type="NetworkConnectionError",
                        exception_message="reset by peer",
                    ),
                    agent_result=None,
                )
            ]
            await assert_rejected(r_early_model_late_net, "NetworkConnectionError")

            # 5. AgentTimeoutError followed by missing reward file (empty verifier_result)
            # -> rejected as an environmental error, without a model penalty.
            r_to_missing = _make_fake_trial_result(exception_type="AgentTimeoutError")
            r_to_missing.reward_valid = False
            await assert_rejected(r_to_missing, "AgentTimeoutError")

            # Harbor 0.24 path (reward_valid absent) with AgentTimeoutError & no rewards -> rejected!
            r_to_missing_24 = _make_fake_trial_result(
                exception_type="AgentTimeoutError"
            )
            await assert_rejected(r_to_missing_24, "AgentTimeoutError")

            # 6. Valid graded AgentTimeoutError (0.0 and 1.0) and clean measured 0.0 survive!
            for expected_val in (0.0, 1.0):
                r_to_ok = _make_fake_trial_result(
                    rewards={"reward": expected_val},
                    exception_type="AgentTimeoutError",
                )
                r_to_ok.reward_valid = True
                out = await _run_result(r_to_ok)
                self.assertEqual(out.status, "ok")
                self.assertAlmostEqual(out.reward, expected_val)

            r_clean_zero = _make_fake_trial_result(rewards={"reward": 0.0})
            r_clean_zero.reward_valid = True
            out_zero = await _run_result(r_clean_zero)
            self.assertEqual(out_zero.status, "ok")
            self.assertAlmostEqual(out_zero.reward, 0.0)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_multistep_mean_requires_all_attempted_grades(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "step-test")
            wf = HarborAgentWorkflow(trials_root=str(root / "trials"))
            result = _make_fake_trial_result()
            first = _make_fake_trial_result(rewards={"reward": 1.0})
            last = _make_fake_trial_result(exception_type="AgentTimeoutError")
            result.step_results = [first, last]
            result.reward_valid = True

            async def evaluate():
                # Use Harbor's mean. A step without a result is excluded.
                result.verifier_result = harbor_trial_mod.Trial._aggregate_step_rewards(
                    SimpleNamespace(result=result)
                )
                trial = SimpleNamespace(run=AsyncMock(return_value=result))
                with patch.object(harbor_trial_mod.Trial, "create", return_value=trial):
                    return await wf.run(
                        {"task_path": str(task_dir)},
                        base_url="http://127.0.0.1:9000",
                        api_key="unit-test-key",
                    )

            for grade in (None, SimpleNamespace(rewards={})):
                last.verifier_result = grade
                out = await evaluate()
                if grade is None:
                    self.assertEqual(result.verifier_result.rewards["reward"], 1.0)
                self.assertEqual(out.status, "env_error")
                self.assertEqual(out.reason, "MissingStepVerifierReward")
                self.assertIsNone(out.reward)

            for value in (0.0, 1.0):
                last.verifier_result = SimpleNamespace(rewards={"reward": value})
                out = await evaluate()
                self.assertEqual(out.status, "ok")
                self.assertEqual(out.reward, (1.0 + value) / 2)

            last.verifier_result = SimpleNamespace(rewards={"reward": float("nan")})
            self.assertEqual((await evaluate()).reason, "InvalidStepVerifierReward")

            # A skipped verifier has no timing or grade.
            last.verifier = last.verifier_result = last.exception_info = None
            self.assertEqual((await evaluate()).reward, 1.0)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_a2_tb1_verifier_raw_binary_json_booleans_and_preclean(self) -> None:
        from harbor.models.trial.paths import TrialPaths
        from harbor.models.verifier.result import VerifierResult
        from harbor.verifier.verifier import (
            RewardFileEmptyError,
            RewardFileNotFoundError,
            Verifier,
            VerifierOutputParseError,
        )

        from examples.harbor.tb1_pass_ratio_verifier import preclean_verifier_dir

        with tempfile.TemporaryDirectory() as tmp:
            trial_paths = TrialPaths(trial_dir=Path(tmp))
            trial_paths.mkdir()
            vdir = trial_paths.verifier_dir
            reward_json = trial_paths.reward_json_path
            reward_txt = trial_paths.reward_text_path
            stdout_path = trial_paths.test_stdout_path
            ctrf_path = vdir / "ctrf.json"

            verifier = TB1PassRatioVerifier(
                task=SimpleNamespace(),  # type: ignore[arg-type]
                trial_paths=trial_paths,
                environment=SimpleNamespace(),  # type: ignore[arg-type]
            )
            # The Harbor parser hook receives the original boolean before
            # VerifierResult can coerce it to a numeric grade.
            for invalid in (
                {"reward": True},
                {"reward": False},
                {"score": 1},
                {"reward": 0.5},
                {"reward": 2},
            ):
                reward_json.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    verifier._parse_reward_json()

            # Numeric strings use Harbor's text parser followed by the binary check.
            for bad_txt in ("0.5\n", "true\n", "2\n", "   \n", ""):

                async def read_bad_text(self_arg, text=bad_txt):
                    reward_txt.write_text(text)
                    return VerifierResult(rewards=self_arg._parse_reward_text())

                with patch.object(Verifier, "verify", read_bad_text):
                    with self.assertRaises(
                        (ValueError, VerifierOutputParseError, RewardFileEmptyError)
                    ):
                        await verifier.verify()

            # Simulate a shared directory changing after the parent has parsed
            # its reward. The diagnostics and grade must use that same snapshot.
            for source in ("json", "text"):

                async def mutate_after_parse(self_arg, fmt=source):
                    if fmt == "json":
                        reward_json.write_text('{"reward": 0}')
                        parsed = self_arg._parse_reward_json()
                        reward_json.write_text('{"reward": 1}')
                    else:
                        reward_txt.write_text("0")
                        parsed = self_arg._parse_reward_text()
                        reward_txt.write_text("1")
                    return VerifierResult(rewards=parsed)

                with patch.object(Verifier, "verify", mutate_after_parse):
                    result = await verifier.verify()
                self.assertEqual(result.rewards["all_passed"], 0.0)
                self.assertEqual(result.rewards["binary_reward"], 0.0)

            # 3. Stale/agent-planted reward.json & ctrf.json (Harbor 0.24 hijack)
            # are wiped BEFORE super().verify(), and conflicting stdout cannot flip 0 -> 1.
            reward_json.write_text(json.dumps({"reward": 1}))
            ctrf_path.write_text(
                json.dumps({"results": {"summary": {"tests": 3, "passed": 3}}})
            )

            async def _super_after_clean(self_arg):
                # Preclean must have removed stale reward.json & ctrf.json before test.sh runs!
                self.assertFalse(reward_json.exists())
                self.assertFalse(ctrf_path.exists())
                stdout_path.write_text("==== 5 passed in 0.12s ====\n")
                reward_txt.write_text("0\n")
                return VerifierResult(rewards={"reward": 0.0})

            with patch.object(Verifier, "verify", _super_after_clean):
                out = await verifier.verify()
            self.assertAlmostEqual(out.rewards["binary_reward"], 0.0)
            self.assertAlmostEqual(out.rewards["all_passed"], 0.0)
            self.assertAlmostEqual(out.rewards["reward"], 0.0)
            self.assertAlmostEqual(out.rewards["verifier_disagreement"], 1.0)

            # 4. Distinct missing-file vs empty-file exceptions propagate untouched
            preclean_verifier_dir(vdir)
            for err_cls in (RewardFileNotFoundError, RewardFileEmptyError):

                async def _raise_err(self_arg, _cls=err_cls):
                    stdout_path.write_text("==== 3 passed in 0.1s ====\n")
                    raise _cls("missing/empty")

                with patch.object(Verifier, "verify", _raise_err):
                    with self.assertRaises(err_cls):
                        await verifier.verify()

    def test_a3_startup_guard_filter_circuit_breaker_and_unusable_groups(self) -> None:
        from examples.harbor.train import validate_dynamic_filter_config
        from examples.harbor.workflow import (
            filter_mixed_reward_group,
            reset_mixed_reward_filter_state,
        )

        # 1. Startup guard rejects n_samples < 2 with filter_mixed_reward_group
        with self.assertRaises(ValueError):
            validate_dynamic_filter_config(
                "examples.harbor.workflow.filter_mixed_reward_group", 1
            )
        validate_dynamic_filter_config(
            "examples.harbor.workflow.filter_mixed_reward_group", 2
        )

        # 2. filter_mixed_reward_group aborts on all-zero and all-one streaks
        reset_mixed_reward_filter_state("test-all0")
        for _ in range(3):
            self.assertFalse(
                filter_mixed_reward_group(
                    {"rewards": [0.0, 0.0, 0.0, 0.0]},
                    max_consecutive_rejections=4,
                    run_key="test-all0",
                )
            )
        with self.assertRaises(Exception):
            filter_mixed_reward_group(
                {"rewards": [0.0, 0.0, 0.0, 0.0]},
                max_consecutive_rejections=4,
                run_key="test-all0",
            )

        reset_mixed_reward_filter_state("test-all1")
        for _ in range(2):
            self.assertFalse(
                filter_mixed_reward_group(
                    {"rewards": [1.0, 1.0]},
                    max_consecutive_rejections=3,
                    run_key="test-all1",
                )
            )
        with self.assertRaises(Exception):
            filter_mixed_reward_group(
                {"rewards": [1.0, 1.0]},
                max_consecutive_rejections=3,
                run_key="test-all1",
            )

        # 3. Intermittent mixed group resets streak and continues
        reset_mixed_reward_filter_state("test-recover")
        for _ in range(2):
            self.assertFalse(
                filter_mixed_reward_group(
                    {"rewards": [0.0, 0.0]},
                    max_consecutive_rejections=3,
                    run_key="test-recover",
                )
            )
        self.assertTrue(
            filter_mixed_reward_group(
                {"rewards": [0.0, 1.0]},
                max_consecutive_rejections=3,
                run_key="test-recover",
            )
        )
        for _ in range(2):
            self.assertFalse(
                filter_mixed_reward_group(
                    {"rewards": [1.0, 1.0]},
                    max_consecutive_rejections=3,
                    run_key="test-recover",
                )
            )

        # 4. record_group_metrics catches all-missing (0 survivors) & singleton (1 survivor)
        # streams even when filter_mixed_reward_group is never invoked!
        wf = HarborAgentWorkflow(
            harbor_config=HarborConfig(max_consecutive_unusable_groups=3)
        )
        wf.record_group_metrics({}, [None, None, None, None], 4)
        wf.record_group_metrics({}, [1.0, None, None, None], 4)
        # Intermittent usable group resets streak
        wf.record_group_metrics({}, [1.0, 0.0, None, None], 4)
        wf.record_group_metrics({}, [None, None, None, None], 4)
        wf.record_group_metrics({}, [0.0, None, None, None], 4)
        with self.assertRaises(Exception):
            wf.record_group_metrics({}, [None, None, None, None], 4)

    def test_a3_prepare_batch_watchdog_progress_reset_stall_and_cleanup(self) -> None:
        import threading
        import time

        from examples.harbor.train import install_collection_stall_watchdog

        class FakeStalenessManager:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.accepted = 0
                self.rejected = 0
                self.running = 2
                self.enqueued = 0

            def get_stats(self):
                with self.lock:
                    return SimpleNamespace(
                        accepted=self.accepted,
                        rejected=self.rejected,
                        running=self.running,
                        enqueued=self.enqueued,
                    )

        class FakeDispatcher:
            def __init__(self) -> None:
                self.failed_event = threading.Event()
                self.failure: Exception | None = None

            def fail(self, exc: Exception) -> None:
                self.failure = exc
                self.failed_event.set()

        # 1. Slow-but-progressing batch: total time > max_stall_seconds, but each
        # acceptance arrives before max_stall_seconds -> completes without abort!
        sm1 = FakeStalenessManager()
        disp1 = FakeDispatcher()
        actor1 = SimpleNamespace()

        def _slow_progressing_prepare(*args, **kwargs):
            for _ in range(3):
                time.sleep(0.08)
                with sm1.lock:
                    sm1.accepted += 1
            return ["ok"]

        actor1.prepare_batch = _slow_progressing_prepare
        trainer1 = SimpleNamespace(
            actor=actor1,
            rollout=SimpleNamespace(staleness_manager=sm1, dispatcher=disp1),
        )
        handle1 = install_collection_stall_watchdog(
            trainer1, max_stall_seconds=0.16, poll_interval_seconds=0.02
        )
        # Total ~0.24s > 0.16s, but max gap ~0.08s < 0.16s -> no false abort!
        self.assertEqual(trainer1.actor.prepare_batch(), ["ok"])
        self.assertFalse(disp1.failed_event.is_set())
        self.assertFalse(handle1["last_watchdog"].triggered)
        self.assertEqual(handle1["armed_calls"], 1)

        # Outside prepare_batch (e.g. eval or weight update), watchdog is disarmed!
        time.sleep(0.22)
        self.assertFalse(disp1.failed_event.is_set())
        handle1["restore"]()

        # 2. Stalled batch (pruned groups / hung RPC / zero acceptances): triggers
        # dispatcher.fail(), wakes blocked collector, and runs cleanup cleanly!
        sm2 = FakeStalenessManager()
        disp2 = FakeDispatcher()
        cleaned_up = {"done": False}
        actor2 = SimpleNamespace()

        def _stalled_prepare(*args, **kwargs):
            try:
                if disp2.failed_event.wait(timeout=2.0):
                    assert disp2.failure is not None
                    raise disp2.failure
                return []
            finally:
                cleaned_up["done"] = True

        actor2.prepare_batch = _stalled_prepare
        trainer2 = SimpleNamespace(
            actor=actor2,
            rollout=SimpleNamespace(staleness_manager=sm2, dispatcher=disp2),
        )
        handle2 = install_collection_stall_watchdog(
            trainer2, max_stall_seconds=0.10, poll_interval_seconds=0.02
        )
        with self.assertRaises(RuntimeError) as err_ctx:
            trainer2.actor.prepare_batch()
        self.assertIn("stalled", str(err_ctx.exception).lower())
        self.assertTrue(handle2["last_watchdog"].triggered)
        self.assertTrue(cleaned_up["done"])
        handle2["restore"]()

    def test_c1_source_id_preservation_identity_split_and_overlap_guard(self) -> None:
        from examples.harbor.dataset import check_train_eval_overlap

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks_root = root / "tasks"
            _write_minimal_task(tasks_root, "alpha", multi_step=True)
            _write_minimal_task(tasks_root, "beta")
            _write_minimal_task(tasks_root, "gamma")
            # Manifest repeats alpha twice (once by dir name, once by task_id demo/alpha)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    [
                        json.dumps({"task_name": "alpha"}),
                        json.dumps({"task_name": "demo/alpha"}),
                        json.dumps({"task_name": "beta"}),
                        json.dumps({"task_name": "gamma"}),
                    ]
                )
                + "\n"
            )
            ordered = load_manifest_ordered_tasks(manifest, tasks_root)
            self.assertEqual(ordered[0]["source_task_id"], "demo/alpha")
            self.assertEqual(ordered[0]["task_id"], "alpha")
            self.assertEqual(ordered[1]["source_task_id"], "demo/alpha")

            # Same-directory manifest aliases must NEVER straddle train/val split!
            for seed in range(10):
                tr, va = split_task_records(ordered, val_split_ratio=0.5, seed=seed)
                check_train_eval_overlap(tr, va)

            # Same task copied under two different roots also kept together and caught!
            copy_root = root / "copy_root"
            _write_minimal_task(copy_root, "alpha")
            copy_recs = discover_local_tasks(copy_root)
            combined = ordered + copy_recs
            for seed in range(5):
                tr, va = split_task_records(combined, val_split_ratio=0.5, seed=seed)
                check_train_eval_overlap(tr, va)

            # Explicit overlap check catches both identical paths and copied same-ID tasks
            with self.assertRaises(ValueError):
                check_train_eval_overlap(ordered, copy_recs)
            with self.assertRaises(ValueError):
                check_train_eval_overlap(ordered[:1], ordered[1:2])

    def test_c1_c2_eval_completeness_slot_parsing_tracer_and_overflow_events(
        self,
    ) -> None:
        from examples.harbor.scripts.compare_tbench_alignment import (
            load_session_tracer_groups,
            parse_main_log_context_overflow_sessions,
            parse_session_repeat_slot,
            summarize_eval_rollouts,
        )

        # Retry-suffixed session IDs parse original repeat slot accurately
        self.assertEqual(parse_session_repeat_slot("12:2-abcdef"), 2)
        self.assertEqual(parse_session_repeat_slot("12:2:retry3-abcdef"), 2)
        self.assertIsNone(parse_session_repeat_slot("no-slot"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_root = root / "eval-rollout"
            v0 = eval_root / "0"
            v0.mkdir(parents=True)

            # 1. Missing repeat: A=[1,1,1], B=[0] -> equal_task=0.5, pooled=0.75 (NOT 0.8333!)
            # Plus duplicate session_id detected BEFORE dedup!
            def _eval_row(tid: int, tname: str, slot: int, sid: str, rew: float):
                return json.dumps(
                    {
                        "task_id": tid,
                        "sample_idx": slot,
                        "session_id": sid,
                        "reward": rew,
                        "prompt_len": 10,
                        "seqlen": 25,
                        "completion": "ok",
                        "segments": [{"role": "gen", "text": "ok"}],
                        "metadata": {
                            "harbor_task_id": tname,
                            "harbor_rewards": {"all_passed": rew, "pass_ratio": rew},
                        },
                    }
                )

            (v0 / "0.jsonl").write_text(
                "\n".join(
                    [
                        _eval_row(0, "task-a", 0, "0:0-aaa", 1.0),
                        _eval_row(0, "task-a", 1, "0:1:attempt2-bbb", 1.0),
                        _eval_row(0, "task-a", 2, "0:2-ccc", 1.0),
                        # Duplicate session_id must be flagged before deduplication!
                        _eval_row(0, "task-a", 2, "0:2-ccc", 1.0),
                    ]
                )
                + "\n"
            )
            (v0 / "1.jsonl").write_text(
                _eval_row(1, "task-b", 0, "1:0-ddd", 0.0) + "\n"
            )

            ckpts = summarize_eval_rollouts(
                eval_root,
                expected_tasks={"task-a", "task-b", "task-c"},
                expected_task_count=3,
                expected_repeats=3,
            )
            self.assertEqual(len(ckpts), 1)
            ck = ckpts[0]
            self.assertAlmostEqual(ck["equal_task_pass1"], 0.5)
            self.assertAlmostEqual(ck["pooled_pass1"], 0.75)
            self.assertEqual(ck["duplicate_session_count"], 1)
            self.assertEqual(ck["missing_expected_tasks"], ["task-c"])
            self.assertIn("task-b", ck["incomplete_tasks"])
            self.assertTrue(len(ck["audit_errors"]) >= 3)

            # 2. Training audit: original_reward-first admission, zero-row tracer group,
            # unknown requested_slots when tracer absent, and main-log overflow events!
            main_log = root / "main.log"
            main_log.write_text(
                "ProxyRolloutServer WARNING: Session 10:0-ovf1 exceeded its context window: 21000 > 20480\n"
                "ProxyRolloutServer WARNING: Session 10:1-ovf2 exceeded its context window: 21000 > 20480\n"
            )
            ovf_sids = parse_main_log_context_overflow_sessions(main_log)
            self.assertEqual(ovf_sids, {"10:0-ovf1", "10:1-ovf2"})

            tracer_path = root / "sessions-r0.jsonl"
            tracer_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "task_id": 10,
                                "session_id": 1,
                                "role": "rollout",
                                "status": "accepted",
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": 10,
                                "session_id": 2,
                                "role": "rollout",
                                "status": "accepted",
                            }
                        ),
                        # Group 11 had 2 requested slots but 0 exported rows!
                        json.dumps(
                            {
                                "task_id": 11,
                                "session_id": 3,
                                "role": "rollout",
                                "status": "rejected",
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": 11,
                                "session_id": 4,
                                "role": "rollout",
                                "status": "rejected",
                            }
                        ),
                    ]
                )
                + "\n"
            )
            tracer_groups = load_session_tracer_groups(tracer_path)

            train_recs = [
                {
                    "_version_dir": 0,
                    "task_id": 10,
                    "session_id": "10:0-ovf1",
                    # Context-overflow override: verifier passed (1.0), effective reward=0.0
                    "reward": 0.0,
                    "original_reward": 0.0,
                    "prompt_len": 10,
                    "seqlen": 50,
                    "completion": "ok",
                    "metadata": {
                        "harbor_task_id": "t10",
                        "harbor_rewards": {"all_passed": 1.0, "pass_ratio": 1.0},
                    },
                },
                {
                    "_version_dir": 0,
                    "task_id": 10,
                    "session_id": "10:1-ok2",
                    "reward": 1.0,
                    "original_reward": 1.0,
                    "prompt_len": 10,
                    "seqlen": 50,
                    "completion": "ok",
                    "metadata": {
                        "harbor_task_id": "t10",
                        "harbor_rewards": {"all_passed": 1.0, "pass_ratio": 1.0},
                    },
                },
            ]

            # Without tracer: requested_slots must be None (unknown)
            summary_no_tracer = audit_rollouts(
                train_recs,
                expected_min_versions=1,
                eval_checkpoints=ckpts,
                expected_eval_checkpoints=[0, 5],
            )
            self.assertFalse(summary_no_tracer["passed"])
            self.assertIsNone(
                summary_no_tracer["population_summary"]["requested_slots"]
            )
            self.assertTrue(
                any(
                    "Missing expected eval checkpoint" in e
                    for e in summary_no_tracer["errors"]
                )
            )

            # With tracer & overflow log: reconciles zero-row group 11 & separates overrides vs overflows
            summary_with_tracer = audit_rollouts(
                train_recs,
                expected_min_versions=1,
                session_tracer_groups=tracer_groups,
                overflow_session_ids=ovf_sids,
            )
            self.assertTrue(summary_with_tracer["passed"])
            pop = summary_with_tracer["population_summary"]
            self.assertEqual(pop["requested_slots"], 4)
            self.assertEqual(pop["exported_rows"], 2)
            self.assertEqual(pop["zero_row_submitted_groups"], [11])
            self.assertEqual(pop["reward_override_count"], 1)
            self.assertEqual(pop["context_overflow_event_count"], 1)
            self.assertEqual(pop["exported_verifier_passes"], 2)
            self.assertEqual(pop["exported_effective_passes"], 1)

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_c3_camel_credential_ref_concurrency_and_zero_persistence(
        self,
    ) -> None:
        from harbor.agents.factory import AgentFactory
        from harbor.models.agent.context import AgentContext
        from pydantic import ValidationError

        from examples.harbor.camel_harbor_agent import (
            CamelHarborOptions,
            register_ephemeral_credential,
            release_ephemeral_credential,
            resolve_ephemeral_credential,
        )

        # 1. CamelHarborOptions accepts credential_ref and still forbids unknown keys
        opts = CamelHarborOptions(credential_ref="cred-test")
        self.assertEqual(opts.credential_ref, "cred-test")
        with self.assertRaises(ValidationError):
            CamelHarborOptions(nonexistent_extra_option=True)  # type: ignore[call-arg]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "camel-cred-task")

            # 2. Missing/expired credential_ref fails closed EVEN when ambient key is set!
            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-wrong-ambient"}):
                bad_agent = CamelHarborAgent(
                    logs_dir=root / "bad_logs",
                    model_name="openai/default",
                    api_base="http://127.0.0.1:9000/v1",
                    credential_ref="cred-missing-expired",
                )
                with self.assertRaises(ValueError):
                    bad_agent._resolve_endpoint_and_key()

            # 3. Real AgentFactory + two simultaneous CamelHarborAgent sessions under both
            # absent AND conflicting ambient OPENAI_API_KEY -> zero secret in env/kwargs/disk!
            for ambient in (None, "sk-wrong-ambient"):
                env_patch = {"OPENAI_API_KEY": ambient} if ambient is not None else {}
                clear_keys = ambient is None
                with patch.dict(os.environ, env_patch, clear=False):
                    if clear_keys:
                        os.environ.pop("OPENAI_API_KEY", None)
                    wf = HarborAgentWorkflow(
                        harbor_config=HarborConfig(
                            agent_name="camel-harbor-agent",
                            agent_import_path="examples.harbor.camel_harbor_agent:CamelHarborAgent",
                            environment_type="docker",
                        )
                    )
                    ref_a = register_ephemeral_credential("sk-sess-camel-a")
                    ref_b = register_ephemeral_credential("sk-sess-camel-b")
                    try:
                        tc_a = wf.build_trial_config(
                            task_path=task_dir,
                            task_id="camel-cred-task",
                            trials_dir=root / "t_a",
                            base_url="http://127.0.0.1:9001",
                            api_key="sk-sess-camel-a",
                            credential_ref=ref_a,
                        )
                        tc_b = wf.build_trial_config(
                            task_path=task_dir,
                            task_id="camel-cred-task",
                            trials_dir=root / "t_b",
                            base_url="http://127.0.0.1:9001",
                            api_key="sk-sess-camel-b",
                            credential_ref=ref_b,
                        )
                        # Zero secrets in AgentConfig.env, kwargs, or serialized config JSON!
                        for tc, secret in (
                            (tc_a, "sk-sess-camel-a"),
                            (tc_b, "sk-sess-camel-b"),
                        ):
                            self.assertNotIn("OPENAI_API_KEY", tc.agent.env)
                            self.assertNotIn(secret, tc.model_dump_json())

                        logs_a = root / f"logs_a_{ambient}"
                        logs_b = root / f"logs_b_{ambient}"
                        logs_a.mkdir(exist_ok=True)
                        logs_b.mkdir(exist_ok=True)
                        agent_a = AgentFactory.create_agent_from_config(
                            tc_a.agent, logs_dir=logs_a
                        )
                        agent_b = AgentFactory.create_agent_from_config(
                            tc_b.agent, logs_dir=logs_b
                        )

                        seen_auth: list[str] = []

                        def _auth_handler(req: httpx.Request) -> httpx.Response:
                            seen_auth.append(req.headers.get("Authorization", ""))
                            return httpx.Response(
                                200,
                                json={
                                    "choices": [
                                        {
                                            "message": {
                                                "role": "assistant",
                                                "content": "done",
                                            }
                                        }
                                    ],
                                    "usage": {
                                        "prompt_tokens": 5,
                                        "completion_tokens": 2,
                                    },
                                },
                            )

                        client_a = httpx.AsyncClient(
                            transport=httpx.MockTransport(_auth_handler)
                        )
                        client_b = httpx.AsyncClient(
                            transport=httpx.MockTransport(_auth_handler)
                        )
                        agent_a._injected_http_client = client_a
                        agent_b._injected_http_client = client_b
                        await asyncio.gather(
                            agent_a.run(
                                "hi",
                                SimpleNamespace(exec=AsyncMock()),  # type: ignore[arg-type]
                                AgentContext(),
                            ),
                            agent_b.run(
                                "hi",
                                SimpleNamespace(exec=AsyncMock()),  # type: ignore[arg-type]
                                AgentContext(),
                            ),
                        )
                        await client_a.aclose()
                        await client_b.aclose()
                        self.assertEqual(
                            sorted(seen_auth),
                            ["Bearer sk-sess-camel-a", "Bearer sk-sess-camel-b"],
                        )
                        # Transcripts must contain zero secrets!
                        for lg, sec in (
                            (logs_a, "sk-sess-camel-a"),
                            (logs_b, "sk-sess-camel-b"),
                        ):
                            transcript = (
                                lg / "camel_harbor_transcript.json"
                            ).read_text()
                            self.assertNotIn(sec, transcript)
                    finally:
                        release_ephemeral_credential(ref_a)
                        release_ephemeral_credential(ref_b)

            # 4. credential_ref released on Trial.create failure AND on CancelledError
            wf_life = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="camel-harbor-agent",
                    agent_import_path="examples.harbor.camel_harbor_agent:CamelHarborAgent",
                    environment_type="docker",
                    keep_trial_artifacts="none",
                ),
                trials_root=str(root / "life_trials"),
            )
            captured_refs: list[str] = []

            async def _fail_create(cfg):
                captured_refs.append(cfg.agent.kwargs["credential_ref"])
                raise RuntimeError("docker unavailable")

            with patch.object(
                harbor_trial_mod.Trial, "create", side_effect=_fail_create
            ):
                with self.assertRaises(RuntimeError):
                    await wf_life.run(
                        {"task_id": "camel-cred-task", "task_path": str(task_dir)},
                        base_url="http://127.0.0.1:9001",
                        api_key="sk-sess-create-fail",
                    )
            self.assertEqual(len(captured_refs), 1)
            with self.assertRaises(ValueError):
                resolve_ephemeral_credential(captured_refs[0])

            class HangingTrial:
                def __init__(self, cfg):
                    captured_refs.append(cfg.agent.kwargs["credential_ref"])

                async def run(self):
                    await asyncio.sleep(10)

            async def _create_hang(cfg):
                return HangingTrial(cfg)

            with patch.object(
                harbor_trial_mod.Trial, "create", side_effect=_create_hang
            ):
                task = asyncio.create_task(
                    wf_life.run(
                        {"task_id": "camel-cred-task", "task_path": str(task_dir)},
                        base_url="http://127.0.0.1:9001",
                        api_key="sk-sess-cancel",
                    )
                )
                await asyncio.sleep(0.05)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertEqual(len(captured_refs), 2)
            with self.assertRaises(ValueError):
                resolve_ephemeral_credential(captured_refs[1])

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_terminus_trajectories_are_safe_before_upload(self) -> None:
        from harbor.agents.factory import AgentFactory
        from harbor.models.agent.context import AgentContext
        from harbor.models.trajectories import Step
        from harbor.trial.trial import Trial

        from examples.harbor.camel_harbor_agent import release_ephemeral_credential

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = "sk-sess-no-disk"
            ref = _test_credential(self, secret)
            wf = HarborAgentWorkflow(gen_args={"max_completion_tokens": 256})
            tc = wf.build_trial_config(
                task_path=_write_minimal_task(root, "t2"),
                task_id="t2",
                trials_dir=root / "trials",
                base_url="http://127.0.0.1:9001",
                api_key=secret,
                credential_ref=ref,
            )
            if hasattr(AgentFactory, "run_preflight"):
                AgentFactory.run_preflight(tc.agent)
            self.assertNotIn(secret, tc.model_dump_json())
            logs = root / "agent"
            logs.mkdir()
            agent = AgentFactory.create_agent_from_config(tc.agent, logs_dir=logs)
            self.assertEqual(agent._llm._llm_kwargs["api_key"], secret)
            self.assertNotIn(secret, agent.options.model_dump_json())

            agent._context = AgentContext(n_input_tokens=1, n_output_tokens=2)
            agent._trajectory_steps = [Step(step_id=1, source="user", message="Test")]
            agent._dump_trajectory()
            trajectory = (logs / "trajectory.json").read_text()
            self.assertNotIn(secret, trajectory)
            self.assertEqual(
                json.loads(trajectory)["agent"]["extra"]["llm_kwargs"]["max_tokens"],
                256,
            )

            # Exercise both the shared-mount and non-mounted Harbor upload paths
            # while the key is still live and before the workflow cleans anything.
            for mounted in (True, False):
                upload = AsyncMock()
                trial = SimpleNamespace(
                    agent_environment=SimpleNamespace(
                        capabilities=SimpleNamespace(mounted=mounted),
                        is_path_mounted=lambda *args, mounted=mounted: mounted,
                        upload_dir=upload,
                    ),
                    paths=SimpleNamespace(agent_dir=logs),
                    agent_env_paths=SimpleNamespace(agent_dir=Path("/logs/agent")),
                    user_agent=None,
                )
                trial._upload_role_logs = Trial._upload_role_logs.__get__(trial)
                await Trial._upload_agent_logs(trial)
                if mounted:
                    upload.assert_not_awaited()
                else:
                    upload.assert_awaited_once_with(
                        source_dir=logs, target_dir="/logs/agent"
                    )
                for path in logs.rglob("*"):
                    if path.is_file():
                        self.assertNotIn(secret.encode(), path.read_bytes())

            release_ephemeral_credential(ref)
            with patch.dict(os.environ, {"OPENAI_API_KEY": "ambient"}):
                with self.assertRaisesRegex(ValueError, "expired"):
                    AgentFactory.create_agent_from_config(tc.agent, logs_dir=logs)

    def test_partial_cleanup_scrubs_remaining_files(self) -> None:
        wf = HarborAgentWorkflow(harbor_config={"keep_trial_artifacts": "none"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "trial.log"
            log.write_text("sk-sess-remnant")
            with patch(
                "examples.harbor.workflow.shutil.rmtree", side_effect=PermissionError
            ):
                failed = wf._maybe_cleanup_trial_dir(
                    root, failed=False, secrets_to_scrub={"sk-sess-remnant"}
                )
            self.assertEqual(failed, [])
            self.assertEqual(log.read_text(), "[REDACTED]")

    @unittest.skipUnless(HAS_HARBOR, "harbor package not installed")
    async def test_c3_terminus2_ambient_isolation_agent_env_rejection_and_scrubbing(
        self,
    ) -> None:
        from harbor.agents.factory import AgentFactory

        from examples.harbor.workflow import (
            _scrub_trial_artifacts,
            validate_harbor_runtime_config,
        )

        # 1. Conflicting credential env vars in explicit host-side agent_env are rejected
        with self.assertRaises(ValueError):
            validate_harbor_runtime_config(
                HarborConfig(
                    agent_name="terminus-2",
                    agent_env={"OPENAI_API_KEY": "sk-leaked"},
                )
            )
        with self.assertRaises(ValueError):
            validate_harbor_runtime_config(
                HarborConfig(
                    agent_name="camel-harbor-agent",
                    agent_import_path="examples.harbor.camel_harbor_agent:CamelHarborAgent",
                    agent_env={"ANTHROPIC_API_KEY": "sk-leaked"},
                )
            )

        # 2. Terminus2 uses explicit per-session key even under absent or conflicting ambient env
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = _write_minimal_task(root, "t2-cred-task")
            for ambient in (None, "sk-wrong-ambient"):
                with patch.dict(
                    os.environ,
                    {"OPENAI_API_KEY": ambient} if ambient is not None else {},
                    clear=False,
                ):
                    if ambient is None:
                        os.environ.pop("OPENAI_API_KEY", None)
                    wf = HarborAgentWorkflow(
                        harbor_config=HarborConfig(
                            agent_name="terminus-2",
                            environment_type="docker",
                        )
                    )
                    tc = wf.build_trial_config(
                        task_path=task_dir,
                        task_id="t2-cred-task",
                        trials_dir=root / f"t2_{ambient}",
                        base_url="http://10.0.0.2:8888",
                        api_key="sk-sess-t2-real",
                        credential_ref=_test_credential(self, "sk-sess-t2-real"),
                    )
                    self.assertNotIn("OPENAI_API_KEY", tc.agent.env)
                    logs_dir = root / f"t2_logs_{ambient}"
                    logs_dir.mkdir(exist_ok=True)
                    t2 = AgentFactory.create_agent_from_config(
                        tc.agent, logs_dir=logs_dir
                    )
                    self.assertEqual(
                        t2._llm._llm_kwargs.get("api_key"), "sk-sess-t2-real"
                    )

            # 3. _scrub_trial_artifacts redacts live trial files, skips symlinks safely,
            # and reports unreadable/unwritable failed redactions explicitly!
            secret = "sk-sess-scrub-me-12345"
            outside = root / "outside_target.txt"
            outside.write_text(f"untouched {secret}\n")

            trial_dir = root / "retained_trial"
            (trial_dir / "agent").mkdir(parents=True)
            cfg_file = trial_dir / "config.json"
            traj_file = trial_dir / "agent" / "trajectory.json"
            log_file = trial_dir / "trial.log"
            cfg_file.write_text(json.dumps({"llm_kwargs": {"api_key": secret}}))
            traj_file.write_text(json.dumps({"extra": {"api_key": secret}}))
            log_file.write_text(f"auth header Bearer {secret}\n")
            link_path = trial_dir / "escape_link.txt"
            link_path.symlink_to(outside)

            failed_scrubs = _scrub_trial_artifacts(trial_dir, {secret})
            self.assertEqual(failed_scrubs, [])
            for p in (cfg_file, traj_file, log_file):
                content = p.read_text()
                self.assertNotIn(secret, content)
                self.assertIn("[REDACTED]", content)
            # Symlink target outside trial_dir MUST NOT be touched!
            self.assertIn(secret, outside.read_text())

            # Failed redaction (unwritable file) must be reported explicitly
            ro_file = trial_dir / "readonly.log"
            ro_file.write_text(f"leaked {secret}\n")
            ro_file.chmod(0o444)
            try:
                failed_ro = _scrub_trial_artifacts(trial_dir, {secret})
                # Root/superuser may ignore 0444; skip assertion only if running as root
                if os.geteuid() != 0:
                    self.assertEqual(failed_ro, [str(ro_file)])
            finally:
                ro_file.chmod(0o644)

            # 4. Installed-agent control (mini-swe-agent) still receives env key
            wf_inst = HarborAgentWorkflow(
                harbor_config=HarborConfig(
                    agent_name="mini-swe-agent",
                    environment_type="docker",
                    container_proxy_host="host.docker.internal",
                )
            )
            tc_inst = wf_inst.build_trial_config(
                task_path=task_dir,
                task_id="t2-cred-task",
                trials_dir=root / "t_inst",
                base_url="http://127.0.0.1:8888",
                api_key="sk-sess-installed-ctrl",
            )
            self.assertEqual(
                tc_inst.agent.env["OPENAI_API_KEY"], "sk-sess-installed-ctrl"
            )


if __name__ == "__main__":
    unittest.main()
