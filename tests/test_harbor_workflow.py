# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for AReaL's Harbor RL integration (no GPU or Docker required)."""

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
from unittest.mock import AsyncMock, patch

import httpx

# Ensure AReaL repo root is importable when running via `python -m unittest`.
_AREAL_ROOT = Path(__file__).resolve().parents[1]
if str(_AREAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_AREAL_ROOT))

try:
    import harbor.trial.trial as harbor_trial_mod

    HAS_HARBOR = True
except ImportError:
    harbor_trial_mod = None  # type: ignore[assignment]
    HAS_HARBOR = False

try:
    import areal.api.cli_args as _areal_cli_check  # noqa: F401

    HAS_AREAL_CLI = True
except Exception:
    HAS_AREAL_CLI = False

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
from examples.harbor.online_driver import (  # noqa: E402
    AReaLOnlineGatewayClient,
    run_online_episode,
)
from examples.harbor.online_driver import (  # noqa: E402
    parse_args as parse_online_driver_args,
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

        # Tier 2 installed agent on local docker appends /v1 for OpenAI Responses
        url, host = resolve_proxy_endpoint(
            base_url="http://localhost:9001",
            api_format="openai_responses",
            environment_type="docker",
            installed_agent=True,
            agent_name="codex",
            container_proxy_host="172.17.0.1",
        )
        self.assertEqual(url, "http://172.17.0.1:9001/v1")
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
            }

        class FakeTerminusAgent:
            options_model = FakeTerminusOptions

        class FakeEnum(str):
            pass

        # Modern Harbor schema populates first-class AgentConfig connection fields
        conn, env, kwargs = _build_agent_connection_fields(
            agent_config_cls=ModernAgentConfig,
            agent_cls=FakeTerminusAgent,
            base_kwargs={"max_turns": 10},
            base_env={"EXTRA": "1"},
            resolved_base_url="http://10.0.0.2:8888/v1",
            api_format="openai_responses",
            key_env_name="OPENAI_API_KEY",
            api_key="sk-sess-modern",
            skip_model_parsing=True,
            model_api_format_cls=FakeEnum,
        )
        self.assertEqual(conn["base_url"], "http://10.0.0.2:8888/v1")
        self.assertEqual(conn["model_api_key_name"], "OPENAI_API_KEY")
        self.assertEqual(conn["model_api_format"], "openai_responses")
        self.assertTrue(conn["skip_model_parsing"])
        self.assertEqual(env["OPENAI_API_KEY"], "sk-sess-modern")
        self.assertEqual(env["EXTRA"], "1")
        self.assertNotIn("api_base", kwargs)

        # Legacy Harbor 0.24.x schema delivers URL/key via env + Terminus options
        conn_l, env_l, kwargs_l = _build_agent_connection_fields(
            agent_config_cls=LegacyAgentConfig,
            agent_cls=FakeTerminusAgent,
            base_kwargs={"max_turns": 10},
            base_env={},
            resolved_base_url="http://10.0.0.2:8888/v1",
            api_format="openai_responses",
            key_env_name="OPENAI_API_KEY",
            api_key="sk-sess-legacy",
            skip_model_parsing=False,
        )
        self.assertEqual(conn_l, {})
        self.assertEqual(env_l["OPENAI_API_KEY"], "sk-sess-legacy")
        self.assertEqual(env_l["OPENAI_BASE_URL"], "http://10.0.0.2:8888/v1")
        self.assertEqual(env_l["OPENAI_API_BASE"], "http://10.0.0.2:8888/v1")
        self.assertEqual(kwargs_l["api_base"], "http://10.0.0.2:8888/v1")
        self.assertEqual(kwargs_l["llm_kwargs"]["api_key"], "sk-sess-legacy")
        self.assertTrue(kwargs_l["use_responses_api"])

        # Legacy Anthropic protocol sets ANTHROPIC_BASE_URL + ANTHROPIC_API_KEY
        conn_a, env_a, _ = _build_agent_connection_fields(
            agent_config_cls=LegacyAgentConfig,
            agent_cls=None,
            base_kwargs={},
            base_env={},
            resolved_base_url="http://host.docker.internal:8888",
            api_format="anthropic_messages",
            key_env_name="ANTHROPIC_API_KEY",
            api_key="sk-sess-anth",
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
                session_id="sess-1",
            )
            self.assertEqual(tc_t2.agent.env["OPENAI_API_KEY"], "sk-sess-t2")
            self.assertEqual(tc_t2.agent.extra_allowed_hosts, ["10.0.0.2"])
            self.assertFalse(tc_t2.agent.kwargs["enable_summarize"])
            self.assertAlmostEqual(tc_t2.agent.kwargs["temperature"], 0.8)
            self.assertEqual(tc_t2.agent.kwargs["max_turns"], 15)

            if has_modern_fields:
                self.assertEqual(tc_t2.agent.base_url, "http://10.0.0.2:8888/v1")
                self.assertEqual(tc_t2.agent.model_api_key_name, "OPENAI_API_KEY")
            else:
                self.assertEqual(
                    tc_t2.agent.env["OPENAI_BASE_URL"], "http://10.0.0.2:8888/v1"
                )
                self.assertEqual(
                    tc_t2.agent.kwargs["api_base"], "http://10.0.0.2:8888/v1"
                )
                self.assertEqual(
                    tc_t2.agent.kwargs["llm_kwargs"]["api_key"], "sk-sess-t2"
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
                self.assertEqual(tc_codex.agent.base_url, "http://172.17.0.1:8888/v1")
            else:
                self.assertEqual(
                    tc_codex.agent.env["OPENAI_BASE_URL"], "http://172.17.0.1:8888/v1"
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
                        key = self.config.agent.env["OPENAI_API_KEY"]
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

                score = await wf.run(
                    {"task_id": f"task-{i}", "task_path": str(task_dir)},
                    base_url="http://10.0.0.1:9000",
                    api_key=f"sk-sess-{i}",
                    session_id=f"s-{i}",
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

            async def run_with_exc(exc_type: str):
                class FakeTrial:
                    def __init__(self, config):
                        self.config = config

                    async def run(self):
                        return _make_fake_trial_result(exception_type=exc_type)

                async def fake_create(cfg):
                    return FakeTrial(cfg)

                with patch.object(
                    harbor_trial_mod.Trial,
                    "create",
                    side_effect=fake_create,
                ):
                    await wf.run(
                        {"task_id": "fail-task", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-fail",
                    )

            # Model failure -> HarborModelFailureError -> model_failure_zero (with >0 turns)
            with self.assertRaises(HarborModelFailureError) as ctx:
                await run_with_exc("ContextWindowExceededError")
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

            # AgentTimeoutError respects agent_timeout_as_zero=True
            with self.assertRaises(HarborModelFailureError):
                await run_with_exc("AgentTimeoutError")

            # Infra failure -> HarborSystemError -> system_failure_reject -> reject slot
            with self.assertRaises(HarborSystemError) as sys_ctx:
                await run_with_exc("EnvironmentStartTimeoutError")
            disp = wf.classify_proxy_failure(sys_ctx.exception, interaction_count=2)
            self.assertEqual(disp, "system_failure_reject")
            self.assertTrue(wf.should_reject_failed_sample(sys_ctx.exception, disp))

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
            self.assertAlmostEqual(score, 0.75)
            meta = wf.get_episode_metadata()
            metrics = dict(_EPISODE_METRICS.get() or {})
            self.assertEqual(meta["harbor_exception_type"], "AgentTimeoutError")
            self.assertEqual(meta["harbor_rewards"], {"reward": 0.75})
            self.assertEqual(metrics["harbor/error/AgentTimeoutError"], 1.0)
            self.assertAlmostEqual(metrics["harbor/reward_final"], 0.75)

            # 2. NonZeroAgentExitCodeError with valid verifier rewards preserves reward
            score_nz = await run_case("NonZeroAgentExitCodeError", {"reward": 1.0})
            self.assertAlmostEqual(score_nz, 1.0)
            meta_nz = wf.get_episode_metadata()
            metrics_nz = dict(_EPISODE_METRICS.get() or {})
            self.assertEqual(
                meta_nz["harbor_exception_type"], "NonZeroAgentExitCodeError"
            )
            self.assertEqual(metrics_nz["harbor/error/NonZeroAgentExitCodeError"], 1.0)
            self.assertAlmostEqual(metrics_nz["harbor/reward_final"], 1.0)

            # 3. NonZeroAgentExitCodeError without verifier rewards -> system failure reject
            with self.assertRaises(HarborSystemError) as nz_ctx:
                await run_case("NonZeroAgentExitCodeError", None)
            self.assertEqual(
                nz_ctx.exception.exception_type, "NonZeroAgentExitCodeError"
            )
            disp = wf.classify_proxy_failure(nz_ctx.exception, interaction_count=2)
            self.assertEqual(disp, "system_failure_reject")
            self.assertTrue(wf.should_reject_failed_sample(nz_ctx.exception, disp))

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
                with self.assertRaises(HarborSystemError) as ctx:
                    await wf.run(
                        {"task_id": "timeout-task", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-timeout",
                    )
                self.assertEqual(ctx.exception.exception_type, "TrialWallClockTimeout")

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
                    agent_import_path="harbor.agents.nop:NopAgent",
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
                score = await wf.run(
                    {"task_id": "mr-1", "task_path": str(task_dir)},
                    base_url="http://10.0.0.1:9000",
                    api_key="sk-sess-mr",
                )
            self.assertAlmostEqual(score, 0.7)
            meta = wf.get_episode_metadata()
            self.assertEqual(
                meta["harbor_rewards"], {"correctness": 1.0, "performance": 0.25}
            )
            # keep_trial_artifacts="all" keeps successful trial directories
            self.assertEqual(len(list(trials_base.iterdir())), 1)

            # With agent_timeout_as_zero=False, AgentTimeoutError maps to HarborSystemError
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
                with self.assertRaises(HarborSystemError):
                    await wf.run(
                        {"task_id": "mr-timeout", "task_path": str(task_dir)},
                        base_url="http://10.0.0.1:9000",
                        api_key="sk-sess-to",
                    )

    def test_example_yaml_configs_validate_against_harbor_config(self) -> None:
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed")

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


class TestOnlineDriver(unittest.IsolatedAsyncioTestCase):
    def test_online_driver_parse_args(self) -> None:
        parsed = parse_online_driver_args(
            [
                "--gateway-url",
                "http://10.0.0.9:8090",
                "--admin-key",
                "test-admin",
                "--dataset",
                "terminal-bench@2.0",
                "--agent",
                "terminus-2",
                "--env",
                "daytona",
                "--concurrency",
                "8",
                "--epochs",
                "2",
            ]
        )
        self.assertEqual(parsed.gateway_url, "http://10.0.0.9:8090")
        self.assertEqual(parsed.admin_key, "test-admin")
        self.assertEqual(parsed.concurrency, 8)
        self.assertEqual(parsed.epochs, 2)

    async def test_online_gateway_lifecycle_and_429_retry(self) -> None:
        calls: list[tuple[str, str, dict | None, str]] = []
        start_attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal start_attempts
            auth = request.headers.get("Authorization", "")
            body = json.loads(request.content.decode()) if request.content else None
            calls.append((request.method, request.url.path, body, auth))

            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok", "workers": 1})
            if request.url.path == "/rl/start_session":
                start_attempts += 1
                if start_attempts == 1:
                    return httpx.Response(429, json={"detail": "capacity full"})
                return httpx.Response(
                    200,
                    json={
                        "session_id": f"sess-{start_attempts}",
                        "api_key": f"sk-sess-{start_attempts}",
                    },
                )
            if request.url.path in ("/rl/set_reward", "/rl/end_session"):
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        client = httpx.AsyncClient(transport=transport)

        class StubWorkflow:
            def __init__(self, outcome):
                self.outcome = outcome

            async def run(self, data, **extra_kwargs):
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                return self.outcome

        record = {"task_id": "demo-task", "task_path": "/tmp/demo-task"}

        async with AReaLOnlineGatewayClient(
            "http://gateway.local:8090",
            "secret-admin",
            http_client=client,
        ) as gw:
            with patch(
                "examples.harbor.online_driver.asyncio.sleep", return_value=None
            ):
                health = await gw.health_check()
                self.assertEqual(health["workers"], 1)

                # 1. Success path (hits 429 on first start_session then retries)
                _, reward, err = await run_online_episode(
                    gw, StubWorkflow(0.75), record
                )  # type: ignore[arg-type]
                self.assertAlmostEqual(reward, 0.75)
                self.assertIsNone(err)

                # 2. Model failure -> sets reward 0.0 and ends session
                _, reward_m, err_m = await run_online_episode(
                    gw,
                    StubWorkflow(
                        HarborModelFailureError(
                            "overflow", exception_type="ContextWindowExceededError"
                        )
                    ),  # type: ignore[arg-type]
                    record,
                )
                self.assertAlmostEqual(reward_m, 0.0)
                self.assertIn("model_failure", err_m or "")

                # 3. System failure -> does NOT set reward, still ends session
                _, reward_s, err_s = await run_online_episode(
                    gw,
                    StubWorkflow(
                        HarborSystemError(
                            "docker down", exception_type="EnvironmentStartTimeoutError"
                        )
                    ),  # type: ignore[arg-type]
                    record,
                )
                self.assertIsNone(reward_s)
                self.assertIn("system_failure", err_s or "")

        await client.aclose()

        set_reward_calls = [c for c in calls if c[1] == "/rl/set_reward"]
        end_session_calls = [c for c in calls if c[1] == "/rl/end_session"]
        self.assertEqual(len(set_reward_calls), 2)
        self.assertAlmostEqual(set_reward_calls[0][2]["reward"], 0.75)
        self.assertAlmostEqual(set_reward_calls[1][2]["reward"], 0.0)
        self.assertEqual(len(end_session_calls), 3)

    async def test_online_driver_handles_start_session_and_set_reward_errors(
        self,
    ) -> None:
        from examples.harbor.online_driver import run_online_loop

        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if request.url.path == "/rl/start_session":
                return httpx.Response(500, text="gateway down")
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            async with AReaLOnlineGatewayClient(
                "http://gateway.local:8090", "secret", http_client=client
            ) as gw:
                _, rew, err = await run_online_episode(
                    gw,
                    SimpleNamespace(run=AsyncMock(return_value=1.0)),  # type: ignore[arg-type]
                    {"task_id": "t1", "task_path": "/tmp/t1"},
                )
        self.assertIsNone(rew)
        self.assertIn("unexpected:", err or "")
        self.assertNotIn("/rl/end_session", calls)

        calls2: list[str] = []

        def handler_reward_fail(request: httpx.Request) -> httpx.Response:
            calls2.append(request.url.path)
            if request.url.path == "/rl/start_session":
                return httpx.Response(
                    200, json={"session_id": "s1", "api_key": "sk-s1"}
                )
            if request.url.path == "/rl/set_reward":
                return httpx.Response(503, text="unavailable")
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler_reward_fail)
        ) as client:
            async with AReaLOnlineGatewayClient(
                "http://gateway.local:8090", "secret", http_client=client
            ) as gw:
                _, rew2, err2 = await run_online_episode(
                    gw,
                    SimpleNamespace(run=AsyncMock(return_value=0.8)),  # type: ignore[arg-type]
                    {"task_id": "t2", "task_path": "/tmp/t2"},
                )
        self.assertIsNone(rew2)
        self.assertIn("set_reward_failed:", err2 or "")
        self.assertIn("/rl/end_session", calls2)

        with patch(
            "examples.harbor.online_driver.load_harbor_task_records"
        ) as mock_load:
            args = parse_online_driver_args(
                [
                    "--gateway-url",
                    "http://gateway.local:8090",
                    "--admin-key",
                    "",
                    "--dataset",
                    "/nonexistent/should-not-be-loaded",
                ]
            )
            with self.assertRaises(ValueError):
                await run_online_loop(args)
            mock_load.assert_not_called()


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

        # 2. CTRF JSON precedence + encourage_completion_reward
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
            self.assertAlmostEqual(res["reward"], 0.75)
            self.assertAlmostEqual(res["pass_ratio"], 0.75)
            self.assertAlmostEqual(res["all_passed"], 0.0)

            res_full = compute_pass_ratio_rewards(
                test_output="=== 5 passed in 0.10s ===",
                base_binary_reward=1.0,
                encourage_completion_reward=True,
            )
            self.assertAlmostEqual(res_full["reward"], 2.0)
            self.assertAlmostEqual(res_full["pass_ratio"], 1.0)
            self.assertAlmostEqual(res_full["all_passed"], 1.0)

            # 3. TB1PassRatioVerifier.verify() writes reward.json
            verifier_dir = root / "verifier"
            verifier_dir.mkdir()
            stdout_path = verifier_dir / "test-stdout.txt"
            stdout_path.write_text("==== 2 passed, 2 failed in 0.20s ====\n")
            reward_json_path = verifier_dir / "reward.json"

            fake_trial_paths = SimpleNamespace(
                verifier_dir=verifier_dir,
                test_stdout_path=stdout_path,
                reward_json_path=reward_json_path,
            )

            verifier = TB1PassRatioVerifier(
                task=SimpleNamespace(),  # type: ignore[arg-type]
                trial_paths=fake_trial_paths,  # type: ignore[arg-type]
                environment=SimpleNamespace(),  # type: ignore[arg-type]
                parser_name="pytest",
            )

            async def fake_super_verify(self_arg):
                return VerifierResult(rewards={"reward": 0.0})

            with patch.object(Verifier, "verify", fake_super_verify):
                v_result = await verifier.verify()

            self.assertAlmostEqual(v_result.rewards["reward"], 0.5)
            self.assertAlmostEqual(v_result.rewards["pass_ratio"], 0.5)
            self.assertAlmostEqual(v_result.rewards["all_passed"], 0.0)
            self.assertTrue(reward_json_path.is_file())

            # 3b. Missing/empty reward.txt still computes pass_ratio from test stdout
            from harbor.verifier.verifier import (
                RewardFileEmptyError,
                RewardFileNotFoundError,
            )

            for err_cls in (RewardFileNotFoundError, RewardFileEmptyError):

                async def fake_super_missing(self_arg, _err_cls=err_cls):
                    raise _err_cls("no reward.txt written")

                with patch.object(Verifier, "verify", fake_super_missing):
                    fallback_res = await verifier.verify()
                self.assertAlmostEqual(fallback_res.rewards["reward"], 0.5)
                self.assertAlmostEqual(fallback_res.rewards["pass_ratio"], 0.5)
                self.assertAlmostEqual(fallback_res.rewards["binary_reward"], 0.0)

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
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed")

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
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed")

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
                session_id="shared-prefix-1234567890-a",
            )
            tc2 = wf.build_trial_config(
                task_path=task_dir,
                task_id="dup-session-task",
                trials_dir=root / "t2",
                base_url="http://10.0.0.5:9001",
                api_key="sk-2",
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
                parser_name="pytest",
            )
            self.assertEqual(getattr(tc_default.verifier, "kwargs", {}), {})

    @unittest.skipUnless(HAS_AREAL_CLI, "areal/omegaconf not installed")
    def test_example_yaml_configs_load_with_harbor_ppo_config(self) -> None:
        from examples.harbor.train import HarborPPOConfig

        from areal.api.cli_args import load_expr_config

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

        try:
            import yaml
        except ImportError:
            return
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
                    for s in scores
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


if __name__ == "__main__":
    unittest.main()
