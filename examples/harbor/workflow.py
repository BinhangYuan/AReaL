# SPDX-License-Identifier: Apache-2.0
"""Harbor agent workflow for AReaL's OpenAI/Anthropic proxy rollout stack.

Runs standard Harbor ``Trial`` instances inside AReaL's ``OpenAIProxyWorkflow``
so that the exact Harbor agent harness, sandbox environment, skills, MCP
servers, and verifier used during evaluation are preserved 1:1 during RL
post-training.

Per-rollout ``base_url`` and session-scoped ``api_key`` are injected solely via
Harbor's ``AgentConfig`` (never by mutating process-wide ``os.environ``), so
high-concurrency inline rollouts stay strictly isolated across proxy sessions.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import logging as stdlib_logging
import math
import os
import re
import shutil
import socket
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NoReturn
from urllib.parse import urlparse, urlunparse

from examples.harbor.config import HarborConfig

try:
    from areal.utils import logging as areal_logging

    logger = areal_logging.getLogger("HarborWorkflow")
except Exception:
    logger = stdlib_logging.getLogger("HarborWorkflow")

AgentFailureDisposition = Literal[
    "model_failure_zero",
    "system_failure_reject",
    "unknown_failure_reject",
]

# Harbor environments that run containers on the local rollout host and can
# therefore reach the colocated AReaL ProxyRolloutServer over the host network.
LOCAL_CONTAINER_ENVIRONMENTS: frozenset[str] = frozenset(
    {"docker", "podman", "apple-container"}
)

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})

# Harbor exception type names classified as trainable model failures (reward 0.0)
# rather than infrastructure/harness faults.
MODEL_FAILURE_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "ContextWindowExceededError",
        "ContextLengthExceededError",
        "OutputTokenExceededError",
        "OutputLengthExceededError",
        "AgentSafetyRefusalError",
    }
)

# Harbor exception type names for which a valid verifier grade (reward_valid=True
# with non-empty verifier_result.rewards) may be preserved. Every other exception
# (including unknown/transport exceptions that Harbor 0.27's default error policy
# may still grade) is treated as an infrastructure/system failure.
GRADABLE_AGENT_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "AgentTimeoutError",
        "NonZeroAgentExitCodeError",
    }
)

# API-key environment variable names disallowed in explicit host-side agent_env
# (Harbor 0.27 gives explicit agent_env precedence over native llm_kwargs and
# passes AgentConfig.env into container scoped_exec_env).
CREDENTIAL_ENV_NAMES: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    }
)

# Harbor exception type names classified as infrastructure/system failures that
# should be rejected (returning None to GroupedRolloutWorkflow) rather than
# polluting policy-gradient advantages with reward 0.0.
SYSTEM_FAILURE_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "EnvironmentStartTimeoutError",
        "SandboxBuildFailedError",
        "AgentSetupTimeoutError",
        "VerifierTimeoutError",
        "RewardFileNotFoundError",
        "RewardFileEmptyError",
        "VerifierOutputParseError",
        "AddTestsDirError",
        "DownloadVerifierDirError",
        "NetworkConnectionError",
        "ApiInternalServerError",
        "ApiOverloadedError",
        "ApiConnectionClosedError",
        "ApiResponseStalledError",
        "ApiRateLimitError",
        "ApiUsageLimitError",
        "AgentAuthenticationError",
        "ModelNotFoundError",
        "HealthcheckError",
        "HarborSandboxTransportError",
        "InvalidVerifierReward",
        "MissingVerifierReward",
        "OSError",
        "ConnectionError",
        "BrokenPipeError",
        "EOFError",
        "RuntimeError",
        "TimeoutError",
        # Fallback when verifier rewards are missing: Harbor runs the verifier
        # after NonZeroAgentExitCodeError and run() preserves those rewards
        # whenever present; without verifier rewards a non-zero agent CLI exit
        # is treated as a harness/system failure rather than reward 0.0.
        "NonZeroAgentExitCodeError",
    }
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_EPISODE_METADATA: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("harbor_episode_metadata", default=None)
)
_EPISODE_METRICS: contextvars.ContextVar[dict[str, float] | None] = (
    contextvars.ContextVar("harbor_episode_metrics", default=None)
)


class HarborModelFailureError(RuntimeError):
    """Trainable model failure detected during a Harbor trial (maps to reward 0.0)."""

    def __init__(self, message: str, *, exception_type: str = "") -> None:
        super().__init__(message)
        self.exception_type = exception_type


class HarborSystemError(RuntimeError):
    """Infrastructure/harness failure during a Harbor trial (reject rollout)."""

    def __init__(self, message: str, *, exception_type: str = "") -> None:
        super().__init__(message)
        self.exception_type = exception_type


def _sanitize_name(value: str, max_len: int = 48) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", value).strip("-.")
    return (cleaned or "task")[:max_len]


@functools.lru_cache(maxsize=1)
def _resolve_host_ip_for_container() -> str:
    """Resolve a non-loopback host IP reachable from local Docker/Podman containers."""
    try:
        from areal.utils.network import gethostip

        ip = gethostip()
        if ip and ip not in LOOPBACK_HOSTS:
            return ip
    except Exception:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and ip not in LOOPBACK_HOSTS:
                return ip
    except OSError:
        pass

    return "host.docker.internal"


def resolve_api_format(
    agent_name: str | None,
    configured_format: str = "auto",
) -> str:
    """Return the Harbor ``ModelApiFormat`` string value for an agent."""
    if configured_format and configured_format != "auto":
        return configured_format

    normalized = (agent_name or "").strip().lower()
    if normalized == "claude-code":
        return "anthropic_messages"
    if normalized == "codex":
        return "openai_responses"
    return "openai_chat_completions"


def resolve_model_name(configured_model: str, api_format: str) -> str:
    """Resolve the default model slug for Harbor when no explicit model is set."""
    if configured_model:
        return configured_model
    if api_format == "anthropic_messages":
        return "anthropic/default"
    return "openai/default"


def resolve_api_key_env_name(api_format: str) -> str:
    """Return the environment variable name carrying the session proxy key."""
    if api_format == "anthropic_messages":
        return "ANTHROPIC_API_KEY"
    return "OPENAI_API_KEY"


def _normalize_url_path_for_protocol(url: str, api_format: str) -> str:
    """Align ``/v1`` suffix between AReaL's ProxyRolloutServer and client SDKs.

    - OpenAI Chat Completions & Responses clients expect ``.../v1`` and append
      ``/chat/completions`` or ``/responses``.
    - Anthropic Messages clients (e.g. Claude Code / Anthropic SDK) append
      ``/v1/messages`` themselves, so a trailing ``/v1`` must be stripped.
    """
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")

    if api_format == "anthropic_messages":
        if path.endswith("/v1"):
            path = path[:-3]
    else:
        if not path.endswith("/v1"):
            path = f"{path}/v1"

    return urlunparse(parsed._replace(path=path))


def resolve_proxy_endpoint(
    *,
    base_url: str,
    api_format: str,
    environment_type: str,
    installed_agent: bool,
    agent_name: str = "",
    proxy_public_base_url: str = "",
    container_proxy_host: str = "",
) -> tuple[str, str]:
    """Resolve the proxy ``base_url`` and allowlist host for a Harbor trial.

    Returns
    -------
    tuple[str, str]
        ``(resolved_base_url, allowlist_host)`` ready for ``AgentConfig``.
    """
    if not base_url:
        raise ValueError("base_url must not be empty.")

    target_url = base_url
    env_type = environment_type.strip().lower()

    if installed_agent:
        if proxy_public_base_url:
            target_url = proxy_public_base_url
        elif env_type not in LOCAL_CONTAINER_ENVIRONMENTS:
            raise HarborSystemError(
                f"Container-installed Harbor agent {agent_name!r} runs inside "
                f"remote environment {environment_type!r} and cannot directly "
                f"reach worker-local proxy {base_url!r}. Either use a host-side "
                "BaseAgent (e.g. 'terminus-2') or set "
                "harbor.proxy_public_base_url to an externally reachable proxy.",
                exception_type="UnsupportedInstalledAgentNetworking",
            )
        else:
            parsed = urlparse(target_url)
            host = (parsed.hostname or "").lower()
            if host in LOOPBACK_HOSTS:
                replacement_host = (
                    container_proxy_host or _resolve_host_ip_for_container()
                )
                netloc = (
                    f"{replacement_host}:{parsed.port}"
                    if parsed.port is not None
                    else replacement_host
                )
                target_url = urlunparse(parsed._replace(netloc=netloc))

    normalized_url = _normalize_url_path_for_protocol(target_url, api_format)
    allowlist_host = urlparse(normalized_url).hostname or ""
    return normalized_url, allowlist_host


def extract_reward(
    rewards: Mapping[str, float | int] | None,
    *,
    reward_key: str = "reward",
    reward_weights: Mapping[str, float] | None = None,
) -> float:
    """Extract a finite scalar reward from Harbor's ``VerifierResult.rewards``."""
    if not rewards:
        raise HarborSystemError(
            "Harbor verifier produced no rewards.",
            exception_type="EmptyVerifierRewards",
        )

    if reward_weights:
        score = 0.0
        for key, weight in reward_weights.items():
            if key not in rewards:
                raise HarborSystemError(
                    f"Configured reward weight key {key!r} missing from verifier "
                    f"rewards {sorted(rewards)}.",
                    exception_type="MissingRewardKey",
                )
            score += float(weight) * float(rewards[key])
    elif reward_key in rewards:
        score = float(rewards[reward_key])
    elif len(rewards) == 1:
        score = float(next(iter(rewards.values())))
    else:
        raise HarborSystemError(
            f"Reward key {reward_key!r} not found in multi-key verifier rewards "
            f"{sorted(rewards)}. Set harbor.reward_key or harbor.reward_weights.",
            exception_type="MissingRewardKey",
        )

    if not math.isfinite(score):
        raise HarborSystemError(
            f"Harbor verifier produced non-finite reward: {score!r}.",
            exception_type="NonFiniteReward",
        )
    return score


def is_installed_agent_class(
    agent_name: str | None,
    agent_import_path: str | None = None,
) -> tuple[bool, type[Any] | None]:
    """Return ``(is_installed, agent_cls)`` for a Harbor agent specification."""
    from harbor.agents.factory import AgentFactory
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.models.trial.config import AgentConfig

    cfg = AgentConfig(
        name=None if agent_import_path else agent_name,
        import_path=agent_import_path,
    )
    agent_cls = AgentFactory.get_agent_class_from_config(cfg)
    return issubclass(agent_cls, BaseInstalledAgent), agent_cls


def validate_harbor_runtime_config(
    harbor_cfg: HarborConfig,
    *,
    sampling_temperature: float | None = None,
) -> None:
    """Validate Harbor environment, agent, and Tier 2 proxy networking up front.

    Running this once before ``PPOTrainer`` startup prevents invalid configs
    (unknown ``environment_type``, unknown ``agent_name``, or Tier 2 installed
    agents on remote sandboxes without ``proxy_public_base_url``) from turning
    into silent per-trial ``system_failure_reject`` stalls.
    """
    from harbor.models.environment_type import EnvironmentType

    try:
        EnvironmentType(harbor_cfg.environment_type)
    except ValueError as exc:
        valid = [e.value for e in EnvironmentType]
        raise ValueError(
            f"Unsupported harbor.environment_type {harbor_cfg.environment_type!r}. "
            f"Expected one of {valid}."
        ) from exc

    installed_agent, agent_cls = is_installed_agent_class(
        harbor_cfg.agent_name,
        harbor_cfg.agent_import_path,
    )
    if not installed_agent:
        api_format = resolve_api_format(
            harbor_cfg.agent_name,
            harbor_cfg.model_api_format,
        )
        key_env_name = resolve_api_key_env_name(api_format)
        conflicting = sorted(
            k
            for k in harbor_cfg.agent_env
            if k == key_env_name or k in CREDENTIAL_ENV_NAMES
        )
        if conflicting:
            raise ValueError(
                "Host-side Harbor agents must not set credential env vars in "
                f"harbor.agent_env ({conflicting}); per-session proxy credentials "
                "are injected automatically without exposing keys to container shells."
            )
    env_norm = harbor_cfg.environment_type.strip().lower()
    if (
        installed_agent
        and env_norm not in LOCAL_CONTAINER_ENVIRONMENTS
        and not harbor_cfg.proxy_public_base_url
    ):
        agent_label = harbor_cfg.agent_import_path or harbor_cfg.agent_name
        raise ValueError(
            f"Harbor agent {agent_label!r} runs inside the remote "
            f"{harbor_cfg.environment_type!r} sandbox (Tier 2b) and cannot reach "
            "a private/loopback AReaL ProxyRolloutServer. Set "
            "harbor.proxy_public_base_url to an externally reachable proxy URL, "
            "or switch to a host-side agent such as 'terminus-2'."
        )

    options_model = getattr(agent_cls, "options_model", None)
    options_fields = (
        set(options_model.model_fields.keys())
        if options_model is not None and hasattr(options_model, "model_fields")
        else set()
    )
    if "temperature" not in options_fields:
        agent_label = harbor_cfg.agent_import_path or harbor_cfg.agent_name
        temp_hint = (
            f" (configured actor.temperature={sampling_temperature})"
            if sampling_temperature is not None
            else ""
        )
        logger.warning(
            "Harbor agent %r options_model does not declare a 'temperature' field; "
            "AReaL cannot forward sampling temperature automatically%s, so rollout "
            "sampling temperature may differ from actor.temperature.",
            agent_label,
            temp_hint,
        )


def _load_model_api_format_enum() -> type[Any] | None:
    """Import ``harbor.models.model_api_format.ModelApiFormat`` when available.

    Harbor 0.24.x predates the unified ``ModelApiFormat`` enum and
    ``AgentConfig.{base_url, model_api_key_name, model_api_format}`` fields.
    """
    try:
        from harbor.models.model_api_format import ModelApiFormat

        return ModelApiFormat
    except ImportError:
        return None


def _build_agent_connection_fields(
    *,
    agent_config_cls: type[Any],
    agent_cls: type[Any] | None,
    base_kwargs: Mapping[str, Any],
    base_env: Mapping[str, str],
    resolved_base_url: str,
    api_format: str,
    key_env_name: str,
    api_key: str,
    skip_model_parsing: bool,
    installed_agent: bool = False,
    credential_ref: str | None = None,
    model_api_format_cls: type[Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Build Harbor version-aware connection fields for ``AgentConfig``.

    Credential isolation policy (Findings 8 / C3):
    - Host-side agents declaring ``credential_ref`` (``CamelHarborAgent``):
      resolve per-session keys strictly through the in-process ephemeral registry;
      never inject ``api_key`` into ``AgentConfig.env``, ``model_api_key_name``,
      or ``llm_kwargs`` (zero container leakage and zero disk persistence).
    - Host-side agents supporting ``llm_kwargs`` (e.g. ``Terminus2``): omit
      ``model_api_key_name`` and ``AgentConfig.env[key_env_name]`` so keys never
      enter container ``docker exec``/``tmux`` shells or resolve ambient host env;
      supply ``llm_kwargs["api_key"]`` and scrub trial artifacts on exit.
    - Tier 2 container-installed agents (``installed_agent=True``): inject
      ``AgentConfig.env[key_env_name]`` (and ``model_api_key_name`` on 0.25+/0.27)
      so the in-container CLI authenticates to AReaL's proxy.
    """
    agent_config_fields = set(getattr(agent_config_cls, "model_fields", {}).keys())
    options_model = getattr(agent_cls, "options_model", None)
    options_fields = (
        set(options_model.model_fields.keys())
        if options_model is not None and hasattr(options_model, "model_fields")
        else set()
    )

    if not installed_agent:
        conflicting = sorted(
            k for k in base_env if k == key_env_name or k in CREDENTIAL_ENV_NAMES
        )
        if conflicting:
            raise ValueError(
                "Host-side Harbor agents must not set credential env vars in "
                f"agent_env ({conflicting}); per-session proxy credentials take "
                "precedence and must not enter container exec environments."
            )

    use_credential_ref = (
        not installed_agent
        and "credential_ref" in options_fields
        and credential_ref is not None
    )
    use_host_llm_kwargs = (
        not installed_agent
        and not use_credential_ref
        and "llm_kwargs" in options_fields
    )
    inject_env_key = installed_agent or (
        not use_credential_ref and not use_host_llm_kwargs
    )

    extra_config_fields: dict[str, Any] = {}
    agent_env = dict(base_env)
    if inject_env_key:
        agent_env[key_env_name] = api_key
    agent_kwargs = dict(base_kwargs)

    if use_credential_ref:
        agent_kwargs["credential_ref"] = credential_ref
        if isinstance(agent_kwargs.get("llm_kwargs"), Mapping):
            cleaned_llm_kwargs = {
                k: v for k, v in agent_kwargs["llm_kwargs"].items() if k != "api_key"
            }
            if cleaned_llm_kwargs:
                agent_kwargs["llm_kwargs"] = cleaned_llm_kwargs
            else:
                agent_kwargs.pop("llm_kwargs", None)
    elif use_host_llm_kwargs:
        existing_llm_kwargs = dict(agent_kwargs.get("llm_kwargs") or {})
        existing_llm_kwargs["api_key"] = api_key
        agent_kwargs["llm_kwargs"] = existing_llm_kwargs

    if "base_url" in agent_config_fields:
        extra_config_fields["base_url"] = resolved_base_url
        if inject_env_key and "model_api_key_name" in agent_config_fields:
            extra_config_fields["model_api_key_name"] = key_env_name
        if "model_api_format" in agent_config_fields:
            extra_config_fields["model_api_format"] = (
                model_api_format_cls(api_format)
                if model_api_format_cls is not None
                else api_format
            )
        if "skip_model_parsing" in agent_config_fields:
            extra_config_fields["skip_model_parsing"] = skip_model_parsing
    else:
        # Harbor 0.24.x compatibility path: deliver endpoint via explicit agent
        # options (or scoped env when required by the agent).
        if api_format == "anthropic_messages":
            agent_env["ANTHROPIC_BASE_URL"] = resolved_base_url
        elif "api_base" not in options_fields or installed_agent:
            agent_env["OPENAI_BASE_URL"] = resolved_base_url
            agent_env["OPENAI_API_BASE"] = resolved_base_url

        if "api_base" in options_fields and "api_base" not in agent_kwargs:
            agent_kwargs["api_base"] = resolved_base_url
        if (
            api_format == "openai_responses"
            and "use_responses_api" in options_fields
            and "use_responses_api" not in agent_kwargs
        ):
            agent_kwargs["use_responses_api"] = True

    return extra_config_fields, agent_env, agent_kwargs


def _filter_agent_kwargs(
    agent_cls: type[Any] | None,
    base_kwargs: dict[str, Any],
    *,
    gen_args: Mapping[str, Any],
    agent_name: str,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Merge safe defaults (e.g. temperature, linear history, task_name) without unknown kwargs."""
    merged = dict(base_kwargs)
    options_model = getattr(agent_cls, "options_model", None)
    model_fields: set[str] = set()
    if options_model is not None and hasattr(options_model, "model_fields"):
        model_fields = set(options_model.model_fields.keys())

    # Disable context summarization by default for Terminus2 so multi-turn
    # prompt prefixes remain strictly monotonic for AReaL's concat export.
    if (
        agent_name.strip().lower() == "terminus-2"
        and "enable_summarize" not in merged
        and (not model_fields or "enable_summarize" in model_fields)
    ):
        merged["enable_summarize"] = False

    # Forward sampling temperature only if the Harbor agent's options schema accepts it.
    if (
        "temperature" in gen_args
        and gen_args["temperature"] is not None
        and "temperature" not in merged
        and "temperature" in model_fields
    ):
        merged["temperature"] = float(gen_args["temperature"])

    # Forward nucleus sampling top_p only if the Harbor agent's options schema accepts it.
    if (
        "top_p" in gen_args
        and gen_args["top_p"] is not None
        and "top_p" not in merged
        and "top_p" in model_fields
    ):
        merged["top_p"] = float(gen_args["top_p"])

    # Forward per-turn max_completion_tokens for agents that do not expose
    # max_tokens_per_turn (e.g. Terminus2 via llm_kwargs["max_tokens"], or
    # MiniSweAgent via options.max_tokens).
    if (
        "max_completion_tokens" in gen_args
        and gen_args["max_completion_tokens"] is not None
        and "max_tokens_per_turn" not in model_fields
    ):
        max_comp = int(gen_args["max_completion_tokens"])
        if "max_tokens" in model_fields and "max_tokens" not in merged:
            merged["max_tokens"] = max_comp
        elif "llm_kwargs" in model_fields:
            existing_llm_kwargs = dict(merged.get("llm_kwargs") or {})
            if (
                "max_tokens" not in existing_llm_kwargs
                and "max_completion_tokens" not in existing_llm_kwargs
            ):
                existing_llm_kwargs["max_tokens"] = max_comp
                merged["llm_kwargs"] = existing_llm_kwargs

    # Forward exact task_id to agents (e.g. CamelHarborAgent) whose options schema
    # declares task_name, avoiding >36-char trial_name truncation in prompts.
    if task_id and "task_name" not in merged and "task_name" in model_fields:
        merged["task_name"] = str(task_id)

    return merged


def _classify_harbor_exception_type(
    exception_type: str,
    *,
    agent_timeout_as_zero: bool,
) -> Literal["model_failure", "system_failure"]:
    if exception_type in MODEL_FAILURE_EXCEPTION_TYPES:
        return "model_failure"
    if exception_type == "AgentTimeoutError":
        return "model_failure" if agent_timeout_as_zero else "system_failure"
    if exception_type in SYSTEM_FAILURE_EXCEPTION_TYPES:
        return "system_failure"
    return "system_failure"


def _coerce_harbor_config(
    harbor_config: HarborConfig | Mapping[str, Any] | None,
) -> HarborConfig:
    if harbor_config is None:
        return HarborConfig()
    if isinstance(harbor_config, HarborConfig):
        return harbor_config
    valid_fields = {f.name for f in dataclasses.fields(HarborConfig)}
    filtered = {k: v for k, v in harbor_config.items() if k in valid_fields}
    return HarborConfig(**filtered)


def _record_stats_safe(metrics: Mapping[str, float]) -> None:
    """Record scalar metrics to AReaL's ``stats_tracker`` when running inside a worker."""
    if not metrics:
        return
    try:
        from areal.infra import workflow_context
        from areal.utils import stats_tracker

        scope = workflow_context.stat_scope()
        stats_tracker.get(scope).scalar(**dict(metrics))
    except Exception:
        # Safe no-op when invoked outside a full AReaL rollout worker (e.g. unit tests).
        return


def _raise_workflow_contract_error(message: str) -> NoReturn:
    """Raise AReaL's ``WorkflowContractError`` (or ``RuntimeError`` outside AReaL)."""
    try:
        from areal.infra.workflow_executor import WorkflowContractError
    except ImportError as exc:
        raise RuntimeError(message) from exc
    raise WorkflowContractError(message)


def _make_ok_outcome(score: float) -> Any:
    """Wrap a verified scalar reward in AReaL's typed ``EpisodeOutcome`` when available.

    Returning ``EpisodeOutcome(status="ok", reward=score)`` ensures
    ``OpenAIProxyWorkflow`` rejects the slot if ``proxy_client.system_error``
    becomes ``True`` at session close, while preserving clean measured zeros.
    """
    try:
        from areal.api.env_api import EpisodeOutcome

        return EpisodeOutcome(status="ok", reward=float(score))
    except ImportError:
        return float(score)


def _collect_trial_error_signals(
    result: Any,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Collect all trial/step exceptions and agent infrastructure error codes.

    Returns
    -------
    tuple[list[tuple[str, str, str]], list[str]]
        ``(exceptions, infra_error_codes)`` where each exception entry is
        ``(source, exception_type, exception_message)``.
    """
    exceptions: list[tuple[str, str, str]] = []
    infra_codes: list[str] = []

    def _add_exc(source: str, exc_info: Any) -> None:
        if exc_info is None:
            return
        exc_type = str(getattr(exc_info, "exception_type", "UnknownError"))
        exc_msg = str(getattr(exc_info, "exception_message", ""))
        exceptions.append((source, exc_type, exc_msg))

    def _add_agent_meta(agent_result: Any) -> None:
        if agent_result is None:
            return
        meta = getattr(agent_result, "metadata", None)
        if not isinstance(meta, Mapping):
            return
        code = meta.get("harbor_infra_error_code")
        if code:
            infra_codes.append(str(code))

    _add_exc("trial", getattr(result, "exception_info", None))
    _add_agent_meta(getattr(result, "agent_result", None))

    step_results = getattr(result, "step_results", None) or []
    for idx, step in enumerate(step_results):
        step_name = getattr(step, "step_name", None) or str(idx)
        _add_exc(f"step:{step_name}", getattr(step, "exception_info", None))
        _add_agent_meta(getattr(step, "agent_result", None))

    return exceptions, infra_codes


def _scrub_trial_artifacts(
    trial_dir: Path,
    secrets: set[str],
) -> list[str]:
    """Redact exact secret strings from retained trial files without following symlinks.

    Returns a list of file paths where redaction failed (and logs an error for
    each) so callers and tests can observe incomplete cleanup explicitly.
    """
    secret_bytes = [
        s.encode("utf-8") for s in sorted(secrets, key=len, reverse=True) if s
    ]
    if not secret_bytes or not trial_dir.exists() or trial_dir.is_symlink():
        return []

    failed_paths: list[str] = []
    root_resolved = trial_dir.resolve()

    for dirpath, dirnames, filenames in os.walk(trial_dir, followlinks=False):
        current_dir = Path(dirpath)
        # Never descend into symlinked directories.
        dirnames[:] = [d for d in dirnames if not (current_dir / d).is_symlink()]
        for filename in filenames:
            file_path = current_dir / filename
            if file_path.is_symlink():
                continue
            try:
                resolved = file_path.resolve()
                resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                continue
            try:
                raw = file_path.read_bytes()
                updated = raw
                for token in secret_bytes:
                    if token in updated:
                        updated = updated.replace(token, b"[REDACTED]")
                if updated != raw:
                    file_path.write_bytes(updated)
            except OSError as exc:
                failed_paths.append(str(file_path))
                logger.error(
                    "Failed to scrub session secret from trial artifact %s: %s",
                    file_path,
                    exc,
                )

    return failed_paths


_FILTER_STATE_LOCK = threading.Lock()
_MIXED_FILTER_STATES: dict[tuple[str, int], dict[str, Any]] = {}


def reset_mixed_reward_filter_state(run_key: str | None = None) -> None:
    """Reset per-(run_key, pid) dynamic filter counters (primarily for tests)."""
    pid = os.getpid()
    with _FILTER_STATE_LOCK:
        if run_key is None:
            for key in [k for k in _MIXED_FILTER_STATES if k[1] == pid]:
                _MIXED_FILTER_STATES.pop(key, None)
        else:
            _MIXED_FILTER_STATES.pop((str(run_key), pid), None)


def filter_mixed_reward_group(
    sample: Mapping[str, Any],
    *,
    min_reward_spread: float = 1e-6,
    max_consecutive_rejections: int = 64,
    max_stall_seconds: float | None = None,
    run_key: str = "default",
) -> bool:
    """Dynamic rollout filter keeping only groups with mixed reward outcomes.

    Mirrors DAPO / TMin dynamic sampling: skips groups where every rollout in the
    group achieved the same reward (all-fail, all-pass, or constant partial score),
    which would otherwise yield exact zero advantage under Dr. GRPO group
    mean-centering. Compatible with AReaL's ``should_accept_fn`` hook.

    Maintains per-``(run_key, pid)`` consecutive rejection counts and raises
    ``WorkflowContractError`` (halting ``BatchTaskDispatcher`` cleanly even under
    ``dynamic_bs: false``) if ``max_consecutive_rejections`` or
    ``max_stall_seconds`` is exceeded without an accepted mixed group.
    """
    raw_rewards = sample.get("original_rewards")
    if raw_rewards is None:
        raw_rewards = sample.get("rewards")
    if raw_rewards is None:
        raise ValueError(
            "Dynamic group filter requires 'rewards' or 'original_rewards'."
        )

    if hasattr(raw_rewards, "detach"):
        values = [float(v) for v in raw_rewards.detach().reshape(-1).tolist()]
    elif isinstance(raw_rewards, (list, tuple)):
        values = [float(v) for v in raw_rewards]
    else:
        values = [float(raw_rewards)]

    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError(
            f"Dynamic group filter requires non-empty finite rewards, got {values!r}."
        )

    spread = max(values) - min(values)
    accept = spread > float(min_reward_spread)
    all_pass = all(v >= 1.0 - 1e-3 for v in values)
    all_fail = all(v <= 1e-6 for v in values)

    try:
        from areal.utils import stats_tracker

        tracker = stats_tracker.get("rollout")
        tracker.scalar(
            harbor_filter_rejected_zero_var=int(not accept),
            harbor_filter_rejected_all_pass=int(not accept and all_pass),
            harbor_filter_rejected_all_fail=int(not accept and all_fail),
        )
    except Exception:
        pass

    state_key = (str(run_key), os.getpid())
    now = time.monotonic()
    abort_msg: str | None = None
    warn_msg: str | None = None
    with _FILTER_STATE_LOCK:
        state = _MIXED_FILTER_STATES.setdefault(
            state_key,
            {
                "attempted": 0,
                "accepted": 0,
                "consecutive_rejections": 0,
                "all_fail_rejections": 0,
                "all_pass_rejections": 0,
                "other_constant_rejections": 0,
                "stall_started_at": None,
            },
        )
        state["attempted"] += 1
        if accept:
            state["accepted"] += 1
            state["consecutive_rejections"] = 0
            state["stall_started_at"] = None
        else:
            state["consecutive_rejections"] += 1
            if all_fail:
                state["all_fail_rejections"] += 1
            elif all_pass:
                state["all_pass_rejections"] += 1
            else:
                state["other_constant_rejections"] += 1
            if state["stall_started_at"] is None:
                state["stall_started_at"] = now
            elapsed = now - float(state["stall_started_at"])
            streak = int(state["consecutive_rejections"])
            summary = (
                f"run_key={run_key!r} pid={state_key[1]} "
                f"streak={streak} attempted={state['attempted']} "
                f"accepted={state['accepted']} "
                f"all_fail={state['all_fail_rejections']} "
                f"all_pass={state['all_pass_rejections']} "
                f"other_constant={state['other_constant_rejections']} "
                f"elapsed={elapsed:.1f}s"
            )
            if max_consecutive_rejections > 0 and streak >= int(
                max_consecutive_rejections
            ):
                abort_msg = (
                    "filter_mixed_reward_group aborted after reaching "
                    f"max_consecutive_rejections={max_consecutive_rejections} "
                    f"({summary})."
                )
            elif (
                max_stall_seconds is not None
                and float(max_stall_seconds) > 0
                and elapsed >= float(max_stall_seconds)
            ):
                abort_msg = (
                    "filter_mixed_reward_group aborted after reaching "
                    f"max_stall_seconds={max_stall_seconds} ({summary})."
                )
            elif streak % 16 == 0:
                warn_msg = (
                    f"filter_mixed_reward_group still waiting for a mixed group "
                    f"({summary})."
                )

    if warn_msg is not None:
        logger.warning("%s", warn_msg)
    if abort_msg is not None:
        _raise_workflow_contract_error(abort_msg)

    return accept


class HarborAgentWorkflow:
    """AReaL proxy-mode agent workflow backed by Harbor ``Trial`` execution.

    AReaL detects ``async def run(self, data, **extra_kwargs)`` and wraps this
    class automatically in ``OpenAIProxyWorkflow`` (and ``GroupedRolloutWorkflow``
    when ``gconfig.n_samples > 1``).
    """

    _LOOP_SEMAPHORES: weakref.WeakKeyDictionary[
        asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]
    ] = weakref.WeakKeyDictionary()

    def __init__(
        self,
        harbor_config: HarborConfig | dict[str, Any] | None = None,
        gen_args: dict[str, Any] | None = None,
        trials_root: str | None = None,
    ) -> None:
        self.harbor_config = _coerce_harbor_config(harbor_config)
        self.gen_args = dict(gen_args or {})
        self.trials_root = trials_root or self.harbor_config.trials_root
        self._agent_meta_cache: tuple[bool, type[Any] | None] | None = None
        self._group_state_lock = threading.Lock()
        self._group_state_pid = os.getpid()
        self._consecutive_unusable_groups = 0
        self._total_unusable_groups = 0
        self._total_observed_groups = 0

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Return a loop-wide semaphore enforcing ``max_concurrent_trials`` across groups."""
        loop = asyncio.get_running_loop()
        limit = int(self.harbor_config.max_concurrent_trials)
        per_loop = self._LOOP_SEMAPHORES.get(loop)
        if per_loop is None:
            per_loop = {}
            self._LOOP_SEMAPHORES[loop] = per_loop
        sem = per_loop.get(limit)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            per_loop[limit] = sem
        return sem

    def _get_agent_meta(self) -> tuple[bool, type[Any] | None]:
        if self._agent_meta_cache is None:
            self._agent_meta_cache = is_installed_agent_class(
                self.harbor_config.agent_name,
                self.harbor_config.agent_import_path,
            )
        return self._agent_meta_cache

    def _create_trial_root(self, task_id: str, session_id: str | None) -> Path:
        slug = _sanitize_name(task_id, max_len=32)
        suffix = _sanitize_name(session_id or uuid.uuid4().hex[:10], max_len=16)
        if self.trials_root:
            base = Path(self.trials_root).expanduser()
            base.mkdir(parents=True, exist_ok=True)
            trial_root = base / f"{slug}-{suffix}-{uuid.uuid4().hex[:6]}"
            trial_root.mkdir(parents=True, exist_ok=True)
            return trial_root
        return Path(tempfile.mkdtemp(prefix=f"areal-harbor-{slug}-"))

    def build_trial_config(
        self,
        *,
        task_path: str | Path,
        task_id: str,
        trials_dir: Path,
        base_url: str,
        api_key: str,
        session_id: str | None = None,
        parser_name: str | None = None,
        credential_ref: str | None = None,
    ) -> Any:
        """Build an isolated Harbor ``TrialConfig`` wired to AReaL's proxy session."""
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.trial.config import (
            AgentConfig,
            EnvironmentConfig,
            TaskConfig,
            TrialConfig,
            VerifierConfig,
        )

        installed_agent, agent_cls = self._get_agent_meta()
        api_format = resolve_api_format(
            self.harbor_config.agent_name,
            self.harbor_config.model_api_format,
        )
        resolved_base_url, allowlist_host = resolve_proxy_endpoint(
            base_url=base_url,
            api_format=api_format,
            environment_type=self.harbor_config.environment_type,
            installed_agent=installed_agent,
            agent_name=self.harbor_config.agent_import_path
            or self.harbor_config.agent_name,
            proxy_public_base_url=self.harbor_config.proxy_public_base_url,
            container_proxy_host=self.harbor_config.container_proxy_host,
        )

        key_env_name = resolve_api_key_env_name(api_format)
        model_name = resolve_model_name(self.harbor_config.model_name, api_format)
        filtered_kwargs = _filter_agent_kwargs(
            agent_cls,
            self.harbor_config.agent_kwargs,
            gen_args=self.gen_args,
            agent_name=self.harbor_config.agent_name,
            task_id=task_id,
        )
        options_model = getattr(agent_cls, "options_model", None)
        options_fields = (
            set(options_model.model_fields.keys())
            if options_model is not None and hasattr(options_model, "model_fields")
            else set()
        )
        effective_credential_ref = credential_ref
        if (
            effective_credential_ref is None
            and not installed_agent
            and "credential_ref" in options_fields
        ):
            from examples.harbor.camel_harbor_agent import (
                register_ephemeral_credential,
            )

            effective_credential_ref = register_ephemeral_credential(api_key)

        connection_fields, agent_env, agent_kwargs = _build_agent_connection_fields(
            agent_config_cls=AgentConfig,
            agent_cls=agent_cls,
            base_kwargs=filtered_kwargs,
            base_env=self.harbor_config.agent_env,
            resolved_base_url=resolved_base_url,
            api_format=api_format,
            key_env_name=key_env_name,
            api_key=api_key,
            skip_model_parsing=self.harbor_config.skip_model_parsing,
            installed_agent=installed_agent,
            credential_ref=effective_credential_ref,
            model_api_format_cls=_load_model_api_format_enum(),
        )

        trial_suffix = _sanitize_name(session_id or uuid.uuid4().hex[:8], max_len=16)
        trial_nonce = uuid.uuid4().hex[:6]
        trial_name = (
            f"{_sanitize_name(task_id, max_len=32)}__{trial_suffix}-{trial_nonce}"
        )

        agent_config = AgentConfig(
            name=None
            if self.harbor_config.agent_import_path
            else self.harbor_config.agent_name,
            import_path=self.harbor_config.agent_import_path,
            model_name=model_name,
            override_timeout_sec=self.harbor_config.override_agent_timeout_sec,
            override_setup_timeout_sec=self.harbor_config.override_setup_timeout_sec,
            extra_allowed_hosts=[allowlist_host] if allowlist_host else [],
            skills=list(self.harbor_config.skills),
            kwargs=agent_kwargs,
            env=agent_env,
            **connection_fields,
        )

        environment_config = EnvironmentConfig(
            type=EnvironmentType(self.harbor_config.environment_type),
            delete=self.harbor_config.delete_environment,
            force_build=self.harbor_config.force_build,
            env=dict(self.harbor_config.environment_env),
            kwargs=dict(self.harbor_config.environment_kwargs),
        )

        verifier_config_kwargs: dict[str, Any] = {
            "override_timeout_sec": self.harbor_config.override_verifier_timeout_sec,
        }
        verifier_fields = set(getattr(VerifierConfig, "model_fields", {}).keys())
        if self.harbor_config.verifier_import_path and "import_path" in verifier_fields:
            verifier_config_kwargs["import_path"] = (
                self.harbor_config.verifier_import_path
            )
        merged_verifier_kwargs = dict(self.harbor_config.verifier_kwargs)
        if parser_name and self.harbor_config.verifier_import_path:
            merged_verifier_kwargs["parser_name"] = str(parser_name)
        if merged_verifier_kwargs and "kwargs" in verifier_fields:
            verifier_config_kwargs["kwargs"] = merged_verifier_kwargs
        if self.harbor_config.verifier_env and "env" in verifier_fields:
            verifier_config_kwargs["env"] = dict(self.harbor_config.verifier_env)

        verifier_config = VerifierConfig(**verifier_config_kwargs)

        return TrialConfig(
            task=TaskConfig(path=Path(task_path)),
            trial_name=trial_name,
            trials_dir=trials_dir,
            agent=agent_config,
            environment=environment_config,
            verifier=verifier_config,
        )

    async def _safe_stop_trial(self, trial: Any) -> None:
        """Best-effort shielded teardown of a Harbor trial's sandbox environment."""
        if trial is None:
            return
        stop_fn = getattr(trial, "_stop_agent_environment", None)
        if callable(stop_fn):
            try:
                await asyncio.shield(stop_fn())
                return
            except Exception as exc:
                logger.warning("Failed to stop Harbor trial environment: %s", exc)
                return

        env = getattr(trial, "agent_environment", None)
        if env is not None and hasattr(env, "stop"):
            try:
                await asyncio.shield(
                    env.stop(delete=self.harbor_config.delete_environment)
                )
            except Exception as exc:
                logger.warning("Failed to stop Harbor agent_environment: %s", exc)

    def _maybe_cleanup_trial_dir(
        self,
        trial_dir: Path,
        *,
        failed: bool,
        secrets_to_scrub: set[str] | None = None,
    ) -> list[str]:
        retention = self.harbor_config.keep_trial_artifacts
        should_delete = retention == "none" or (retention == "failed" and not failed)
        if should_delete:
            shutil.rmtree(trial_dir, ignore_errors=True)
            return []
        if secrets_to_scrub:
            return _scrub_trial_artifacts(trial_dir, secrets_to_scrub)
        return []

    @staticmethod
    def _extract_timing_metrics(result: Any) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for attr, metric_name in (
            ("environment_setup", "harbor/env_setup_sec"),
            ("agent_setup", "harbor/agent_setup_sec"),
            ("agent_execution", "harbor/agent_exec_sec"),
            ("verifier", "harbor/verifier_sec"),
        ):
            timing = getattr(result, attr, None)
            if timing is None:
                continue
            started = getattr(timing, "started_at", None)
            finished = getattr(timing, "finished_at", None)
            if started is not None and finished is not None:
                duration = (finished - started).total_seconds()
                if math.isfinite(duration) and duration >= 0.0:
                    metrics[metric_name] = float(duration)
        return metrics

    async def run(
        self,
        data: dict[str, Any],
        **extra_kwargs: Any,
    ) -> Any:
        """Execute a single graded Harbor trial and return a typed outcome (or float)."""
        from harbor.trial.trial import Trial

        base_url: str | None = extra_kwargs.get("base_url")
        api_key: str | None = extra_kwargs.get("api_key")
        session_id: str | None = extra_kwargs.get("session_id")
        if not base_url:
            raise ValueError("base_url is required by HarborAgentWorkflow.run()")
        if not api_key:
            raise ValueError("api_key is required by HarborAgentWorkflow.run()")

        task_path = data.get("task_path")
        if not task_path:
            raise ValueError("Dataset record is missing required field 'task_path'.")
        task_id = str(data.get("task_id") or Path(task_path).name)

        metadata: dict[str, Any] = {
            "harbor_task_id": task_id,
            "harbor_agent": self.harbor_config.agent_import_path
            or self.harbor_config.agent_name,
            "harbor_environment": self.harbor_config.environment_type,
        }
        if "manifest_index" in data and data["manifest_index"] is not None:
            metadata["harbor_manifest_index"] = int(data["manifest_index"])
        _EPISODE_METADATA.set(metadata)
        _EPISODE_METRICS.set({})

        trial_root = await asyncio.to_thread(
            self._create_trial_root, task_id, session_id
        )
        trial: Any = None
        failed = False
        credential_ref: str | None = None
        release_credential_fn: Any = None

        installed_agent, agent_cls = self._get_agent_meta()
        options_model = getattr(agent_cls, "options_model", None)
        options_fields = (
            set(options_model.model_fields.keys())
            if options_model is not None and hasattr(options_model, "model_fields")
            else set()
        )
        if not installed_agent and "credential_ref" in options_fields:
            from examples.harbor.camel_harbor_agent import (
                register_ephemeral_credential,
                release_ephemeral_credential,
            )

            credential_ref = register_ephemeral_credential(api_key)
            release_credential_fn = release_ephemeral_credential

        try:
            trial_config = self.build_trial_config(
                task_path=task_path,
                task_id=task_id,
                trials_dir=trial_root,
                base_url=base_url,
                api_key=api_key,
                session_id=session_id,
                parser_name=data.get("parser_name"),
                credential_ref=credential_ref,
            )
            metadata["harbor_trial_name"] = trial_config.trial_name

            sem_wait_start = time.monotonic()
            async with self._get_semaphore():
                sem_wait_sec = max(0.0, time.monotonic() - sem_wait_start)
                _EPISODE_METRICS.set({"harbor/semaphore_wait_sec": sem_wait_sec})
                trial = await Trial.create(trial_config)
                try:
                    result = await asyncio.wait_for(
                        trial.run(),
                        timeout=self.harbor_config.trial_timeout_sec,
                    )
                except TimeoutError as exc:
                    failed = True
                    await self._safe_stop_trial(trial)
                    metadata["harbor_exception_type"] = "TrialWallClockTimeout"
                    _EPISODE_METRICS.set(
                        {
                            "harbor/semaphore_wait_sec": sem_wait_sec,
                            "harbor/error/TrialWallClockTimeout": 1.0,
                        }
                    )
                    raise HarborSystemError(
                        f"Harbor trial {trial_config.trial_name} exceeded wall-clock "
                        f"timeout ({self.harbor_config.trial_timeout_sec}s).",
                        exception_type="TrialWallClockTimeout",
                    ) from exc

            episode_metrics = self._extract_timing_metrics(result)
            episode_metrics["harbor/semaphore_wait_sec"] = sem_wait_sec

            collected_exceptions, infra_error_codes = _collect_trial_error_signals(
                result
            )
            exc_type: str | None = None
            exc_msg = ""
            if collected_exceptions:
                exc_type = collected_exceptions[0][1]
                exc_msg = collected_exceptions[0][2]
                metadata["harbor_exception_type"] = exc_type
                metadata["harbor_exception_types"] = [
                    et for _, et, _ in collected_exceptions
                ]
                if any(src.startswith("step:") for src, _, _ in collected_exceptions):
                    metadata["harbor_step_exception"] = True
                for _, et, _ in collected_exceptions:
                    episode_metrics[f"harbor/error/{et}"] = 1.0
            if infra_error_codes:
                metadata["harbor_infra_error_codes"] = list(infra_error_codes)
                for code in infra_error_codes:
                    episode_metrics[f"harbor/infra_error/{code}"] = 1.0

            reward_valid = getattr(result, "reward_valid", None)
            if reward_valid is not None:
                metadata["harbor_reward_valid"] = bool(reward_valid)
            _EPISODE_METRICS.set(episode_metrics)

            # Tier 1: Infrastructure/system errors and explicit reward_valid=False
            # unconditionally take precedence over populated verifier rewards and
            # over model penalties (protecting against Harbor 0.27's permissive
            # default policy for unknown exceptions and against step-level errors).
            known_non_infra = (
                GRADABLE_AGENT_EXCEPTION_TYPES | MODEL_FAILURE_EXCEPTION_TYPES
            )
            infra_exceptions = [
                (src, et, msg)
                for src, et, msg in collected_exceptions
                if et not in known_non_infra
            ]
            if infra_error_codes or reward_valid is False or infra_exceptions:
                failed = True
                if infra_exceptions:
                    primary_src, primary_type, primary_msg = infra_exceptions[0]
                    detail = (
                        f"({primary_src}: {primary_type}): {primary_msg}"
                        if primary_msg
                        else f"({primary_src}: {primary_type})"
                    )
                elif infra_error_codes:
                    primary_type = infra_error_codes[0]
                    detail = f"(infra_error: {primary_type})"
                else:
                    primary_type = exc_type or "InvalidVerifierReward"
                    detail = f"(reward_valid=False, exc={primary_type}): {exc_msg}"
                metadata["harbor_exception_type"] = primary_type
                raise HarborSystemError(
                    f"Harbor trial {trial_config.trial_name} infrastructure/invalid "
                    f"grade failure {detail}",
                    exception_type=primary_type,
                )

            # Tier 2: Valid measured verifier grade (preserves genuinely measured
            # 0.0 scores and valid graded AgentTimeoutError / NonZeroAgentExitCodeError).
            verifier_result = getattr(result, "verifier_result", None)
            rewards = (
                getattr(verifier_result, "rewards", None)
                if verifier_result is not None
                else None
            )
            if rewards:
                score = extract_reward(
                    rewards,
                    reward_key=self.harbor_config.reward_key,
                    reward_weights=self.harbor_config.reward_weights or None,
                )
                if collected_exceptions:
                    failed = True
                    logger.info(
                        "Harbor trial %s recorded %s but verifier produced valid rewards; "
                        "preserving verifier score %.4f.",
                        trial_config.trial_name,
                        exc_type,
                        score,
                    )
                metadata["harbor_rewards"] = {
                    str(k): float(v) for k, v in rewards.items()
                }
                for key, val in rewards.items():
                    episode_metrics[f"harbor/reward/{key}"] = float(val)
                episode_metrics["harbor/reward_final"] = float(score)
                _EPISODE_METRICS.set(episode_metrics)
                return _make_ok_outcome(score)

            # Tier 3: Missing or empty verifier grade on a graded Harbor trial.
            # Reject as HarborSystemError before any timeout penalty can apply:
            # Harbor keeps the first exception (e.g. AgentTimeoutError) even when
            # subsequent verification fails and produces no reward. Only pure
            # model-limit exceptions where Harbor skipped verification entirely
            # (verifier timing absent and reward_valid absent) map to
            # HarborModelFailureError.
            failed = True
            verifier_started = getattr(result, "verifier", None) is not None
            if (
                exc_type in MODEL_FAILURE_EXCEPTION_TYPES
                and not verifier_started
                and reward_valid is None
            ):
                raise HarborModelFailureError(
                    f"Harbor trial {trial_config.trial_name} model failure "
                    f"({exc_type}): {exc_msg}",
                    exception_type=exc_type,
                )
            missing_type = exc_type or "MissingVerifierReward"
            metadata["harbor_exception_type"] = missing_type
            raise HarborSystemError(
                f"Harbor trial {trial_config.trial_name} produced no verifier "
                f"rewards (first_exception={missing_type}): {exc_msg}",
                exception_type=missing_type,
            )

        except asyncio.CancelledError:
            failed = True
            await self._safe_stop_trial(trial)
            raise
        except Exception:
            failed = True
            raise
        finally:
            if release_credential_fn is not None and credential_ref is not None:
                release_credential_fn(credential_ref)
            secrets_to_scrub = {api_key} if api_key else None
            scrub_failures = await asyncio.to_thread(
                self._maybe_cleanup_trial_dir,
                trial_root,
                failed=failed,
                secrets_to_scrub=secrets_to_scrub,
            )
            if scrub_failures:
                metadata["harbor_secret_scrub_failures"] = scrub_failures

    # -------------------------------------------------------------------------
    # Optional hooks invoked by AReaL's OpenAIProxyWorkflow
    # -------------------------------------------------------------------------

    def classify_proxy_failure(
        self,
        error: Exception,
        *,
        context_overflow: bool = False,
        interaction_count: int = 0,
        invalid_tool_json: bool = False,
    ) -> AgentFailureDisposition:
        """Map Harbor exceptions to AReaL's failure dispositions."""
        if isinstance(error, HarborSystemError):
            return "system_failure_reject"
        if isinstance(error, HarborModelFailureError):
            return (
                "model_failure_zero"
                if interaction_count > 0
                else "system_failure_reject"
            )
        if (context_overflow or invalid_tool_json) and interaction_count > 0:
            return "model_failure_zero"
        return "unknown_failure_reject"

    def should_reject_failed_sample(
        self,
        error: Exception,
        disposition: AgentFailureDisposition | None,
    ) -> bool:
        """Drop infra/system failures as ``None`` instead of aborting the group."""
        return disposition in ("system_failure_reject", "unknown_failure_reject")

    def get_episode_metadata(self) -> dict[str, Any]:
        """Return bounded JSON-serializable audit metadata for the current episode."""
        return dict(_EPISODE_METADATA.get() or {})

    def record_group_metrics(
        self,
        data: dict[str, Any],
        rewards: list[float | None],
        group_size: int,
    ) -> None:
        """Track unpruned group usability and abort on consecutive unusable streaks.

        ``GroupedRolloutWorkflow`` invokes this hook even when 0 or 1 samples
        survive (before ``WorkflowExecutor`` would ever reach ``should_accept_fn``).
        """
        is_eval = False
        try:
            from areal.infra import workflow_context

            is_eval = bool(workflow_context.get().is_eval)
        except Exception:
            is_eval = False
        if is_eval:
            return

        limit = int(self.harbor_config.max_consecutive_unusable_groups)
        usable = sum(1 for r in rewards if r is not None)
        min_required = 2 if int(group_size) >= 2 else 1
        is_usable = usable >= min_required

        _record_stats_safe(
            {
                "harbor/group_usable_slots": float(usable),
                "harbor/group_unusable": float(not is_usable),
            }
        )

        abort_msg: str | None = None
        warn_msg: str | None = None
        pid = os.getpid()
        with self._group_state_lock:
            if self._group_state_pid != pid:
                self._group_state_pid = pid
                self._consecutive_unusable_groups = 0
                self._total_unusable_groups = 0
                self._total_observed_groups = 0
            self._total_observed_groups += 1
            if is_usable:
                self._consecutive_unusable_groups = 0
            else:
                self._consecutive_unusable_groups += 1
                self._total_unusable_groups += 1
                streak = self._consecutive_unusable_groups
                summary = (
                    f"pid={pid} streak={streak} "
                    f"total_unusable={self._total_unusable_groups}/"
                    f"{self._total_observed_groups} "
                    f"last_usable={usable}/{group_size}"
                )
                if limit > 0 and streak >= limit:
                    abort_msg = (
                        "HarborAgentWorkflow aborted after reaching "
                        f"max_consecutive_unusable_groups={limit} ({summary})."
                    )
                elif streak % 8 == 0:
                    warn_msg = (
                        "HarborAgentWorkflow observed consecutive unusable "
                        f"groups ({summary})."
                    )

        if warn_msg is not None:
            logger.warning("%s", warn_msg)
        if abort_msg is not None:
            _raise_workflow_contract_error(abort_msg)

    def record_episode_metrics(
        self,
        data: dict[str, Any],
        reward: float | None,
    ) -> None:
        """Emit per-dimension Harbor verifier and timing metrics."""
        _record_stats_safe(_EPISODE_METRICS.get() or {})

    def record_failure_disposition(
        self,
        data: dict[str, Any],
        error: Exception,
        disposition: AgentFailureDisposition,
    ) -> None:
        """Emit failure counters when a Harbor episode fails or is rejected."""
        metrics = dict(_EPISODE_METRICS.get() or {})
        metrics[f"harbor/disposition/{disposition}"] = 1.0
        _record_stats_safe(metrics)
