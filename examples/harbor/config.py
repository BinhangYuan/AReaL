# SPDX-License-Identifier: Apache-2.0
"""Configuration dataclasses for training agents on Harbor tasks with AReaL."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

VALID_SOURCE_TYPES: frozenset[str] = frozenset({"auto", "local", "registry"})
VALID_ARTIFACT_RETENTIONS: frozenset[str] = frozenset({"none", "failed", "all"})
VALID_API_FORMATS: frozenset[str] = frozenset(
    {
        "auto",
        "openai_chat_completions",
        "openai_responses",
        "anthropic_messages",
    }
)


@dataclass
class HarborConfig:
    """Harbor environment, agent, and dataset settings for AReaL RL training.

    Constraints:
        - ``source_type`` must be one of ``auto``, ``local``, or ``registry``.
        - ``model_api_format`` must be ``auto`` or a proxy-supported Harbor
          ``ModelApiFormat`` value.
        - ``0.0 <= val_split_ratio < 1.0``.
        - ``max_concurrent_trials >= 1``, ``prebuild_concurrency >= 1``.
        - ``trial_timeout_sec > 0`` and ``prebuild_timeout_sec > 0``.
        - Every value in ``reward_weights`` must be finite.
    """

    # Dataset & task discovery
    dataset_source: str = field(
        default="",
        metadata={
            "help": (
                "Local Harbor task directory (containing one or more task.toml "
                "files) or Harbor registry dataset spec (e.g. 'terminal-bench@2.0')."
            )
        },
    )
    eval_dataset_source: str = field(
        default="",
        metadata={
            "help": (
                "Optional separate evaluation task directory or Harbor registry "
                "dataset spec."
            )
        },
    )
    source_type: str = field(
        default="auto",
        metadata={
            "help": "How to interpret dataset_source: 'auto', 'local', or 'registry'.",
            "choices": ["auto", "local", "registry"],
        },
    )
    registry_cache_dir: str = field(
        default="",
        metadata={
            "help": (
                "Optional cache directory for downloaded Harbor registry tasks. "
                "Use shared storage (e.g. NFS) for multi-node Ray/Slurm runs."
            )
        },
    )
    val_split_ratio: float = field(
        default=0.0,
        metadata={
            "help": (
                "Deterministic validation split ratio in [0, 1) used when "
                "eval_dataset_source is empty."
            )
        },
    )
    min_train_items: int = field(
        default=0,
        metadata={
            "help": (
                "Minimum number of train dataset rows. Small task suites are "
                "cycled up to this count so DataLoader batching stays full."
            )
        },
    )
    manifest_parquet: str = field(
        default="",
        metadata={
            "help": (
                "Optional Parquet/JSONL manifest file specifying exact task row "
                "order (e.g. tbench-selected-tasks-easy.parquet) so AReaL's "
                "DistributedSampler reproduces the identical prompt shuffle order."
            )
        },
    )
    manifest_task_column: str = field(
        default="task_name",
        metadata={"help": "Column name in manifest_parquet identifying each task."},
    )

    # Harbor agent configuration
    agent_name: str = field(
        default="terminus-2",
        metadata={
            "help": (
                "Registered Harbor agent name (e.g. 'terminus-2', 'claude-code', "
                "'codex', 'mini-swe-agent', 'openhands-sdk', 'opencode') or "
                "'module:ClassName'."
            )
        },
    )
    agent_import_path: str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional explicit import path ('module.path:ClassName') for a "
                "custom Harbor BaseAgent subclass."
            )
        },
    )
    model_name: str = field(
        default="",
        metadata={
            "help": (
                "Model identifier passed to Harbor AgentConfig.model_name. "
                "Defaults to 'openai/default' or 'anthropic/default' based on "
                "the selected protocol."
            )
        },
    )
    model_api_format: str = field(
        default="auto",
        metadata={
            "help": (
                "Inference protocol used between the Harbor agent and AReaL's "
                "proxy server."
            ),
            "choices": [
                "auto",
                "openai_chat_completions",
                "openai_responses",
                "anthropic_messages",
            ],
        },
    )
    skip_model_parsing: bool = field(
        default=False,
        metadata={
            "help": (
                "Forward model_name verbatim without provider prefix resolution "
                "in Harbor."
            )
        },
    )
    agent_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Extra keyword arguments forwarded to Harbor AgentConfig.kwargs "
                "(e.g. max_turns, enable_summarize, prompt_template_path)."
            )
        },
    )
    agent_env: dict[str, str] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Extra static environment variables forwarded to AgentConfig.env. "
                "Conflicting API-key env vars (e.g. OPENAI_API_KEY / ANTHROPIC_API_KEY) "
                "are rejected for host-side agents; for container-installed agents, "
                "per-session proxy API keys always take precedence."
            )
        },
    )
    skills: list[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Optional Harbor skill paths or sources forwarded to "
                "AgentConfig.skills."
            )
        },
    )

    # Harbor environment & execution configuration
    environment_type: str = field(
        default="docker",
        metadata={
            "help": (
                "Harbor EnvironmentType value (e.g. 'docker', 'podman', "
                "'daytona', 'modal', 'e2b')."
            )
        },
    )
    environment_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Extra kwargs passed to Harbor EnvironmentConfig.kwargs."},
    )
    environment_env: dict[str, str] = field(
        default_factory=dict,
        metadata={"help": "Extra env vars passed to Harbor EnvironmentConfig.env."},
    )
    delete_environment: bool = field(
        default=True,
        metadata={"help": "Delete sandbox containers/VMs after each trial completes."},
    )
    force_build: bool = field(
        default=False,
        metadata={"help": "Force rebuilding task environment images in Harbor."},
    )
    max_concurrent_trials: int = field(
        default=16,
        metadata={
            "help": (
                "Maximum number of concurrent Harbor trials inside a single "
                "rollout worker process."
            )
        },
    )
    override_agent_timeout_sec: float | None = field(
        default=None,
        metadata={"help": "Optional override for AgentConfig.override_timeout_sec."},
    )
    override_setup_timeout_sec: float | None = field(
        default=None,
        metadata={
            "help": "Optional override for AgentConfig.override_setup_timeout_sec."
        },
    )
    override_verifier_timeout_sec: float | None = field(
        default=None,
        metadata={"help": "Optional override for VerifierConfig.override_timeout_sec."},
    )
    verifier_import_path: str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional custom Harbor BaseVerifier import path "
                "('module.path:ClassName', e.g. TB1PassRatioVerifier)."
            )
        },
    )
    verifier_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Extra kwargs forwarded to Harbor VerifierConfig.kwargs."},
    )
    verifier_env: dict[str, str] = field(
        default_factory=dict,
        metadata={"help": "Extra env vars forwarded to Harbor VerifierConfig.env."},
    )
    trial_timeout_sec: float = field(
        default=1800.0,
        metadata={
            "help": "Hard wall-clock safety timeout in seconds for a single trial."
        },
    )

    # Pre-building & artifacts
    prebuild_images: bool = field(
        default=False,
        metadata={
            "help": (
                "Pre-build local Docker images for all discovered tasks before "
                "launching PPOTrainer.train()."
            )
        },
    )
    prebuild_concurrency: int = field(
        default=4,
        metadata={"help": "Maximum concurrent Docker builds during pre-building."},
    )
    prebuild_timeout_sec: float = field(
        default=600.0,
        metadata={"help": "Per-task build timeout in seconds during pre-building."},
    )
    trials_root: str = field(
        default="",
        metadata={
            "help": (
                "Directory for per-rollout Harbor trial working directories. "
                "Defaults to a subdirectory under cluster.fileroot."
            )
        },
    )
    keep_trial_artifacts: str = field(
        default="failed",
        metadata={
            "help": (
                "Which trial directories to retain on disk after completion: "
                "'none', 'failed', or 'all'."
            ),
            "choices": ["none", "failed", "all"],
        },
    )

    # Reward & failure semantics
    reward_key: str = field(
        default="reward",
        metadata={
            "help": (
                "Reward key extracted from Harbor VerifierResult.rewards when "
                "reward_weights is empty."
            )
        },
    )
    reward_weights: dict[str, float] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Optional weighted sum mapping {reward_key: weight} for "
                "multi-reward Harbor tasks (reward.json)."
            )
        },
    )
    agent_timeout_as_zero: bool = field(
        default=True,
        metadata={
            "help": (
                "Legacy compatibility toggle for AgentTimeoutError. In graded "
                "Harbor runs (the default), Harbor still runs the verifier after "
                "AgentTimeoutError: valid measured scores (including 0.0) are "
                "preserved, whereas missing/empty/invalid verifier grades are "
                "always rejected as HarborSystemError before any timeout penalty "
                "can apply."
            )
        },
    )
    max_consecutive_unusable_groups: int = field(
        default=32,
        metadata={
            "help": (
                "Per-worker circuit-breaker limit on consecutive unpruned training "
                "groups with fewer than 2 usable trajectories (0 disables)."
            )
        },
    )
    max_collection_stall_seconds: float = field(
        default=1800.0,
        metadata={
            "help": (
                "Driver-side watchdog deadline in seconds measured strictly during "
                "training batch collection since the last accepted group (0 disables). "
                "Protects fixed-batch runs (dynamic_bs=false) against pruned groups, "
                "RPC hangs, and multi-worker stalls."
            )
        },
    )

    # Networking overrides for Tier 2 container-installed agents
    proxy_public_base_url: str = field(
        default="",
        metadata={
            "help": (
                "Optional externally reachable proxy URL override for "
                "container-installed agents (e.g. remote cloud sandboxes)."
            )
        },
    )
    container_proxy_host: str = field(
        default="",
        metadata={
            "help": (
                "Optional host/IP replacement when rewriting loopback proxy URLs "
                "for local Docker/Podman container-installed agents."
            )
        },
    )

    def __post_init__(self) -> None:
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(
                f"Invalid harbor.source_type: {self.source_type!r}. "
                f"Expected one of {sorted(VALID_SOURCE_TYPES)}."
            )
        if self.model_api_format not in VALID_API_FORMATS:
            raise ValueError(
                f"Invalid harbor.model_api_format: {self.model_api_format!r}. "
                f"Expected one of {sorted(VALID_API_FORMATS)}."
            )
        if self.keep_trial_artifacts not in VALID_ARTIFACT_RETENTIONS:
            raise ValueError(
                f"Invalid harbor.keep_trial_artifacts: {self.keep_trial_artifacts!r}. "
                f"Expected one of {sorted(VALID_ARTIFACT_RETENTIONS)}."
            )
        if not (0.0 <= self.val_split_ratio < 1.0):
            raise ValueError(
                f"harbor.val_split_ratio must be in [0.0, 1.0), got {self.val_split_ratio}."
            )
        if self.min_train_items < 0:
            raise ValueError(
                f"harbor.min_train_items must be >= 0, got {self.min_train_items}."
            )
        if self.max_concurrent_trials < 1:
            raise ValueError(
                f"harbor.max_concurrent_trials must be >= 1, got {self.max_concurrent_trials}."
            )
        if self.prebuild_concurrency < 1:
            raise ValueError(
                f"harbor.prebuild_concurrency must be >= 1, got {self.prebuild_concurrency}."
            )
        if self.trial_timeout_sec <= 0:
            raise ValueError(
                f"harbor.trial_timeout_sec must be > 0, got {self.trial_timeout_sec}."
            )
        if self.prebuild_timeout_sec <= 0:
            raise ValueError(
                f"harbor.prebuild_timeout_sec must be > 0, got {self.prebuild_timeout_sec}."
            )
        if self.max_consecutive_unusable_groups < 0:
            raise ValueError(
                "harbor.max_consecutive_unusable_groups must be >= 0, "
                f"got {self.max_consecutive_unusable_groups}."
            )
        if not math.isfinite(float(self.max_collection_stall_seconds)) or (
            self.max_collection_stall_seconds < 0
        ):
            raise ValueError(
                "harbor.max_collection_stall_seconds must be a finite number >= 0, "
                f"got {self.max_collection_stall_seconds}."
            )
        for key, weight in self.reward_weights.items():
            if not isinstance(weight, (int, float)) or not math.isfinite(float(weight)):
                raise ValueError(
                    f"harbor.reward_weights[{key!r}] must be a finite number, got {weight!r}."
                )
