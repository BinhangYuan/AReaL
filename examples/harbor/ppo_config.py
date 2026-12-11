# SPDX-License-Identifier: Apache-2.0
"""PPO/GRPO configuration subclass for Harbor RL training.

Kept in an importable module separate from ``train.py`` so AReaL's RPC worker
processes can always deserialize ``HarborPPOConfig`` even when training is
launched via ``python3 examples/harbor/train.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from examples.harbor.config import HarborConfig

from areal.api.cli_args import PPOConfig


@dataclass
class HarborPPOConfig(PPOConfig):
    """PPO/GRPO configuration extended with Harbor task and trial settings."""

    harbor: HarborConfig = field(default_factory=HarborConfig)
    should_accept_fn: str | None = field(
        default=None,
        metadata={"help": "Optional import path of a dynamic rollout filter function."},
    )
    should_accept_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Keyword arguments forwarded to should_accept_fn."},
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.should_accept_kwargs and self.should_accept_fn is None:
            raise ValueError(
                "should_accept_kwargs requires should_accept_fn to be set."
            )
