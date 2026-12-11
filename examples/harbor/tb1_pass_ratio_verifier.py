# SPDX-License-Identifier: Apache-2.0
"""Dense pass-ratio Harbor Verifier aligned with AReaL/examples/terminal_bench.

Harbor's default ``harbor tasks migrate`` writes binary ``0`` or ``1`` to
``/logs/verifier/reward.txt``. In contrast, ``examples/terminal_bench`` computes
dense partial credit ``pass_ratio = passed_tests / total_tests`` via
``ParserFactory`` (+ optional ``+1.0`` completion bonus when
``encourage_completion_reward=True``).

``TB1PassRatioVerifier`` subclasses Harbor's ``Verifier`` to run the standard
task verifier script and then compute both ``pass_ratio`` and ``all_passed``
from CTRF JSON, ``terminal_bench.parsers.ParserFactory`` (if installed), or
pytest summary output — persisting all dimensions to ``reward.json``.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.verifier import (
    RewardFileEmptyError,
    RewardFileNotFoundError,
    Verifier,
)

_PYTEST_SUMMARY_COUNT_RE = re.compile(
    r"(\d+)\s+(passed|failed|error|errors|xfailed|xpassed|skipped)\b"
)
_PYTEST_STATUS_LINE_RE = re.compile(
    r"^(?:PASSED|FAILED|ERROR)\s+\S+|\S+::\S+\s+(?:PASSED|FAILED|ERROR)\b",
    re.MULTILINE,
)


def parse_ctrf_pass_ratio(ctrf_path: Path) -> tuple[int, int] | None:
    """Return ``(passed, total)`` from a CTRF JSON report if present and valid."""
    if not ctrf_path.is_file():
        return None
    try:
        payload = json.loads(ctrf_path.read_text(encoding="utf-8"))
        summary = (payload.get("results") or {}).get("summary") or {}
        total = int(summary.get("tests") or 0)
        passed = int(summary.get("passed") or 0)
        if total > 0:
            return max(0, min(passed, total)), total
    except Exception:
        return None
    return None


def parse_terminal_bench_parser(
    test_output: str,
    parser_name: str,
) -> tuple[int, int] | None:
    """Try ``terminal_bench.parsers.ParserFactory`` when installed."""
    if not parser_name or not test_output:
        return None
    try:
        from terminal_bench.parsers.base_parser import UnitTestStatus
        from terminal_bench.parsers.parser_factory import ParserFactory

        parser = ParserFactory.get_parser(parser_name)
        results = parser.parse(test_output)
        if results:
            total = len(results)
            passed = sum(
                1 for status in results.values() if status == UnitTestStatus.PASSED
            )
            return passed, total
    except Exception:
        return None
    return None


def parse_pytest_stdout_pass_ratio(test_output: str) -> tuple[int, int] | None:
    """Parse ``(passed, total)`` from standard pytest stdout output."""
    if not test_output:
        return None

    # 1. Look for pytest's final summary line (prefer the last matching line).
    summary_counts: dict[str, int] | None = None
    for line in reversed(test_output.splitlines()):
        stripped = line.strip()
        if " in " not in stripped and not stripped.startswith("="):
            continue
        matches = _PYTEST_SUMMARY_COUNT_RE.findall(stripped)
        if matches:
            counts: dict[str, int] = {}
            for num_str, label in matches:
                key = "error" if label == "errors" else label
                counts[key] = counts.get(key, 0) + int(num_str)
            if any(k in counts for k in ("passed", "failed", "error")):
                summary_counts = counts
                break

    if summary_counts is not None:
        passed = summary_counts.get("passed", 0)
        failed = summary_counts.get("failed", 0)
        errors = summary_counts.get("error", 0)
        total = passed + failed + errors
        if total > 0:
            return passed, total

    # 2. Fallback: count individual pytest verbose/short-summary lines.
    status_lines = _PYTEST_STATUS_LINE_RE.findall(test_output)
    if status_lines:
        passed = sum(1 for line in status_lines if "PASSED" in line)
        total = len(status_lines)
        if total > 0:
            return passed, total

    return None


def compute_pass_ratio_rewards(
    *,
    test_output: str,
    ctrf_path: Path | None = None,
    parser_name: str = "pytest",
    base_binary_reward: float = 0.0,
    encourage_completion_reward: bool = False,
) -> dict[str, float]:
    """Compute dense ``pass_ratio`` and binary ``all_passed`` reward dictionary."""
    counts = parse_ctrf_pass_ratio(ctrf_path) if ctrf_path is not None else None
    if counts is None:
        counts = parse_terminal_bench_parser(test_output, parser_name)
    if counts is None:
        counts = parse_pytest_stdout_pass_ratio(test_output)

    if counts is not None:
        passed, total = counts
        pass_ratio = float(passed) / float(total)
        all_passed = 1.0 if (total > 0 and passed == total) else 0.0
    else:
        passed = 1 if base_binary_reward >= 1.0 else 0
        total = 1
        pass_ratio = 1.0 if base_binary_reward >= 1.0 else 0.0
        all_passed = pass_ratio

    reward = pass_ratio
    if encourage_completion_reward and pass_ratio == 1.0:
        reward += 1.0

    return {
        "reward": float(reward),
        "pass_ratio": float(pass_ratio),
        "all_passed": float(all_passed),
        "binary_reward": float(base_binary_reward),
        "passed_tests": float(passed),
        "total_tests": float(total),
    }


class TB1PassRatioVerifier(Verifier):
    """Harbor Verifier returning dense ``pass_ratio`` matching ``CamelTerminalAgent``."""

    def __init__(
        self,
        *args: Any,
        parser_name: str = "pytest",
        encourage_completion_reward: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._parser_name = parser_name
        self._encourage_completion_reward = encourage_completion_reward

    async def verify(self) -> VerifierResult:
        try:
            base_result = await super().verify()
            base_rewards = base_result.rewards or {}
            base_binary = float(base_rewards.get("reward", 0.0))
        except (RewardFileNotFoundError, RewardFileEmptyError):
            base_binary = 0.0

        def _compute_and_persist_rewards() -> dict[str, float]:
            test_output = ""
            if self.trial_paths.test_stdout_path.is_file():
                test_output = self.trial_paths.test_stdout_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            ctrf_path = self.trial_paths.verifier_dir / "ctrf.json"

            computed = compute_pass_ratio_rewards(
                test_output=test_output,
                ctrf_path=ctrf_path,
                parser_name=self._parser_name,
                base_binary_reward=base_binary,
                encourage_completion_reward=self._encourage_completion_reward,
            )
            self.trial_paths.reward_json_path.write_text(
                json.dumps(computed, indent=2), encoding="utf-8"
            )
            return computed

        rewards = await asyncio.to_thread(_compute_and_persist_rewards)
        return VerifierResult(rewards=rewards)
