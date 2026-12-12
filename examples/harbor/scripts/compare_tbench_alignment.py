#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit AReaL + Harbor rollout JSONL dumps and generate alignment reports/plots.

Reads AReaL's ``rollout.dump_to_file=true`` JSONL files under
``<experiment_root>/rollout/<version>/<task_id>.jsonl`` (and optional Harbor
trial directories under ``harbor_trials/``), verifies rollout integrity
(non-empty assistant completions, finite rewards, advancing policy versions),
and exports ``rollout_audit_summary.json``, ``per_step_metrics.csv``, and an
optional PNG reward curve.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNCTION_BLOCK_RE = re.compile(
    r"\A<function=([^>\s]+)>\s*(.*?)\s*</function>\Z",
    re.DOTALL,
)


def _extract_gen_texts(rec: dict[str, Any]) -> list[str]:
    """Extract assistant generation turn strings from a rollout JSONL record."""
    segs = rec.get("segments")
    if isinstance(segs, list):
        texts = [
            str(s.get("text") or "")
            for s in segs
            if isinstance(s, dict) and s.get("role") == "gen"
        ]
        if texts:
            return texts
    comp = str(rec.get("completion") or "")
    return [comp] if comp else []


def _is_repetitive_generation(text: str, *, min_tokens: int = 40) -> bool:
    """Return True if generated text exhibits degenerate n-gram repetition loops."""
    tokens = text.split()
    if len(tokens) < min_tokens:
        return False
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not ngrams:
        return False
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return unique_ratio < 0.50


def _has_malformed_tool_call(gen_texts: list[str]) -> bool:
    """Return True if any generated turn contains an unclosed or unparseable <tool_call>."""
    for text in gen_texts:
        if "<tool_call>" not in text:
            continue
        if text.count("<tool_call>") != text.count("</tool_call>"):
            return True
        for raw in _TOOL_CALL_BLOCK_RE.findall(text):
            stripped = raw.strip()
            if (
                stripped.startswith("<function")
                or "<function=" in stripped
                or "<parameter=" in stripped
            ):
                if _XML_FUNCTION_BLOCK_RE.match(stripped) is None:
                    return True
                continue
            try:
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    return True
            except Exception:
                return True
    return False


def parse_main_log_step_metrics(main_log_path: str | Path) -> list[dict[str, float]]:
    """Extract per-step PPO stability metrics from AReaL's ``main.log``."""
    path = Path(main_log_path).expanduser().resolve()
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    # Ignore Train step 0/N blocks emitted by eval_before_train (no PPO update).
    blocks = re.split(r"Train step [1-9]\d*/\d+ done\.", text)
    step_metrics: list[dict[str, float]] = []
    patterns = {
        "kl_div_dual_avg": r"kl_div_dual/avg\s*│\s*([0-9.eE+-]+)",
        "behave_imp_weight_avg": r"behave_imp_weight/avg\s*│\s*([0-9.eE+-]+)",
        "entropy_avg": r"ppo_actor/update/entropy/avg\s*│\s*([0-9.eE+-]+)",
        "grad_norm": r"ppo_actor/update/grad_norm\s*│\s*([0-9.eE+-]+)",
        "clip_ratio_avg": r"ppo_actor/update/clip_ratio/avg\s*│\s*([0-9.eE+-]+)",
        "rs_filtered_fraction": r"ppo_actor/update/rs_filtered_fraction\s*│\s*([0-9.eE+-]+)",
        "harbor_pass_ratio": r"rollout/harbor/reward/pass_ratio\s*│\s*([0-9.eE+-]+)",
        "harbor_all_passed": r"rollout/harbor/reward/all_passed\s*│\s*([0-9.eE+-]+)",
    }
    # The stats table is printed right AFTER each "Train step X/Y done." line.
    for block in blocks[1:]:
        entry: dict[str, float] = {}
        for key, pat in patterns.items():
            m = re.search(pat, block)
            if m:
                try:
                    entry[key] = float(m.group(1))
                except ValueError:
                    pass
        if entry:
            step_metrics.append(entry)
    return step_metrics


def detect_collapse_warnings(
    per_version: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inspect per-version rollout & PPO stats and emit structured RL collapse warnings."""
    warnings: list[dict[str, Any]] = []
    if not per_version:
        return warnings

    init_turns = float(per_version[0].get("mean_turns") or 1.0)
    peak_full_pass = 0.0
    zero_full_pass_streak = 0

    for row in per_version:
        v = int(row["version"])
        rep_rate = float(row.get("repetition_rate") or 0.0)
        mal_rate = float(row.get("malformed_tool_call_rate") or 0.0)
        turns = float(row.get("mean_turns") or 1.0)
        full_pass = float(row.get("full_pass_rate") or 0.0)
        peak_full_pass = max(peak_full_pass, full_pass)

        if rep_rate >= 0.25:
            warnings.append(
                {
                    "version": v,
                    "code": "REPETITION_COLLAPSE",
                    "message": (
                        f"v{v}: degenerate repetition loop detected in "
                        f"{rep_rate * 100:.1f}% of rollouts."
                    ),
                }
            )
        if mal_rate >= 0.30:
            warnings.append(
                {
                    "version": v,
                    "code": "TOOL_CALL_SYNTAX_COLLAPSE",
                    "message": (
                        f"v{v}: malformed/unclosed <tool_call> syntax in "
                        f"{mal_rate * 100:.1f}% of rollouts."
                    ),
                }
            )
        if (
            v > 0
            and init_turns >= 8.0
            and turns <= 4.5
            and (mal_rate >= 0.20 or rep_rate >= 0.15)
        ):
            warnings.append(
                {
                    "version": v,
                    "code": "TURN_FLOOR_COLLAPSE",
                    "message": (
                        f"v{v}: mean_turns collapsed from {init_turns:.2f} to "
                        f"{turns:.2f} alongside syntax/repetition degradation."
                    ),
                }
            )

        if full_pass == 0.0:
            zero_full_pass_streak += 1
        else:
            zero_full_pass_streak = 0
        if peak_full_pass >= 0.20 and zero_full_pass_streak >= 3:
            warnings.append(
                {
                    "version": v,
                    "code": "ZERO_FULL_PASS_STREAK",
                    "message": (
                        f"v{v}: {zero_full_pass_streak} consecutive steps with "
                        f"0% full-pass solve rate (peak was {peak_full_pass * 100:.1f}%)."
                    ),
                }
            )

        entropy = row.get("entropy_avg")
        if entropy is not None and (float(entropy) < 0.05 or float(entropy) > 1.5):
            warnings.append(
                {
                    "version": v,
                    "code": "ENTROPY_ANOMALY",
                    "message": (
                        f"v{v}: policy entropy_avg={float(entropy):.4f} outside "
                        "healthy range [0.05, 1.50]."
                    ),
                }
            )
        kl_dual = row.get("kl_div_dual_avg")
        if kl_dual is not None and float(kl_dual) > 0.05:
            warnings.append(
                {
                    "version": v,
                    "code": "KL_SPIKE",
                    "message": (
                        f"v{v}: kl_div_dual/avg={float(kl_dual):.4f} exceeded 0.05."
                    ),
                }
            )
        grad_norm = row.get("grad_norm")
        if grad_norm is not None and float(grad_norm) > 5.0:
            warnings.append(
                {
                    "version": v,
                    "code": "GRAD_NORM_SPIKE",
                    "message": (
                        f"v{v}: grad_norm={float(grad_norm):.4f} exceeded 5.0."
                    ),
                }
            )

    return warnings


def load_rollout_records(rollout_dir: str | Path) -> list[dict[str, Any]]:
    """Load all dumped AReaL rollout JSONL records grouped by version directory."""
    root = Path(rollout_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Rollout directory does not exist: {root}")

    records: list[dict[str, Any]] = []
    version_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir()),
        key=lambda d: (int(d.name) if d.name.isdigit() else -1, d.name),
    )
    for vdir in version_dirs:
        version_num = int(vdir.name) if vdir.name.isdigit() else -1
        for jsonl_path in sorted(vdir.glob("*.jsonl")):
            with jsonl_path.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    text = line.strip()
                    if not text:
                        continue
                    rec = json.loads(text)
                    rec["_version_dir"] = version_num
                    rec["_source_file"] = str(jsonl_path)
                    rec["_line_no"] = line_no
                    records.append(rec)
    return records


def load_harbor_trial_rewards(trials_dir: str | Path) -> list[dict[str, Any]]:
    """Scan retained Harbor trial directories for verifier ``reward.json``/``reward.txt``."""
    root = Path(trials_dir).expanduser().resolve()
    if not root.is_dir():
        return []

    found: list[dict[str, Any]] = []
    for reward_json in sorted(root.rglob("verifier/reward.json")):
        try:
            payload = json.loads(reward_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        found.append(
            {
                "trial_dir": str(reward_json.parents[1]),
                "rewards": payload,
            }
        )
    if not found:
        for reward_txt in sorted(root.rglob("verifier/reward.txt")):
            try:
                val = float(reward_txt.read_text(encoding="utf-8").strip())
            except Exception:
                continue
            found.append(
                {
                    "trial_dir": str(reward_txt.parents[1]),
                    "rewards": {"reward": val},
                }
            )
    return found


def summarize_eval_rollouts(eval_rollout_dir: str | Path) -> list[dict[str, Any]]:
    """Aggregate held-out ``eval-rollout/<version>/*.jsonl`` into pass@1 ± SE per update."""
    root = Path(eval_rollout_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Eval rollout directory does not exist: {root}")

    checkpoints: list[dict[str, Any]] = []
    version_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    for vdir in version_dirs:
        v = int(vdir.name)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_rows: list[dict[str, Any]] = []
        for jf in sorted(vdir.glob("*.jsonl")):
            with jf.open(encoding="utf-8") as f:
                for line in f:
                    text = line.strip()
                    if not text:
                        continue
                    rec = json.loads(text)
                    meta = rec.get("metadata") or {}
                    tname = str(
                        meta.get("harbor_task_id") or rec.get("task_id") or jf.stem
                    )
                    by_task[tname].append(rec)
                    all_rows.append(rec)
        if not all_rows:
            continue

        max_k = max(len(rs) for rs in by_task.values())
        repeat_means: list[float] = []
        for k in range(max_k):
            vals = []
            for _, rs in sorted(by_task.items()):
                if k < len(rs):
                    hrew = (rs[k].get("metadata") or {}).get("harbor_rewards") or {}
                    ap = float(hrew.get("all_passed", rs[k].get("reward", 0.0)))
                    vals.append(1.0 if ap >= 1.0 - 1e-6 else 0.0)
            if vals:
                repeat_means.append(sum(vals) / len(vals))

        mean_pass1 = sum(repeat_means) / len(repeat_means) if repeat_means else 0.0
        if len(repeat_means) > 1:
            var = sum((x - mean_pass1) ** 2 for x in repeat_means) / (
                len(repeat_means) - 1
            )
            se_pass1 = math.sqrt(var / len(repeat_means))
        else:
            se_pass1 = 0.0

        pass_ratios = [
            float(
                ((r.get("metadata") or {}).get("harbor_rewards") or {}).get(
                    "pass_ratio", r.get("reward", 0.0)
                )
            )
            for r in all_rows
        ]
        turns = [
            sum(
                1
                for s in (r.get("segments") or [])
                if isinstance(s, dict) and s.get("role") == "gen"
            )
            for r in all_rows
        ]
        per_task = {
            tname: (
                f"{sum(1 for r in rs if float(((r.get('metadata') or {}).get('harbor_rewards') or {}).get('all_passed', r.get('reward', 0.0))) >= 1.0 - 1e-6)}/{len(rs)}"
            )
            for tname, rs in sorted(by_task.items())
        }
        checkpoints.append(
            {
                "update": v,
                "n_tasks": len(by_task),
                "n_rollouts": len(all_rows),
                "repeat_pass1": [round(x, 6) for x in repeat_means],
                "mean_pass1": round(mean_pass1, 6),
                "se_pass1": round(se_pass1, 6),
                "mean_pass_ratio": round(sum(pass_ratios) / len(pass_ratios), 6),
                "mean_turns": round(sum(turns) / len(turns), 2) if turns else 1.0,
                "per_task": per_task,
            }
        )
    return checkpoints


def audit_rollouts(
    records: list[dict[str, Any]],
    *,
    expected_min_versions: int = 1,
    main_log_metrics: list[dict[str, float]] | None = None,
    eval_checkpoints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate rollout integrity, aggregate per-version stats, and detect RL collapse."""
    if not records:
        return {
            "passed": False,
            "errors": ["No rollout records found."],
            "collapse_warnings": [],
            "total_records": 0,
            "versions": [],
            "per_version": [],
        }

    errors: list[str] = []
    by_version: dict[int, list[dict[str, Any]]] = defaultdict(list)

    non_finite_rewards = 0
    zero_completion_rows = 0
    invalid_seqlen_rows = 0

    for rec in records:
        v = int(rec.get("_version_dir", rec.get("tail_version", -1)))
        by_version[v].append(rec)

        reward = rec.get("reward")
        if (
            reward is None
            or not isinstance(reward, (int, float))
            or not math.isfinite(float(reward))
        ):
            non_finite_rewards += 1

        seqlen = int(rec.get("seqlen") or 0)
        prompt_len = int(rec.get("prompt_len") or 0)
        completion = rec.get("completion")
        if seqlen <= prompt_len:
            invalid_seqlen_rows += 1
        if not completion:
            zero_completion_rows += 1

    if non_finite_rewards > 0:
        errors.append(
            f"Found {non_finite_rewards} rollout rows with missing/non-finite reward."
        )
    if invalid_seqlen_rows > 0:
        errors.append(
            f"Found {invalid_seqlen_rows} rollout rows with seqlen <= prompt_len (no trainable tokens)."
        )
    if zero_completion_rows > 0:
        errors.append(
            f"Found {zero_completion_rows} rollout rows with empty completion text."
        )

    sorted_versions = sorted(by_version.keys())
    if len(sorted_versions) < expected_min_versions:
        errors.append(
            f"Expected at least {expected_min_versions} policy versions, observed "
            f"{len(sorted_versions)} ({sorted_versions})."
        )

    per_version: list[dict[str, Any]] = []
    for idx, v in enumerate(sorted_versions):
        rows = by_version[v]
        valid_rewards = [
            float(r["reward"])
            for r in rows
            if isinstance(r.get("reward"), (int, float))
            and math.isfinite(float(r["reward"]))
        ]
        prompt_lens = [int(r.get("prompt_len") or 0) for r in rows]
        comp_lens = [
            max(0, int(r.get("seqlen") or 0) - int(r.get("prompt_len") or 0))
            for r in rows
        ]
        turns: list[int] = []
        repetitive_rows = 0
        malformed_tool_rows = 0
        for r in rows:
            segs = r.get("segments")
            if isinstance(segs, list):
                gen_segs = sum(
                    1 for s in segs if isinstance(s, dict) and s.get("role") == "gen"
                )
                if gen_segs > 0:
                    turns.append(gen_segs)
            gen_texts = _extract_gen_texts(r)
            if any(_is_repetitive_generation(t) for t in gen_texts):
                repetitive_rows += 1
            if _has_malformed_tool_call(gen_texts):
                malformed_tool_rows += 1

        mean_reward = sum(valid_rewards) / len(valid_rewards) if valid_rewards else 0.0
        pass_ratio_vals = [
            float(hrew["pass_ratio"])
            for r in rows
            for hrew in [(r.get("metadata") or {}).get("harbor_rewards") or {}]
            if "pass_ratio" in hrew and math.isfinite(float(hrew["pass_ratio"]))
        ]
        mean_pass_ratio = (
            sum(pass_ratio_vals) / len(pass_ratio_vals)
            if pass_ratio_vals
            else mean_reward
        )
        full_pass_flags = [
            1.0
            if float(
                ((r.get("metadata") or {}).get("harbor_rewards") or {}).get(
                    "all_passed", r["reward"]
                )
            )
            >= 1.0 - 1e-6
            else 0.0
            for r in rows
            if isinstance(r.get("reward"), (int, float))
            and math.isfinite(float(r["reward"]))
        ]
        full_pass_rate = (
            sum(full_pass_flags) / len(full_pass_flags) if full_pass_flags else 0.0
        )
        row_entry: dict[str, Any] = {
            "version": v,
            "num_records": len(rows),
            "unique_task_ids": len({r.get("task_id") for r in rows}),
            "mean_reward": round(mean_reward, 6),
            "mean_pass_ratio": round(mean_pass_ratio, 6),
            "full_pass_rate": round(full_pass_rate, 6),
            "mean_prompt_len": round(sum(prompt_lens) / len(prompt_lens), 2),
            "mean_completion_len": round(sum(comp_lens) / len(comp_lens), 2),
            "mean_turns": round(sum(turns) / len(turns), 2) if turns else 1.0,
            "repetition_rate": round(repetitive_rows / len(rows), 4),
            "malformed_tool_call_rate": round(malformed_tool_rows / len(rows), 4),
        }
        if main_log_metrics and idx < len(main_log_metrics):
            step_m = main_log_metrics[idx]
            for key in (
                "entropy_avg",
                "kl_div_dual_avg",
                "behave_imp_weight_avg",
                "grad_norm",
                "clip_ratio_avg",
                "rs_filtered_fraction",
            ):
                if key in step_m:
                    row_entry[key] = round(step_m[key], 6)
        per_version.append(row_entry)

    collapse_warnings = detect_collapse_warnings(per_version)
    result: dict[str, Any] = {
        "passed": len(errors) == 0,
        "errors": errors,
        "collapse_warnings": collapse_warnings,
        "total_records": len(records),
        "versions": sorted_versions,
        "non_finite_rewards": non_finite_rewards,
        "invalid_seqlen_rows": invalid_seqlen_rows,
        "zero_completion_rows": zero_completion_rows,
        "per_version": per_version,
    }
    if eval_checkpoints:
        result["eval_checkpoints"] = eval_checkpoints
    return result


def write_audit_outputs(
    summary: dict[str, Any],
    output_dir: str | Path,
    *,
    plot_curve: bool = True,
) -> dict[str, str]:
    """Write JSON summary, per-step CSV, and optional reward curve PNG."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    json_path = out / "rollout_audit_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    written["summary_json"] = str(json_path)

    csv_path = out / "per_step_metrics.csv"
    rows = summary.get("per_version") or []
    fieldnames = [
        "version",
        "num_records",
        "unique_task_ids",
        "mean_reward",
        "mean_pass_ratio",
        "full_pass_rate",
        "mean_prompt_len",
        "mean_completion_len",
        "mean_turns",
        "repetition_rate",
        "malformed_tool_call_rate",
        "entropy_avg",
        "kl_div_dual_avg",
        "behave_imp_weight_avg",
        "grad_norm",
        "clip_ratio_avg",
        "rs_filtered_fraction",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    written["metrics_csv"] = str(csv_path)

    eval_ckpts = summary.get("eval_checkpoints") or []
    if eval_ckpts:
        eval_csv = out / "eval_metrics.csv"
        eval_fields = [
            "update",
            "n_tasks",
            "n_rollouts",
            "mean_pass1",
            "se_pass1",
            "mean_pass_ratio",
            "mean_turns",
        ]
        with eval_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=eval_fields)
            writer.writeheader()
            for ck in eval_ckpts:
                writer.writerow({k: ck.get(k, "") for k in eval_fields})
        written["eval_metrics_csv"] = str(eval_csv)

    if plot_curve and rows:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            xs = [r["version"] for r in rows]
            ys = [r.get("mean_pass_ratio", r["mean_reward"]) for r in rows]
            passes = [r["full_pass_rate"] for r in rows]
            turns = [float(r.get("mean_turns") or 1.0) for r in rows]
            degen = [
                max(
                    float(r.get("repetition_rate") or 0.0),
                    float(r.get("malformed_tool_call_rate") or 0.0),
                )
                for r in rows
            ]
            collapse_versions = {
                int(w["version"])
                for w in (summary.get("collapse_warnings") or [])
                if "version" in w
            }
            upper_y = max(
                1.08, max(max(ys, default=0.0), max(passes, default=0.0)) * 1.15
            )

            if eval_ckpts:
                fig, (ax0, ax1, ax2) = plt.subplots(
                    3,
                    1,
                    figsize=(9.5, 9.4),
                    sharex=True,
                    gridspec_kw={"height_ratios": [1.25, 1.15, 0.95]},
                )
                ex = [c["update"] for c in eval_ckpts]
                ep1 = [c["mean_pass1"] for c in eval_ckpts]
                ese = [c["se_pass1"] for c in eval_ckpts]
                epr = [c["mean_pass_ratio"] for c in eval_ckpts]
                ax0.errorbar(
                    ex,
                    ep1,
                    yerr=ese,
                    marker="o",
                    capsize=4,
                    linewidth=2.2,
                    color="tab:blue",
                    label="Held-out pass@1 (± SE across 3 repeats)",
                )
                ax0.plot(
                    ex,
                    epr,
                    marker="D",
                    linestyle="--",
                    linewidth=1.8,
                    color="tab:orange",
                    label="Held-out mean pass_ratio",
                )
                for x_val, y_val, se_val in zip(ex, ep1, ese):
                    ax0.annotate(
                        f"{y_val * 100:.1f}%",
                        (x_val, max(0.04, y_val - se_val - 0.065)),
                        ha="center",
                        fontsize=8.5,
                        color="tab:blue",
                        fontweight="bold",
                    )
                ax0.set_ylabel("Held-Out Eval Score")
                ax0.set_ylim(0.0, 1.08)
                ax0.set_title(
                    "AReaL + Harbor Dr. GRPO: Fixed Held-Out Core Eval & Training Audit"
                )
                ax0.grid(True, alpha=0.3)
                ax0.legend(loc="upper right")
            else:
                fig, (ax1, ax2) = plt.subplots(
                    2,
                    1,
                    figsize=(8.5, 6.8),
                    sharex=True,
                    gridspec_kw={"height_ratios": [1.3, 1.0]},
                )

            ax1.plot(
                xs,
                ys,
                marker="o",
                label="Train mean pass_ratio (dense test pass fraction)",
                linewidth=1.9,
            )
            ax1.plot(
                xs,
                passes,
                marker="s",
                linestyle="--",
                label="Train full-pass solve rate (all_passed = 1.0)",
                linewidth=1.6,
            )
            for cv in sorted(collapse_versions):
                ax1.axvspan(cv - 0.35, cv + 0.35, color="red", alpha=0.12)
                ax2.axvspan(cv - 0.35, cv + 0.35, color="red", alpha=0.12)
            ax1.set_ylabel("Train Reward / Pass Rate")
            ax1.set_ylim(0.0, upper_y)
            if not eval_ckpts:
                ax1.set_title("AReaL + Harbor Terminal-Bench Training Mini-Batch Audit")
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc="upper right")

            l1 = ax2.plot(
                xs,
                turns,
                marker="^",
                color="tab:green",
                linewidth=1.8,
                label="Mean turns / episode",
            )
            ax2.set_xlabel("Policy Version / RL Update")
            ax2.set_ylabel("Mean Turns", color="tab:green")
            ax2.set_ylim(0.0, max(21.0, max(turns, default=1.0) * 1.45))
            ax2.grid(True, alpha=0.3)

            ax2_r = ax2.twinx()
            l2 = ax2_r.plot(
                xs,
                degen,
                marker="x",
                linestyle=":",
                color="tab:red",
                linewidth=1.8,
                label="Malformed / repetitive rollout rate",
            )
            ax2_r.set_ylabel("Degenerate Rate", color="tab:red")
            ax2_r.set_ylim(0.0, 1.15)

            lines = l1 + l2
            labels = [line.get_label() for line in lines]
            ax2.legend(lines, labels, loc="upper right")

            fig.tight_layout()

            png_path = out / "harbor_tbench_reward.png"
            fig.savefig(png_path, dpi=150)
            plt.close(fig)
            written["reward_png"] = str(png_path)
        except ImportError:
            pass

    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout-dir",
        required=True,
        help="Path to AReaL rollout dump dir (<fileroot>/<exp>/<trial>/rollout).",
    )
    parser.add_argument(
        "--trials-dir",
        default="",
        help="Optional path to retained Harbor trials directory (harbor_trials/).",
    )
    parser.add_argument(
        "--output-dir",
        default="rollout_audit_out",
        help="Directory where summary JSON, CSV, and reward PNG are written.",
    )
    parser.add_argument(
        "--expected-min-versions",
        type=int,
        default=1,
        help="Minimum number of policy versions required for pass status.",
    )
    parser.add_argument(
        "--eval-rollout-dir",
        default="",
        help="Optional path to AReaL eval-rollout dump dir for held-out pass@1 +/- SE.",
    )
    parser.add_argument(
        "--main-log",
        default="",
        help="Optional path to AReaL main.log for entropy/KL/grad_norm collapse checks.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib PNG generation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    records = load_rollout_records(args.rollout_dir)
    main_log_metrics = (
        parse_main_log_step_metrics(args.main_log) if args.main_log else None
    )
    eval_checkpoints = (
        summarize_eval_rollouts(args.eval_rollout_dir)
        if args.eval_rollout_dir
        else None
    )
    summary = audit_rollouts(
        records,
        expected_min_versions=args.expected_min_versions,
        main_log_metrics=main_log_metrics,
        eval_checkpoints=eval_checkpoints,
    )
    if args.trials_dir:
        trial_rewards = load_harbor_trial_rewards(args.trials_dir)
        summary["harbor_trial_reward_files"] = len(trial_rewards)

    written = write_audit_outputs(summary, args.output_dir, plot_curve=not args.no_plot)
    for warn in summary.get("collapse_warnings") or []:
        sys.stderr.write(f"[RL COLLAPSE WARNING] [{warn['code']}] {warn['message']}\n")
    sys.stdout.write(
        json.dumps({"summary": summary, "written": written}, indent=2) + "\n"
    )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
