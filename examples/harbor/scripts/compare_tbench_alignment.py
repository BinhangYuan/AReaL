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
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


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


def audit_rollouts(
    records: list[dict[str, Any]],
    *,
    expected_min_versions: int = 1,
) -> dict[str, Any]:
    """Validate rollout integrity and aggregate per-version training statistics."""
    if not records:
        return {
            "passed": False,
            "errors": ["No rollout records found."],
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
    for v in sorted_versions:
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
        for r in rows:
            segs = r.get("segments")
            if isinstance(segs, list):
                gen_segs = sum(
                    1 for s in segs if isinstance(s, dict) and s.get("role") == "gen"
                )
                if gen_segs > 0:
                    turns.append(gen_segs)

        mean_reward = sum(valid_rewards) / len(valid_rewards) if valid_rewards else 0.0
        full_pass_rate = (
            sum(1 for x in valid_rewards if x >= 1.0) / len(valid_rewards)
            if valid_rewards
            else 0.0
        )
        per_version.append(
            {
                "version": v,
                "num_records": len(rows),
                "unique_task_ids": len({r.get("task_id") for r in rows}),
                "mean_reward": round(mean_reward, 6),
                "full_pass_rate": round(full_pass_rate, 6),
                "mean_prompt_len": round(sum(prompt_lens) / len(prompt_lens), 2),
                "mean_completion_len": round(sum(comp_lens) / len(comp_lens), 2),
                "mean_turns": round(sum(turns) / len(turns), 2) if turns else 1.0,
            }
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "total_records": len(records),
        "versions": sorted_versions,
        "non_finite_rewards": non_finite_rewards,
        "invalid_seqlen_rows": invalid_seqlen_rows,
        "zero_completion_rows": zero_completion_rows,
        "per_version": per_version,
    }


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
        "full_pass_rate",
        "mean_prompt_len",
        "mean_completion_len",
        "mean_turns",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    written["metrics_csv"] = str(csv_path)

    if plot_curve and rows:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            xs = [r["version"] for r in rows]
            ys = [r["mean_reward"] for r in rows]
            passes = [r["full_pass_rate"] for r in rows]
            upper_y = max(
                1.05, max(max(ys, default=0.0), max(passes, default=0.0)) * 1.1
            )

            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(
                xs,
                ys,
                marker="o",
                label="mean row reward (discounted if turn_discount < 1)",
                linewidth=2,
            )
            ax.plot(
                xs,
                passes,
                marker="s",
                linestyle="--",
                label="fraction with row reward >= 1.0",
            )
            ax.set_xlabel("Policy Version / Step")
            ax.set_ylabel("Row Reward")
            ax.set_ylim(0.0, upper_y)
            ax.set_title("AReaL + Harbor Terminal-Bench Rollout Reward")
            ax.grid(True, alpha=0.3)
            ax.legend()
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
        "--no-plot",
        action="store_true",
        help="Skip matplotlib PNG generation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    records = load_rollout_records(args.rollout_dir)
    summary = audit_rollouts(records, expected_min_versions=args.expected_min_versions)
    if args.trials_dir:
        trial_rewards = load_harbor_trial_rewards(args.trials_dir)
        summary["harbor_trial_reward_files"] = len(trial_rewards)

    written = write_audit_outputs(summary, args.output_dir, plot_curve=not args.no_plot)
    sys.stdout.write(
        json.dumps({"summary": summary, "written": written}, indent=2) + "\n"
    )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
