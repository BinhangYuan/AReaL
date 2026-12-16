# SPDX-License-Identifier: Apache-2.0
"""Harbor task discovery, registry download, HF Dataset conversion, and pre-building."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging as stdlib_logging
import os
import random
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datasets import Dataset

try:
    from areal.utils import logging as areal_logging

    logger = areal_logging.getLogger("HarborDataset")
except Exception:
    logger = stdlib_logging.getLogger("HarborDataset")


def _parse_task_toml(task_dir: Path, *, dataset_name: str) -> dict[str, Any]:
    """Read metadata from a Harbor task directory's ``task.toml``."""
    task_toml_path = task_dir / "task.toml"
    raw: dict[str, Any] = {}
    if task_toml_path.is_file():
        with task_toml_path.open("rb") as f:
            raw = tomllib.load(f)

    task_section = raw.get("task") if isinstance(raw.get("task"), dict) else {}
    metadata_section = (
        raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    )
    steps = raw.get("steps")

    task_name = str(task_section.get("name") or task_dir.name)
    difficulty = metadata_section.get("difficulty")
    category = metadata_section.get("category")

    return {
        "task_id": task_name,
        "source_task_id": task_name,
        "task_dir_name": task_dir.name,
        "task_path": str(task_dir.resolve()),
        "dataset_name": dataset_name,
        "difficulty": str(difficulty) if difficulty is not None else "",
        "category": str(category) if category is not None else "",
        "has_steps": bool(isinstance(steps, list) and len(steps) > 0),
    }


def discover_local_tasks(root: str | Path) -> list[dict[str, Any]]:
    """Discover Harbor tasks from a single task directory or a directory tree.

    Any directory containing a ``task.toml`` file is treated as a Harbor task.
    If ``root`` itself contains ``task.toml``, it is returned as a single-task
    list without recursing further.
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Harbor task path does not exist: {root_path}")
    if not root_path.is_dir():
        raise ValueError(f"Harbor task path must be a directory: {root_path}")

    dataset_name = root_path.name
    if (root_path / "task.toml").is_file():
        return [_parse_task_toml(root_path, dataset_name=dataset_name)]

    task_dirs = sorted(
        {p.parent for p in root_path.rglob("task.toml") if p.is_file()},
        key=lambda p: p.relative_to(root_path).as_posix(),
    )
    if not task_dirs:
        raise ValueError(
            f"No Harbor tasks (task.toml) discovered under directory: {root_path}"
        )

    records = [
        _parse_task_toml(task_dir, dataset_name=dataset_name) for task_dir in task_dirs
    ]
    logger.info("Discovered %d local Harbor tasks from %s", len(records), root_path)
    return records


async def download_registry_tasks(
    dataset_spec: str,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Download a Harbor registry dataset (e.g. ``terminal-bench@2.0``)."""
    from harbor.registry.client import RegistryClientFactory

    client = RegistryClientFactory.create()
    download_kwargs: dict[str, Any] = {}
    if cache_dir:
        output_dir = Path(cache_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        download_kwargs["output_dir"] = output_dir

    # Support both Harbor's async download_dataset(name, ...) and older sync signatures.
    sig = inspect.signature(client.download_dataset)
    if "output_dir" not in sig.parameters:
        download_kwargs.pop("output_dir", None)

    result = client.download_dataset(dataset_spec, **download_kwargs)
    items = await result if inspect.isawaitable(result) else result

    records: list[dict[str, Any]] = []
    for item in items:
        downloaded_path = Path(item.downloaded_path).expanduser().resolve()
        record = _parse_task_toml(downloaded_path, dataset_name=dataset_spec)
        item_id = getattr(item, "id", None)
        item_name = getattr(item_id, "name", None)
        if item_name:
            record["task_id"] = str(item_name)
        records.append(record)

    if not records:
        raise ValueError(f"Harbor registry dataset {dataset_spec!r} returned 0 tasks.")

    logger.info("Downloaded %d Harbor tasks for dataset %s", len(records), dataset_spec)
    return records


def _read_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    """Read manifest rows in exact file order from ``.parquet``, ``.jsonl``, or ``.json``."""
    suffix = manifest_path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with manifest_path.open(encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if text:
                    rows.append(json.loads(text))
        return rows
    if suffix == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(
                f"JSON manifest must contain a list of records: {manifest_path}"
            )
        return payload
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            return pq.read_table(manifest_path).to_pylist()
        except ImportError:
            from datasets import load_dataset

            ds = load_dataset(
                path="parquet", split="train", data_files=[str(manifest_path)]
            )
            return [dict(row) for row in ds]
    raise ValueError(
        f"Unsupported manifest extension {suffix!r} for {manifest_path}. "
        "Expected .parquet, .jsonl, or .json."
    )


def load_manifest_ordered_tasks(
    manifest_path: str | Path,
    tasks_root: str | Path,
    *,
    task_column: str = "task_name",
) -> list[dict[str, Any]]:
    """Load Harbor task records in the exact row order of an external manifest.

    Preserving exact row order and dataset length aligns the dataset indexing
    used by PyTorch's ``DistributedSampler`` (via AReaL's ``create_dataloader``)
    with the reference ``examples/terminal_bench`` pipeline when run with
    matching seed, batch size, and parallelism settings.
    """
    manifest = Path(manifest_path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {manifest}")

    discovered = discover_local_tasks(tasks_root)
    by_dir_name = {r["task_dir_name"]: r for r in discovered}
    by_task_id = {r["task_id"]: r for r in discovered}
    root_path = Path(tasks_root).expanduser().resolve()

    rows = _read_manifest_rows(manifest)
    if not rows:
        raise ValueError(f"Manifest {manifest} contains 0 rows.")

    ordered: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if task_column not in row or not row[task_column]:
            raise KeyError(
                f"Manifest row {idx} in {manifest} is missing column {task_column!r}."
            )
        key = str(row[task_column])
        base = by_dir_name.get(key) or by_task_id.get(key)
        if base is None:
            candidate = root_path / key
            if (candidate / "task.toml").is_file():
                base = _parse_task_toml(candidate, dataset_name=root_path.name)
            else:
                raise FileNotFoundError(
                    f"Manifest task {key!r} (row {idx}) not found under Harbor "
                    f"task directory {root_path}."
                )

        record = dict(base)
        # Preserve canonical source identity before a manifest alias overwrites task_id.
        record["source_task_id"] = str(
            base.get("source_task_id")
            or base.get("task_id")
            or base.get("task_dir_name")
            or key
        )
        record["task_id"] = key
        record["manifest_index"] = idx
        if row.get("parser_name"):
            record["parser_name"] = str(row["parser_name"])
        ordered.append(record)

    logger.info(
        "Loaded %d manifest-ordered Harbor tasks from %s (manifest=%s)",
        len(ordered),
        root_path,
        manifest.name,
    )
    return ordered


def load_harbor_task_records(
    source: str,
    *,
    source_type: str = "auto",
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Load Harbor task records from a local directory or Harbor registry."""
    if not source:
        raise ValueError("Harbor dataset_source must not be empty.")

    resolved_type = source_type
    if resolved_type == "auto":
        if Path(source).expanduser().exists():
            resolved_type = "local"
        elif "@" in source:
            resolved_type = "registry"
        else:
            raise FileNotFoundError(
                f"Local Harbor task path does not exist: {Path(source).expanduser()}. "
                "Provide an existing local directory, a Harbor registry spec containing "
                "'@' (e.g. 'terminal-bench@2.0'), or set source_type='registry'."
            )

    if resolved_type == "local":
        return discover_local_tasks(source)
    if resolved_type == "registry":
        return asyncio.run(download_registry_tasks(source, cache_dir=cache_dir or None))
    raise ValueError(
        f"Unsupported source_type: {source_type!r}. Expected 'auto', 'local', or 'registry'."
    )


def _record_identity_keys(
    record: dict[str, Any],
) -> tuple[str | None, set[str]]:
    """Return ``(resolved_task_path, stable_task_ids)`` for overlap/grouping checks."""
    raw_path = record.get("task_path")
    resolved_path: str | None = None
    if raw_path:
        resolved_path = str(Path(str(raw_path)).expanduser().resolve())

    stable_ids: set[str] = set()
    for field_name in ("source_task_id", "task_dir_name", "task_id"):
        val = record.get(field_name)
        if val is not None and str(val).strip():
            stable_ids.add(str(val).strip())
    return resolved_path, stable_ids


def check_train_eval_overlap(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
) -> None:
    """Reject train/eval leakage by checking resolved paths and task IDs independently."""
    if not train_records or not eval_records:
        return

    train_paths: set[str] = set()
    train_ids: set[str] = set()
    for rec in train_records:
        path_key, id_keys = _record_identity_keys(rec)
        if path_key is not None:
            train_paths.add(path_key)
        train_ids.update(id_keys)

    eval_paths: set[str] = set()
    eval_ids: set[str] = set()
    for rec in eval_records:
        path_key, id_keys = _record_identity_keys(rec)
        if path_key is not None:
            eval_paths.add(path_key)
        eval_ids.update(id_keys)

    overlap_paths = sorted(train_paths & eval_paths)
    overlap_ids = sorted(train_ids & eval_ids)
    if overlap_paths or overlap_ids:
        parts: list[str] = []
        if overlap_ids:
            parts.append(f"overlapping task IDs={overlap_ids[:10]}")
        if overlap_paths:
            parts.append(f"overlapping task paths={overlap_paths[:10]}")
        raise ValueError(
            "Train and evaluation Harbor datasets must be disjoint "
            f"({'; '.join(parts)})."
        )


def split_task_records(
    records: list[dict[str, Any]],
    *,
    val_split_ratio: float,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split task records on canonical task-identity boundaries.

    Records sharing either the same resolved ``task_path`` (e.g. manifest aliases
    pointing to one directory) or any common stable task ID (``source_task_id``,
    ``task_dir_name``, ``task_id`` — e.g. copies under different roots) are placed
    on the same side of the split so no task can straddle train and validation.
    """
    if not records:
        raise ValueError("Cannot split an empty list of Harbor task records.")
    if val_split_ratio <= 0.0 or len(records) < 2:
        return list(records), []

    n = len(records)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_path: dict[str, int] = {}
    seen_id: dict[str, int] = {}
    for idx, rec in enumerate(records):
        path_key, id_keys = _record_identity_keys(rec)
        if path_key is not None:
            if path_key in seen_path:
                _union(idx, seen_path[path_key])
            else:
                seen_path[path_key] = idx
        for tid in id_keys:
            if tid in seen_id:
                _union(idx, seen_id[tid])
            else:
                seen_id[tid] = idx

    grouped: dict[int, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        grouped.setdefault(_find(idx), []).append(rec)

    groups = list(grouped.values())
    if len(groups) < 2:
        return list(records), []

    rng = random.Random(seed)
    rng.shuffle(groups)

    val_group_count = max(1, int(round(len(groups) * val_split_ratio)))
    val_group_count = min(val_group_count, len(groups) - 1)
    val_records = [rec for grp in groups[:val_group_count] for rec in grp]
    train_records = [rec for grp in groups[val_group_count:] for rec in grp]
    return train_records, val_records


def normalize_task_records(
    records: list[dict[str, Any]],
    *,
    min_items: int = 0,
) -> list[dict[str, Any]]:
    """Pad small task lists cyclically and normalize keys across all records."""
    if not records:
        raise ValueError("Cannot build a dataset from 0 Harbor tasks.")

    expanded = [dict(r) for r in records]
    if min_items > 0 and len(expanded) < min_items:
        base = [dict(r) for r in expanded]
        while len(expanded) < min_items:
            expanded.extend(dict(r) for r in base)
        expanded = expanded[:min_items]

    all_keys = sorted(set().union(*(row.keys() for row in expanded)))
    return [{key: row.get(key) for key in all_keys} for row in expanded]


def build_hf_dataset(
    records: list[dict[str, Any]],
    *,
    min_items: int = 0,
) -> Dataset:
    """Convert Harbor task records into a HuggingFace ``Dataset`` for ``PPOTrainer``."""
    from datasets import Dataset

    normalized = normalize_task_records(records, min_items=min_items)
    return Dataset.from_list(normalized)


def _find_compose_file(env_dir: Path) -> Path | None:
    for candidate in (
        "docker-compose.yaml",
        "docker-compose.yml",
        "compose.yaml",
        "compose.yml",
    ):
        path = env_dir / candidate
        if path.is_file():
            return path
    return None


async def _prebuild_single_task(
    record: dict[str, Any],
    *,
    semaphore: asyncio.Semaphore,
    timeout_sec: float,
) -> tuple[str, bool]:
    task_id = str(record["task_id"])
    env_dir = Path(record["task_path"]) / "environment"
    compose_file = _find_compose_file(env_dir)
    dockerfile = env_dir / "Dockerfile"

    env: dict[str, str] | None = None
    if compose_file is not None:
        cmd = ["docker", "compose", "-f", str(compose_file), "build"]
        cwd = str(env_dir)
        sanitized = (
            "".join(
                ch if ch.isalnum() or ch in ("_", "-", ".") else "-"
                for ch in task_id.lower()
            ).strip("-")
            or "task"
        )
        env = dict(os.environ)
        env.setdefault("CONTEXT_DIR", str(env_dir))
        env.setdefault("MAIN_IMAGE_NAME", f"hb__{sanitized}")
        env.setdefault("T_BENCH_TASK_DOCKER_NAME_PREFIX", f"hb__{sanitized}")
        env.setdefault("CPUS", "1")
        env.setdefault("MEMORY", "2048m")
        env.setdefault("TEST_DIR", "/tests")
        env.setdefault("HOST_VERIFIER_LOGS_PATH", "/tmp/harbor_prebuild_verifier")
        env.setdefault("ENV_VERIFIER_LOGS_PATH", "/logs/verifier")
        env.setdefault("HOST_AGENT_LOGS_PATH", "/tmp/harbor_prebuild_agent")
        env.setdefault("ENV_AGENT_LOGS_PATH", "/logs/agent")
    elif dockerfile.is_file():
        # Warm the local Docker build cache so Harbor's per-trial image builds
        # hit cached layers immediately.
        cmd = ["docker", "build", "-f", str(dockerfile), str(env_dir)]
        cwd = str(env_dir)
    else:
        logger.debug(
            "Skipping Docker pre-build for %s (no Dockerfile/compose).", task_id
        )
        return task_id, True

    async with semaphore:
        logger.info("Pre-building Docker environment for Harbor task %s ...", task_id)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            logger.warning(
                "Docker pre-build timed out after %.1fs for task %s",
                timeout_sec,
                task_id,
            )
            return task_id, False

        if proc.returncode != 0:
            err_tail = stderr.decode("utf-8", errors="replace")[-500:]
            logger.warning(
                "Docker pre-build failed (rc=%d) for task %s: %s",
                proc.returncode,
                task_id,
                err_tail,
            )
            return task_id, False

        return task_id, True


async def prebuild_docker_images(
    records: list[dict[str, Any]],
    *,
    concurrency: int = 4,
    timeout_sec: float = 600.0,
) -> dict[str, bool]:
    """Pre-build Docker environments across unique Harbor task paths."""
    unique_records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for record in records:
        task_path = str(record["task_path"])
        if task_path not in seen_paths:
            seen_paths.add(task_path)
            unique_records.append(record)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    pairs = await asyncio.gather(
        *[
            _prebuild_single_task(record, semaphore=semaphore, timeout_sec=timeout_sec)
            for record in unique_records
        ]
    )
    results = dict(pairs)
    succeeded = sum(1 for ok in results.values() if ok)
    logger.info(
        "Docker pre-build finished: %d/%d tasks succeeded", succeeded, len(results)
    )
    return results
