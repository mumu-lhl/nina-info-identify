"""Dataset preparation: fetch, parse, deduplicate, resolve conflicts, and split."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nina.datasets.fetch import fetch_dataset
from nina.datasets.parsers import parse_dataset
from nina.datasets.registry import get_dataset_spec
from nina.text import dedup_key
from nina.types import DatasetRecord, TaskConfig


@dataclass(slots=True)
class PreparedSummary:
    task: str
    datasets: list[str]
    raw_counts_by_source: dict[str, int]
    raw_total: int
    dropped_duplicates: int
    dropped_conflicts: int
    kept_total: int
    split_counts: dict[str, int]
    label_counts: dict[str, int]
    language_counts: dict[str, int]
    source_label_counts: dict[str, dict[str, int]]
    file_hashes: dict[str, list[dict[str, Any]]]
    data_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "datasets": self.datasets,
            "raw_counts_by_source": self.raw_counts_by_source,
            "raw_total": self.raw_total,
            "dropped_duplicates": self.dropped_duplicates,
            "dropped_conflicts": self.dropped_conflicts,
            "kept_total": self.kept_total,
            "split_counts": self.split_counts,
            "label_counts": self.label_counts,
            "language_counts": self.language_counts,
            "source_label_counts": self.source_label_counts,
            "file_hashes": self.file_hashes,
            "data_fingerprint": self.data_fingerprint,
        }


def deduplicate_records(
    records: list[DatasetRecord],
) -> tuple[list[DatasetRecord], int, int]:
    """Deduplicate by normalized compact key; drop keys whose labels conflict.

    Returns (kept_records, dropped_duplicates, dropped_conflicts).
    """
    first_seen: dict[str, DatasetRecord] = {}
    conflicted: set[str] = set()
    dup_count = 0

    for rec in records:
        key = dedup_key(rec.text)
        if not key:
            continue
        if key in conflicted:
            dup_count += 1
            continue
        prev = first_seen.get(key)
        if prev is None:
            first_seen[key] = rec
        elif prev.label != rec.label:
            conflicted.add(key)
            del first_seen[key]
        else:
            dup_count += 1

    kept = list(first_seen.values())
    return kept, dup_count, len(conflicted)


def stratified_split(
    records: list[DatasetRecord],
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[DatasetRecord]]:
    """Split records proportionally within each (source, label) stratum."""
    if not (0 < val_ratio < 0.5 and 0 < test_ratio < 0.5 and val_ratio + test_ratio < 0.9):
        raise ValueError("Invalid val_ratio / test_ratio combination")

    buckets: dict[tuple[str, str], list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        buckets[(rec.source, rec.label)].append(rec)

    rng = random.Random(seed)
    splits: dict[str, list[DatasetRecord]] = {"train": [], "val": [], "test": []}

    for key in sorted(buckets):
        items = list(buckets[key])
        rng.shuffle(items)
        n = len(items)
        if n < 5:
            splits["train"].extend(items)
            continue
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        if n_test + n_val >= n:
            splits["train"].extend(items)
            continue
        splits["test"].extend(items[:n_test])
        splits["val"].extend(items[n_test : n_test + n_val])
        splits["train"].extend(items[n_test + n_val :])

    for split_records in splits.values():
        rng.shuffle(split_records)
    return splits


def write_jsonl(path: Path, records: list[DatasetRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(DatasetRecord.from_dict(json.loads(line)))
    return records


def load_splits(processed_dir: Path) -> dict[str, list[DatasetRecord]]:
    return {
        split: load_jsonl(processed_dir / f"{split}.jsonl") for split in ("train", "val", "test")
    }


def _compute_fingerprint(kept: list[DatasetRecord]) -> str:
    h = hashlib.sha256()
    for rec in sorted(kept, key=lambda r: r.id):
        h.update(rec.id.encode("utf-8"))
        h.update(b":")
        h.update(rec.label.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def cap_per_source_label(
    records: list[DatasetRecord],
    max_per_source_label: int,
    *,
    seed: int = 42,
) -> tuple[list[DatasetRecord], int]:
    """Deterministically downsample oversized (source, label) strata."""
    if max_per_source_label <= 0:
        return records, 0
    buckets: dict[tuple[str, str], list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        buckets[(rec.source, rec.label)].append(rec)
    rng = random.Random(seed)
    kept: list[DatasetRecord] = []
    dropped = 0
    for key in sorted(buckets):
        items = list(buckets[key])
        if len(items) > max_per_source_label:
            rng.shuffle(items)
            dropped += len(items) - max_per_source_label
            items = items[:max_per_source_label]
        kept.extend(items)
    return kept, dropped


def prepare_task_datasets(
    task: TaskConfig,
    *,
    dataset_names: tuple[str, ...] | None = None,
    raw_root: Path = Path("data/raw"),
    processed_root: Path = Path("data/processed"),
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_per_source_label: int = 0,
    seed: int = 42,
    force_download: bool = False,
    log: Any = print,
) -> PreparedSummary:
    """Download, parse, deduplicate, split, and save processed JSONL datasets."""
    names = list(dataset_names or task.default_datasets)
    all_records: list[DatasetRecord] = []
    raw_counts: dict[str, int] = {}
    file_hashes: dict[str, list[dict[str, Any]]] = {}

    for name in names:
        spec = get_dataset_spec(name)
        log(f"[fetch] {name} ({spec.domain}/{spec.language_hint}) ...")
        fetched = fetch_dataset(spec, raw_root, force=force_download)
        file_hashes[name] = [
            {
                "filename": f.filename,
                "size_bytes": f.size_bytes,
                "sha256": f.sha256,
                "cached": f.cached,
            }
            for f in fetched
        ]
        for f in fetched:
            mb = f.size_bytes / (1024 * 1024)
            tag = "cached" if f.cached else "downloaded"
            log(f"  - {f.filename}: {mb:.2f} MiB ({tag})")

        count = 0
        for rec in parse_dataset(spec, raw_root):
            if rec.label not in task.labels:
                continue
            all_records.append(rec)
            count += 1
        raw_counts[name] = count
        log(f"  -> parsed {count:,} valid records")

    kept, dropped_dups, dropped_conflicts = deduplicate_records(all_records)
    kept, dropped_cap = cap_per_source_label(kept, max_per_source_label, seed=seed)
    log(
        f"[dedup] raw={len(all_records):,} kept={len(kept):,} "
        f"duplicates={dropped_dups:,} label_conflicts={dropped_conflicts:,}"
        + (f" capped={dropped_cap:,}" if dropped_cap else "")
    )

    splits = stratified_split(kept, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    out_dir = processed_root / task.name
    for split_name, split_records in splits.items():
        write_jsonl(out_dir / f"{split_name}.jsonl", split_records)

    label_counts = dict(sorted(Counter(r.label for r in kept).items()))
    language_counts = dict(sorted(Counter(r.language for r in kept).items()))
    source_label_counts: dict[str, dict[str, int]] = {}
    for name in names:
        source_label_counts[name] = dict(
            sorted(Counter(r.label for r in kept if r.source == name).items())
        )

    summary = PreparedSummary(
        task=task.name,
        datasets=names,
        raw_counts_by_source=raw_counts,
        raw_total=len(all_records),
        dropped_duplicates=dropped_dups,
        dropped_conflicts=dropped_conflicts,
        kept_total=len(kept),
        split_counts={k: len(v) for k, v in splits.items()},
        label_counts=label_counts,
        language_counts=language_counts,
        source_label_counts=source_label_counts,
        file_hashes=file_hashes,
        data_fingerprint=_compute_fingerprint(kept),
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
