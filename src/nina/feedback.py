"""Manual user-correction feedback store, gray-zone logging, and gated retraining."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from nina.datasets.prepare import load_jsonl, write_jsonl
from nina.eval import binary_metrics
from nina.predict import NinaPredictor, resolve_latest_run
from nina.text import dedup_key, detect_language, normalize_text
from nina.train import train_task
from nina.types import DatasetRecord, TaskConfig


def feedback_path(task_name: str, feedback_root: Path = Path("data/feedback")) -> Path:
    return feedback_root / f"{task_name}.jsonl"


def grayzone_path(task_name: str, feedback_root: Path = Path("data/feedback")) -> Path:
    return feedback_root / f"{task_name}_grayzone.jsonl"


def record_feedback(
    task: TaskConfig,
    *,
    text: str,
    label: str,
    subject: str = "",
    source: str = "user_feedback",
    domain: str = "general",
    note: str = "",
    feedback_root: Path = Path("data/feedback"),
) -> DatasetRecord:
    """Append a user-corrected labeled sample to the task feedback log."""
    norm_label = label.strip().lower()
    if norm_label not in task.labels:
        raise ValueError(f"Invalid label {label!r} for task {task.name!r}. Valid: {task.labels}")
    norm_text = normalize_text(text, subject=subject)
    if not norm_text:
        raise ValueError("Cannot record empty feedback text.")

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    rec = DatasetRecord(
        id=f"fb:{ts}",
        text=norm_text,
        label=norm_label,
        source=source,
        domain=domain,
        language=detect_language(norm_text),
        subject=subject.strip()[:300],
        raw_label=norm_label,
        meta={"note": note, "recorded_at": datetime.now(UTC).isoformat()},
    )
    path = feedback_path(task.name, feedback_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return rec


def log_grayzone_sample(
    task_name: str,
    *,
    text: str,
    subject: str,
    score: float,
    threshold: float,
    label: str,
    feedback_root: Path = Path("data/feedback"),
) -> None:
    """Record an uncertain prediction for optional manual review later."""
    path = grayzone_path(task_name, feedback_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "predicted_label": label,
        "score": round(float(score), 6),
        "threshold": round(float(threshold), 6),
        "subject": subject[:200],
        "text": text[:1000],
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def list_feedback(
    task_name: str,
    *,
    feedback_root: Path = Path("data/feedback"),
) -> list[DatasetRecord]:
    path = feedback_path(task_name, feedback_root)
    if not path.exists():
        return []
    return load_jsonl(path)


def feedback_summary(
    task_name: str,
    *,
    feedback_root: Path = Path("data/feedback"),
) -> dict[str, Any]:
    records = list_feedback(task_name, feedback_root=feedback_root)
    return {
        "total": len(records),
        "by_label": dict(sorted(Counter(r.label for r in records).items())),
        "by_language": dict(sorted(Counter(r.language for r in records).items())),
        "by_source": dict(sorted(Counter(r.source for r in records).items())),
    }


def apply_feedback_with_gate(
    task: TaskConfig,
    *,
    processed_root: Path = Path("data/processed"),
    artifacts_root: Path = Path("artifacts"),
    feedback_root: Path = Path("data/feedback"),
    cache_root: Path = Path("data/cache"),
    vectorizer_kind: str = "zig_tfidf",
    backend: str = "logreg",
    feedback_repeat: int = 3,
    target_precision: float | None = None,
    max_f1_drop: float = 0.005,
    min_precision_floor: float = 0.96,
    log: Any = print,
) -> dict[str, Any]:
    """Merge user corrections into train copy, retrain, and promote only if gate passes.

    User feedback overrides conflicting labels in base train, and is upweighted via
    ``feedback_repeat`` so small batches of manual corrections actually take effect.
    Fixed ``val`` and ``test`` splits remain untouched for honest regression gating.
    """
    fb_records = list_feedback(task.name, feedback_root=feedback_root)
    if not fb_records:
        raise ValueError(f"No feedback records found for task {task.name!r}.")

    base_dir = processed_root / task.name
    base_train = load_jsonl(base_dir / "train.jsonl")
    val_recs = load_jsonl(base_dir / "val.jsonl")
    test_recs = load_jsonl(base_dir / "test.jsonl")

    # Latest user correction wins per dedup key.
    fb_by_key: dict[str, DatasetRecord] = {}
    for rec in fb_records:
        fb_by_key[dedup_key(rec.text)] = rec

    merged_train: list[DatasetRecord] = [
        r for r in base_train if dedup_key(r.text) not in fb_by_key
    ]
    repeats = max(1, feedback_repeat)
    for rec in fb_by_key.values():
        merged_train.append(rec)
        for rep in range(1, repeats):
            merged_train.append(
                DatasetRecord(
                    id=f"{rec.id}:rep{rep}",
                    text=rec.text,
                    label=rec.label,
                    source=rec.source,
                    domain=rec.domain,
                    language=rec.language,
                    subject=rec.subject,
                    raw_label=rec.raw_label,
                    meta=rec.meta,
                )
            )

    # Evaluate current latest model on fixed test split before retraining.
    prev_run_dir = resolve_latest_run(task.name, artifacts_root)
    prev_pred = NinaPredictor.from_run(prev_run_dir)
    y_test = np.array(
        [1 if r.label == task.positive_label else 0 for r in test_recs],
        dtype=np.int32,
    )
    prev_scores = np.array(
        prev_pred.backend.predict_positive_scores([r.text for r in test_recs]),
        dtype=np.float64,
    )
    prev_metrics = binary_metrics(y_test, prev_scores, threshold=prev_pred.default_threshold)

    # Stage merged dataset cleanly under data/processed/<task>_fb_stage.
    stage_root = processed_root / "_feedback_stage"
    stage_dir = stage_root / task.name
    write_jsonl(stage_dir / "train.jsonl", merged_train)
    write_jsonl(stage_dir / "val.jsonl", val_recs)
    write_jsonl(stage_dir / "test.jsonl", test_recs)
    summary_path = base_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["feedback_applied"] = len(fb_by_key)
        summary["data_fingerprint"] = (
            f"{summary.get('data_fingerprint', 'base')}_fb{len(fb_by_key)}"
        )
        (stage_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    # Temporarily capture current latest pointer so we only promote if gate passes.
    latest_file = artifacts_root / task.name / "latest.json"
    prev_latest_text = latest_file.read_text(encoding="utf-8")

    cand_run_dir = train_task(
        task,
        processed_root=stage_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        use_cache=False,
        backends=(backend,),
        vectorizer_kind=vectorizer_kind,
        target_precision=target_precision,
        log=log,
    )
    cand_pred = NinaPredictor.from_run(cand_run_dir)
    cand_scores = np.array(
        cand_pred.backend.predict_positive_scores([r.text for r in test_recs]),
        dtype=np.float64,
    )
    cand_metrics = binary_metrics(y_test, cand_scores, threshold=cand_pred.default_threshold)

    # Check how many unique user feedback samples the candidate gets right.
    fb_items = list(fb_by_key.values())
    fb_scores = cand_pred.backend.predict_positive_scores([r.text for r in fb_items])
    fb_hits = sum(
        1
        for r, s in zip(fb_items, fb_scores, strict=True)
        if (
            cand_pred.positive_label
            if s >= cand_pred.default_threshold
            else cand_pred.negative_label
        )
        == r.label
    )

    f1_delta = float(cand_metrics["f1"]) - float(prev_metrics["f1"])
    passed = f1_delta >= -max_f1_drop and float(cand_metrics["precision"]) >= min_precision_floor

    if not passed:
        latest_file.write_text(prev_latest_text, encoding="utf-8")
        log(
            f"[gate] REJECTED candidate {cand_run_dir.name}: "
            f"F1={cand_metrics['f1']:.4f} (delta={f1_delta:+.4f}), "
            f"P={cand_metrics['precision']:.4f}; kept {prev_run_dir.name}"
        )
    else:
        log(
            f"[gate] PROMOTED {cand_run_dir.name}: "
            f"F1={prev_metrics['f1']:.4f} -> {cand_metrics['f1']:.4f} ({f1_delta:+.4f}), "
            f"feedback_acc={fb_hits}/{len(fb_items)}"
        )

    return {
        "promoted": passed,
        "previous_run": str(prev_run_dir),
        "candidate_run": str(cand_run_dir),
        "feedback_unique": len(fb_by_key),
        "feedback_hits": fb_hits,
        "previous_test": prev_metrics,
        "candidate_test": cand_metrics,
        "f1_delta": round(f1_delta, 6),
    }
