"""Training pipeline, backend comparison, LOSO cross-source check, and artifact writing."""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from nina.datasets.prepare import load_splits
from nina.eval import (
    binary_metrics,
    collect_errors,
    evaluate_predictions,
    select_recommended_threshold,
)
from nina.models.tfidf_linear import SUPPORTED_BACKENDS, TfidfLinearBackend
from nina.types import DatasetRecord, TaskConfig


def _candidate_score(val_metrics_at_target: dict[str, Any]) -> tuple[float, float, float]:
    """Ranking tuple for picking winning backend on validation split."""
    pr_auc = float(val_metrics_at_target.get("pr_auc") or 0.0)
    recall = float(val_metrics_at_target.get("recall") or 0.0)
    f1 = float(val_metrics_at_target.get("f1") or 0.0)
    return (round(pr_auc, 5), round(recall, 5), round(f1, 5))


def _make_run_id(backend_name: str) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{backend_name}"


def run_cross_source_eval(
    records: list[DatasetRecord],
    task: TaskConfig,
    *,
    backend_name: str,
    threshold: float,
    seed: int = 42,
    log: Any = print,
) -> dict[str, dict[str, Any]]:
    """Leave-One-Source-Out check to measure out-of-distribution generalization."""
    sources = sorted({r.source for r in records})
    results: dict[str, dict[str, Any]] = {}
    for held_out in sources:
        test_recs = [r for r in records if r.source == held_out]
        train_recs = [r for r in records if r.source != held_out]
        # Skip if held-out source only has one class or train set misses a class.
        train_labels = {r.label for r in train_recs}
        if len(train_labels) < 2 or not test_recs:
            continue
        backend = TfidfLinearBackend(
            backend_name=backend_name,
            labels=task.labels,
            positive_label=task.positive_label,
            min_df=2,
            seed=seed,
        )
        t0 = time.perf_counter()
        backend.fit([r.text for r in train_recs], [r.label for r in train_recs])
        scores = backend.predict_positive_scores([r.text for r in test_recs])
        y_true = np.array(
            [1 if r.label == task.positive_label else 0 for r in test_recs],
            dtype=np.int32,
        )
        y_score = np.array(scores, dtype=np.float64)
        metrics = binary_metrics(y_true, y_score, threshold=threshold)
        metrics["fit_eval_seconds"] = round(time.perf_counter() - t0, 2)
        results[held_out] = metrics
        log(
            f"  [loso] held_out={held_out:<22} "
            f"n={metrics['support']:<6} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} PR-AUC={metrics.get('pr_auc')}"
        )
    return results


def train_task(
    task: TaskConfig,
    *,
    processed_root: Path = Path("data/processed"),
    artifacts_root: Path = Path("artifacts"),
    backends: tuple[str, ...] = SUPPORTED_BACKENDS,
    target_precision: float | None = None,
    seed: int = 42,
    cross_source: bool = False,
    log: Any = print,
) -> Path:
    """Train and compare candidate backends, evaluate on test, save winning artifact."""
    processed_dir = processed_root / task.name
    if not (processed_dir / "train.jsonl").exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {processed_dir}. Run `nina prepare --task {task.name}`."
        )

    splits = load_splits(processed_dir)
    train_recs = splits["train"]
    val_recs = splits["val"]
    test_recs = splits["test"]
    summary_path = processed_dir / "summary.json"
    data_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )

    eff_target_precision = task.target_precision if target_precision is None else target_precision
    x_train = [r.text for r in train_recs]
    y_train = [r.label for r in train_recs]
    x_val = [r.text for r in val_recs]
    y_val_bin = np.array(
        [1 if r.label == task.positive_label else 0 for r in val_recs],
        dtype=np.int32,
    )

    log(
        f"[train] task={task.name} train={len(train_recs):,} "
        f"val={len(val_recs):,} test={len(test_recs):,} "
        f"target_precision={eff_target_precision}"
    )

    candidates: list[dict[str, Any]] = []
    best_backend: TfidfLinearBackend | None = None
    best_key: tuple[float, float, float] | None = None
    best_threshold = 0.5
    best_strategy = "default_0.5"

    for name in backends:
        backend = TfidfLinearBackend(
            backend_name=name,
            labels=task.labels,
            positive_label=task.positive_label,
            seed=seed,
        )
        t0 = time.perf_counter()
        backend.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_scores = backend.predict_positive_scores(x_val)
        val_infer_seconds = time.perf_counter() - t1

        thr, strategy = select_recommended_threshold(
            y_val_bin,
            np.array(val_scores, dtype=np.float64),
            target_precision=eff_target_precision,
        )
        val_metrics = binary_metrics(
            y_val_bin,
            np.array(val_scores, dtype=np.float64),
            threshold=thr,
        )
        rank_key = _candidate_score(val_metrics)
        candidates.append(
            {
                "backend": name,
                "fit_seconds": round(fit_seconds, 2),
                "val_infer_seconds": round(val_infer_seconds, 3),
                "val_threshold": round(thr, 6),
                "threshold_strategy": strategy,
                "val_metrics": val_metrics,
            }
        )
        log(
            f"  [val] {name:<15} fit={fit_seconds:>5.1f}s "
            f"PR-AUC={val_metrics.get('pr_auc')} F1={val_metrics['f1']:.4f} "
            f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} "
            f"thr={thr:.4f} ({strategy})"
        )
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_backend = backend
            best_threshold = thr
            best_strategy = strategy

    assert best_backend is not None
    log(f"[select] winner={best_backend.name} threshold={best_threshold:.4f} ({best_strategy})")

    t2 = time.perf_counter()
    test_scores = best_backend.predict_positive_scores([r.text for r in test_recs])
    test_infer_seconds = time.perf_counter() - t2
    ms_per_item = (test_infer_seconds * 1000 / len(test_recs)) if test_recs else 0.0

    test_report = evaluate_predictions(
        test_recs,
        test_scores,
        positive_label=task.positive_label,
        threshold=best_threshold,
        include_sweep=True,
    )
    val_scores_best = best_backend.predict_positive_scores(x_val)
    val_report = evaluate_predictions(
        val_recs,
        val_scores_best,
        positive_label=task.positive_label,
        threshold=best_threshold,
        include_sweep=True,
    )
    errors = collect_errors(
        test_recs,
        test_scores,
        positive_label=task.positive_label,
        threshold=best_threshold,
        limit=40,
    )

    ov = test_report["overall"]
    log(
        f"[test] P={ov['precision']:.4f} R={ov['recall']:.4f} F1={ov['f1']:.4f} "
        f"Acc={ov['accuracy']:.4f} PR-AUC={ov.get('pr_auc')} "
        f"ROC-AUC={ov.get('roc_auc')} ({ms_per_item:.3f} ms/msg)"
    )

    loso_report: dict[str, dict[str, Any]] | None = None
    if cross_source:
        log("[loso] Running leave-one-source-out generalization check ...")
        loso_report = run_cross_source_eval(
            train_recs + val_recs + test_recs,
            task,
            backend_name=best_backend.name,
            threshold=best_threshold,
            seed=seed,
            log=log,
        )

    run_id = _make_run_id(best_backend.name)
    run_dir = artifacts_root / task.name / run_id
    model_file, ser_format = best_backend.save(run_dir)
    model_size_bytes = (run_dir / model_file).stat().st_size

    top_feats = best_backend.top_features(limit=25)
    eval_payload: dict[str, Any] = {
        "task": task.name,
        "run_id": run_id,
        "backend": best_backend.name,
        "threshold": round(best_threshold, 6),
        "threshold_strategy": best_strategy,
        "test_infer_ms_per_sample": round(ms_per_item, 4),
        "candidates": candidates,
        "val": val_report,
        "test": test_report,
        "top_features": top_feats,
    }
    if loso_report is not None:
        eval_payload["cross_source_loso"] = loso_report

    manifest: dict[str, Any] = {
        "task": task.name,
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "labels": list(task.labels),
        "positive_label": task.positive_label,
        "negative_label": next(lbl for lbl in task.labels if lbl != task.positive_label),
        "backend": best_backend.name,
        "backend_config": best_backend.config(),
        "model_file": model_file,
        "serialization_format": ser_format,
        "model_size_bytes": model_size_bytes,
        "threshold": round(best_threshold, 6),
        "threshold_strategy": best_strategy,
        "target_precision": eff_target_precision,
        "data_fingerprint": data_summary.get("data_fingerprint"),
        "datasets": data_summary.get("datasets", []),
        "split_counts": data_summary.get("split_counts", {}),
        "test_overall": ov,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "eval_report.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    latest_path = artifacts_root / task.name / "latest.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_payload = {"run_id": run_id, "run_dir": str(run_dir)}
    latest_path.write_text(
        json.dumps(latest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    log(
        f"[save] {run_dir} ({model_file}, {ser_format}, {model_size_bytes / (1024 * 1024):.2f} MiB)"
    )
    return run_dir
