"""Training pipeline, feature caching, backend comparison, and LOSO evaluation."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy.sparse import load_npz, save_npz, vstack

from nina.datasets.prepare import load_splits
from nina.eval import (
    binary_metrics,
    collect_errors,
    evaluate_predictions,
    select_recommended_threshold,
)
from nina.models.tfidf_linear import (
    SUPPORTED_BACKENDS,
    TfidfLinearBackend,
    build_estimator,
    build_vectorizer,
    fit_transform_splits,
)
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


def _positive_probs(estimator: Any, x_mat: Any, positive_label: str) -> list[float]:
    probs = estimator.predict_proba(x_mat)
    classes = list(estimator.classes_)
    pos_idx = classes.index(positive_label)
    return [float(row[pos_idx]) for row in probs]


def _feature_cache_key(
    data_fingerprint: str | None,
    vec_cfg: dict[str, Any],
    *,
    train_len: int,
    val_len: int,
    test_len: int,
) -> str:
    payload = {
        "data_fingerprint": data_fingerprint,
        "counts": [train_len, val_len, test_len],
        "vec": vec_cfg,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_or_build_features(
    *,
    task_name: str,
    data_fingerprint: str | None,
    x_train: list[str],
    x_val: list[str],
    x_test: list[str],
    vectorizer_kind: str,
    char_ngram_range: tuple[int, int],
    word_ngram_range: tuple[int, int],
    max_char_features: int,
    max_word_features: int,
    hashing_features: int,
    min_df: int,
    max_chars: int,
    cache_root: Path | None,
    use_cache: bool,
    n_jobs: int,
    log: Any,
) -> tuple[Any, Any, Any, Any, float, bool]:
    """Load cached sparse matrices + vectorizer when present, else fit & cache."""
    vec_cfg = {
        "vectorizer_kind": vectorizer_kind,
        "char_ngram_range": list(char_ngram_range),
        "word_ngram_range": list(word_ngram_range),
        "max_char_features": max_char_features,
        "max_word_features": max_word_features,
        "hashing_features": hashing_features,
        "min_df": min_df,
        "max_chars": max_chars,
    }
    cache_dir: Path | None = None
    if use_cache and cache_root is not None:
        key = _feature_cache_key(
            data_fingerprint,
            vec_cfg,
            train_len=len(x_train),
            val_len=len(x_val),
            test_len=len(x_test),
        )
        cache_dir = cache_root / task_name / key
        files_ok = all(
            (cache_dir / fname).exists()
            for fname in ("vectorizer.joblib", "x_train.npz", "x_val.npz", "x_test.npz")
        )
        if files_ok:
            t0 = time.perf_counter()
            vectorizer = joblib.load(cache_dir / "vectorizer.joblib")
            x_train_mat = load_npz(cache_dir / "x_train.npz")
            x_val_mat = load_npz(cache_dir / "x_val.npz")
            x_test_mat = load_npz(cache_dir / "x_test.npz")
            elapsed = time.perf_counter() - t0
            log(
                f"[vec] cache hit {cache_dir} loaded in {elapsed:.2f}s "
                f"(train={x_train_mat.shape}, nnz={x_train_mat.nnz:,})"
            )
            return vectorizer, x_train_mat, x_val_mat, x_test_mat, elapsed, True

    t_vec = time.perf_counter()
    vectorizer = build_vectorizer(
        vectorizer_kind=vectorizer_kind,
        max_char_features=max_char_features,
        max_word_features=max_word_features,
        char_ngram_range=char_ngram_range,
        word_ngram_range=word_ngram_range,
        hashing_features=hashing_features,
        min_df=min_df,
        max_chars=max_chars,
        n_jobs=n_jobs,
    )
    x_train_mat, x_val_mat, x_test_mat = fit_transform_splits(
        vectorizer,
        vectorizer_kind,
        x_train,
        x_val,
        x_test,
        n_jobs=n_jobs,
    )
    vec_seconds = time.perf_counter() - t_vec
    log(
        f"[vec] {vectorizer_kind} fit+transform completed in {vec_seconds:.1f}s "
        f"(train={x_train_mat.shape}, nnz={x_train_mat.nnz:,})"
    )

    if cache_dir is not None:
        t_save = time.perf_counter()
        cache_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(vectorizer, cache_dir / "vectorizer.joblib", compress=1)
        save_npz(cache_dir / "x_train.npz", x_train_mat, compressed=False)
        save_npz(cache_dir / "x_val.npz", x_val_mat, compressed=False)
        save_npz(cache_dir / "x_test.npz", x_test_mat, compressed=False)
        (cache_dir / "meta.json").write_text(
            json.dumps(vec_cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        log(f"[vec] cached matrices to {cache_dir} in {time.perf_counter() - t_save:.1f}s")

    return vectorizer, x_train_mat, x_val_mat, x_test_mat, vec_seconds, False


def run_cross_source_eval(
    records: list[DatasetRecord],
    task: TaskConfig,
    *,
    backend_name: str,
    threshold: float,
    seed: int = 42,
    x_all: Any | None = None,
    log: Any = print,
) -> dict[str, dict[str, Any]]:
    """Leave-One-Source-Out check to measure out-of-distribution generalization."""
    sources = sorted({r.source for r in records})
    results: dict[str, dict[str, Any]] = {}
    for held_out in sources:
        test_idx = [i for i, r in enumerate(records) if r.source == held_out]
        train_idx = [i for i, r in enumerate(records) if r.source != held_out]
        train_labels = [records[i].label for i in train_idx]
        if len(set(train_labels)) < 2 or not test_idx:
            continue

        t0 = time.perf_counter()
        if x_all is not None:
            estimator = build_estimator(backend_name, seed=seed)
            estimator.fit(x_all[train_idx], train_labels)
            scores = _positive_probs(estimator, x_all[test_idx], task.positive_label)
        else:
            backend = TfidfLinearBackend(
                backend_name=backend_name,
                labels=task.labels,
                positive_label=task.positive_label,
                seed=seed,
            )
            backend.fit([records[i].text for i in train_idx], train_labels)
            scores = backend.predict_positive_scores([records[i].text for i in test_idx])

        y_true = np.array(
            [1 if records[i].label == task.positive_label else 0 for i in test_idx],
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
            f"F1={metrics['f1']:.4f} PR-AUC={metrics.get('pr_auc')} "
            f"({metrics['fit_eval_seconds']:.1f}s)"
        )
    return results


def train_task(
    task: TaskConfig,
    *,
    processed_root: Path = Path("data/processed"),
    artifacts_root: Path = Path("artifacts"),
    cache_root: Path = Path("data/cache"),
    use_cache: bool = True,
    backends: tuple[str, ...] = SUPPORTED_BACKENDS,
    vectorizer_kind: str = "tfidf",
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    max_char_features: int = 120_000,
    max_word_features: int = 80_000,
    hashing_features: int = 2**19,
    min_df: int = 3,
    max_chars: int = 0,
    n_jobs: int = -1,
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

    def _clip(text: str) -> str:
        return text[:max_chars] if max_chars > 0 and len(text) > max_chars else text

    x_train = [_clip(r.text) for r in train_recs]
    y_train = [r.label for r in train_recs]
    x_val = [_clip(r.text) for r in val_recs]
    x_test = [_clip(r.text) for r in test_recs]
    y_val_bin = np.array(
        [1 if r.label == task.positive_label else 0 for r in val_recs],
        dtype=np.int32,
    )

    log(
        f"[train] task={task.name} train={len(train_recs):,} "
        f"val={len(val_recs):,} test={len(test_recs):,} "
        f"vec={vectorizer_kind} char={char_ngram_range} max_chars={max_chars or 'full'} "
        f"target_precision={eff_target_precision}"
    )

    vectorizer, x_train_mat, x_val_mat, x_test_mat, vec_seconds, cache_hit = (
        _load_or_build_features(
            task_name=task.name,
            data_fingerprint=data_summary.get("data_fingerprint"),
            x_train=x_train,
            x_val=x_val,
            x_test=x_test,
            vectorizer_kind=vectorizer_kind,
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            max_char_features=max_char_features,
            max_word_features=max_word_features,
            hashing_features=hashing_features,
            min_df=min_df,
            max_chars=max_chars,
            cache_root=cache_root,
            use_cache=use_cache,
            n_jobs=n_jobs,
            log=log,
        )
    )

    candidates: list[dict[str, Any]] = []
    best_name = ""
    best_estimator: Any = None
    best_val_scores: list[float] = []
    best_key: tuple[float, float, float] | None = None
    best_threshold = 0.5
    best_strategy = "default_0.5"

    for name in backends:
        estimator = build_estimator(name, seed=seed)
        t0 = time.perf_counter()
        estimator.fit(x_train_mat, y_train)
        fit_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_scores = _positive_probs(estimator, x_val_mat, task.positive_label)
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
            best_name = name
            best_estimator = estimator
            best_val_scores = val_scores
            best_threshold = thr
            best_strategy = strategy

    assert best_estimator is not None
    best_backend = TfidfLinearBackend.from_fitted_parts(
        backend_name=best_name,
        labels=task.labels,
        positive_label=task.positive_label,
        vectorizer=vectorizer,
        estimator=best_estimator,
        vectorizer_kind=vectorizer_kind,
        char_ngram_range=char_ngram_range,
        word_ngram_range=word_ngram_range,
        max_char_features=max_char_features,
        max_word_features=max_word_features,
        hashing_features=hashing_features,
        min_df=min_df,
        seed=seed,
    )
    log(f"[select] winner={best_backend.name} threshold={best_threshold:.4f} ({best_strategy})")

    t2 = time.perf_counter()
    test_scores = _positive_probs(best_estimator, x_test_mat, task.positive_label)
    test_infer_seconds = time.perf_counter() - t2
    ms_per_item = (test_infer_seconds * 1000 / len(test_recs)) if test_recs else 0.0

    test_report = evaluate_predictions(
        test_recs,
        test_scores,
        positive_label=task.positive_label,
        threshold=best_threshold,
        include_sweep=True,
    )
    val_report = evaluate_predictions(
        val_recs,
        best_val_scores,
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
        f"ROC-AUC={ov.get('roc_auc')} ({ms_per_item:.3f} ms/msg vec-cached)"
    )

    loso_report: dict[str, dict[str, Any]] | None = None
    if cross_source:
        log("[loso] Running leave-one-source-out generalization check (shared vocab) ...")
        all_recs = train_recs + val_recs + test_recs
        x_all = vstack([x_train_mat, x_val_mat, x_test_mat], format="csr")
        loso_report = run_cross_source_eval(
            all_recs,
            task,
            backend_name=best_backend.name,
            threshold=best_threshold,
            seed=seed,
            x_all=x_all,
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
        "vectorizer_kind": vectorizer_kind,
        "cache_hit": cache_hit,
        "threshold": round(best_threshold, 6),
        "threshold_strategy": best_strategy,
        "vectorize_seconds": round(vec_seconds, 2),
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
