"""Training pipeline: sparse/zh-norm/pinyin/model2vec fusion, caching, weighting, LOSO."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, hstack, load_npz, save_npz, vstack

from nina.datasets.prepare import load_splits
from nina.eval import (
    binary_metrics,
    collect_errors,
    compute_group_thresholds,
    evaluate_predictions,
    select_recommended_threshold,
)
from nina.models.hybrid import HybridPipeline
from nina.models.semantic import DEFAULT_MODEL2VEC_NAME, encode_model2vec
from nina.models.tfidf_linear import (
    SUPPORTED_BACKENDS,
    TfidfLinearBackend,
    build_estimator,
    build_vectorizer,
    fit_transform_splits,
)
from nina.types import DatasetRecord, TaskConfig
from nina.zh import normalize_zh_batch, pinyin_batch

SUPPORTED_SOURCE_WEIGHTINGS = ("none", "sqrt", "balanced")


def _candidate_score(val_metrics_at_target: dict[str, Any]) -> tuple[float, float, float]:
    """Ranking tuple for picking winning backend on validation split."""
    pr_auc = float(val_metrics_at_target.get("pr_auc") or 0.0)
    recall = float(val_metrics_at_target.get("recall") or 0.0)
    f1 = float(val_metrics_at_target.get("f1") or 0.0)
    return (round(pr_auc, 5), round(recall, 5), round(f1, 5))


def _make_run_id(backend_name: str, suffix: str = "") -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{backend_name}{suffix}"


def _positive_probs(estimator: Any, x_mat: Any, positive_label: str) -> list[float]:
    probs = estimator.predict_proba(x_mat)
    classes = list(estimator.classes_)
    pos_idx = classes.index(positive_label)
    return [float(row[pos_idx]) for row in probs]


def compute_source_weights(
    records: list[DatasetRecord],
    mode: str = "none",
) -> np.ndarray | None:
    """Compute per-sample weights to prevent dominant sources from drowning small ones."""
    if mode == "none":
        return None
    if mode not in SUPPORTED_SOURCE_WEIGHTINGS:
        raise ValueError(
            f"Unknown source_weighting {mode!r}. Supported: {SUPPORTED_SOURCE_WEIGHTINGS}"
        )
    counts = Counter(r.source for r in records)
    mean_count = len(records) / max(1, len(counts))
    raw_map: dict[str, float] = {}
    for src, cnt in counts.items():
        ratio = mean_count / max(1, cnt)
        if mode == "sqrt":
            raw_map[src] = max(0.5, min(2.5, math.sqrt(ratio)))
        else:
            raw_map[src] = max(0.25, min(4.0, ratio))
    weights = np.array([raw_map[r.source] for r in records], dtype=np.float32)
    # Normalize mean weight to 1.0 so regularization scale stays comparable.
    weights /= float(np.mean(weights))
    return weights


def _fit_estimator(
    estimator: Any,
    x_mat: Any,
    y_train: list[str],
    sample_weight: np.ndarray | None,
) -> None:
    if sample_weight is None:
        estimator.fit(x_mat, y_train)
        return
    try:
        estimator.fit(x_mat, y_train, sample_weight=sample_weight)
    except TypeError:
        estimator.fit(x_mat, y_train)


def _hash_key(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_or_build_text_prep(
    *,
    task_name: str,
    data_fingerprint: str | None,
    x_train: list[str],
    x_val: list[str],
    x_test: list[str],
    max_chars: int,
    use_zh_norm: bool,
    cache_root: Path | None,
    use_cache: bool,
    n_jobs: int,
    log: Any,
) -> tuple[list[str], list[str], list[str]]:
    if not use_zh_norm:
        return x_train, x_val, x_test
    cache_path: Path | None = None
    if use_cache and cache_root is not None:
        key = _hash_key(
            {
                "kind": "zh_norm",
                "fp": data_fingerprint,
                "counts": [len(x_train), len(x_val), len(x_test)],
                "max_chars": max_chars,
            }
        )
        cache_path = cache_root / task_name / f"zhnorm_{key}.joblib"
        if cache_path.exists():
            t0 = time.perf_counter()
            data = joblib.load(cache_path)
            log(f"[zh-norm] cache hit {cache_path} ({time.perf_counter() - t0:.2f}s)")
            return data["train"], data["val"], data["test"]

    t0 = time.perf_counter()
    tr = normalize_zh_batch(x_train, n_jobs=n_jobs)
    va = normalize_zh_batch(x_val, n_jobs=n_jobs)
    te = normalize_zh_batch(x_test, n_jobs=n_jobs)
    log(f"[zh-norm] normalized t2s + confusables in {time.perf_counter() - t0:.1f}s")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"train": tr, "val": va, "test": te}, cache_path, compress=1)
    return tr, va, te


def _load_or_build_sparse(
    *,
    task_name: str,
    prefix: str,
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
    use_zh_norm: bool,
    cache_root: Path | None,
    use_cache: bool,
    n_jobs: int,
    log: Any,
) -> tuple[Any, Any, Any, Any, float, bool]:
    vec_cfg = {
        "prefix": prefix,
        "vectorizer_kind": vectorizer_kind,
        "char_ngram_range": list(char_ngram_range),
        "word_ngram_range": list(word_ngram_range),
        "max_char_features": max_char_features,
        "max_word_features": max_word_features,
        "hashing_features": hashing_features,
        "min_df": min_df,
        "max_chars": max_chars,
        "use_zh_norm": use_zh_norm,
    }
    cache_dir: Path | None = None
    if use_cache and cache_root is not None:
        key = _hash_key(
            {
                "data_fingerprint": data_fingerprint,
                "counts": [len(x_train), len(x_val), len(x_test)],
                "vec": vec_cfg,
            }
        )
        cache_dir = cache_root / task_name / f"{prefix}_{key}"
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
                f"[{prefix}] cache hit {cache_dir} loaded in {elapsed:.2f}s "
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
        f"[{prefix}] {vectorizer_kind} fit+transform in {vec_seconds:.1f}s "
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
        log(f"[{prefix}] cached in {time.perf_counter() - t_save:.1f}s")

    return vectorizer, x_train_mat, x_val_mat, x_test_mat, vec_seconds, False


def _load_or_build_pinyin(
    *,
    task_name: str,
    data_fingerprint: str | None,
    x_train: list[str],
    x_val: list[str],
    x_test: list[str],
    max_chars: int,
    use_zh_norm: bool,
    cache_root: Path | None,
    use_cache: bool,
    n_jobs: int,
    log: Any,
) -> tuple[Any, Any, Any, Any, float]:
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.pipeline import Pipeline

    cache_dir: Path | None = None
    if use_cache and cache_root is not None:
        key = _hash_key(
            {
                "kind": "pinyin",
                "fp": data_fingerprint,
                "counts": [len(x_train), len(x_val), len(x_test)],
                "max_chars": max_chars,
                "use_zh_norm": use_zh_norm,
            }
        )
        cache_dir = cache_root / task_name / f"pinyin_{key}"
        files_ok = all(
            (cache_dir / fname).exists()
            for fname in ("vectorizer.joblib", "x_train.npz", "x_val.npz", "x_test.npz")
        )
        if files_ok:
            t0 = time.perf_counter()
            vec = joblib.load(cache_dir / "vectorizer.joblib")
            tr_m = load_npz(cache_dir / "x_train.npz")
            va_m = load_npz(cache_dir / "x_val.npz")
            te_m = load_npz(cache_dir / "x_test.npz")
            elapsed = time.perf_counter() - t0
            log(f"[pinyin] cache hit {cache_dir} ({elapsed:.2f}s, shape={tr_m.shape})")
            return vec, tr_m, va_m, te_m, elapsed

    t0 = time.perf_counter()
    py_tr = pinyin_batch(x_train, n_jobs=n_jobs)
    py_va = pinyin_batch(x_val, n_jobs=n_jobs)
    py_te = pinyin_batch(x_test, n_jobs=n_jobs)
    vec = Pipeline(
        steps=[
            (
                "hash",
                HashingVectorizer(
                    analyzer="word",
                    token_pattern=r"[a-z]+",
                    ngram_range=(1, 3),
                    n_features=2**17,
                    alternate_sign=False,
                    norm=None,
                    lowercase=False,
                    dtype=np.float32,
                ),
            ),
            ("tfidf", TfidfTransformer(sublinear_tf=True)),
        ]
    )
    tr_m = vec.fit_transform(py_tr)
    va_m = vec.transform(py_va)
    te_m = vec.transform(py_te)
    elapsed = time.perf_counter() - t0
    log(f"[pinyin] built in {elapsed:.1f}s (train={tr_m.shape}, nnz={tr_m.nnz:,})")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(vec, cache_dir / "vectorizer.joblib", compress=1)
        save_npz(cache_dir / "x_train.npz", tr_m, compressed=False)
        save_npz(cache_dir / "x_val.npz", va_m, compressed=False)
        save_npz(cache_dir / "x_test.npz", te_m, compressed=False)
    return vec, tr_m, va_m, te_m, elapsed


def _load_or_build_model2vec(
    *,
    task_name: str,
    data_fingerprint: str | None,
    x_train: list[str],
    x_val: list[str],
    x_test: list[str],
    model_name: str,
    use_zh_norm: bool,
    max_chars: int,
    embedding_max_chars: int,
    cache_root: Path | None,
    use_cache: bool,
    log: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    cache_dir: Path | None = None
    if use_cache and cache_root is not None:
        key = _hash_key(
            {
                "kind": "model2vec",
                "model": model_name,
                "fp": data_fingerprint,
                "counts": [len(x_train), len(x_val), len(x_test)],
                "use_zh_norm": use_zh_norm,
                "max_chars": max_chars,
                "emb_max_chars": embedding_max_chars,
            }
        )
        cache_dir = cache_root / task_name / f"m2v_{key}"
        files_ok = all((cache_dir / f).exists() for f in ("train.npy", "val.npy", "test.npy"))
        if files_ok:
            t0 = time.perf_counter()
            tr_e = np.load(cache_dir / "train.npy")
            va_e = np.load(cache_dir / "val.npy")
            te_e = np.load(cache_dir / "test.npy")
            elapsed = time.perf_counter() - t0
            log(f"[m2v] cache hit {cache_dir} ({elapsed:.2f}s, shape={tr_e.shape})")
            return tr_e, va_e, te_e, elapsed

    t0 = time.perf_counter()
    tr_e = encode_model2vec(x_train, model_name=model_name, max_chars=embedding_max_chars)
    va_e = encode_model2vec(x_val, model_name=model_name, max_chars=embedding_max_chars)
    te_e = encode_model2vec(x_test, model_name=model_name, max_chars=embedding_max_chars)
    elapsed = time.perf_counter() - t0
    log(f"[m2v] {model_name} encoded in {elapsed:.1f}s (train={tr_e.shape})")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "train.npy", tr_e)
        np.save(cache_dir / "val.npy", va_e)
        np.save(cache_dir / "test.npy", te_e)
    return tr_e, va_e, te_e, elapsed


def run_cross_source_eval(
    records: list[DatasetRecord],
    task: TaskConfig,
    *,
    backend_name: str,
    threshold: float,
    seed: int = 42,
    x_all: Any | None = None,
    source_weighting: str = "none",
    target_precision: float = 0.98,
    log: Any = print,
) -> dict[str, dict[str, Any]]:
    """Leave-One-Source-Out check (also reports oracle-threshold PR-AUC headroom)."""
    sources = sorted({r.source for r in records})
    results: dict[str, dict[str, Any]] = {}
    for held_out in sources:
        test_idx = [i for i, r in enumerate(records) if r.source == held_out]
        train_idx = [i for i, r in enumerate(records) if r.source != held_out]
        train_recs = [records[i] for i in train_idx]
        train_labels = [r.label for r in train_recs]
        if len(set(train_labels)) < 2 or not test_idx:
            continue

        sample_weight = compute_source_weights(train_recs, mode=source_weighting)
        t0 = time.perf_counter()
        if x_all is not None:
            estimator = build_estimator(backend_name, seed=seed)
            _fit_estimator(estimator, x_all[train_idx], train_labels, sample_weight)
            scores = _positive_probs(estimator, x_all[test_idx], task.positive_label)
        else:
            backend = TfidfLinearBackend(
                backend_name=backend_name,
                labels=task.labels,
                positive_label=task.positive_label,
                seed=seed,
            )
            backend.fit([r.text for r in train_recs], train_labels)
            scores = backend.predict_positive_scores([records[i].text for i in test_idx])

        y_true = np.array(
            [1 if records[i].label == task.positive_label else 0 for i in test_idx],
            dtype=np.int32,
        )
        y_score = np.array(scores, dtype=np.float64)
        metrics = binary_metrics(y_true, y_score, threshold=threshold)
        metrics["fit_eval_seconds"] = round(time.perf_counter() - t0, 2)
        if 0 < int(y_true.sum()) < len(y_true):
            cal_thr, cal_strategy = select_recommended_threshold(
                y_true, y_score, target_precision=target_precision
            )
            cal_m = binary_metrics(y_true, y_score, threshold=cal_thr)
            metrics["recalibrated"] = {
                "threshold": round(cal_thr, 6),
                "strategy": cal_strategy,
                "precision": cal_m["precision"],
                "recall": cal_m["recall"],
                "f1": cal_m["f1"],
            }
        results[held_out] = metrics
        cal_f1 = (metrics.get("recalibrated") or {}).get("f1")
        cal_str = f" calF1={cal_f1:.4f}" if cal_f1 is not None else ""
        log(
            f"  [loso] held_out={held_out:<22} "
            f"n={metrics['support']:<6} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} PR-AUC={metrics.get('pr_auc')}{cal_str} "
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
    use_sparse: bool = True,
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    max_char_features: int = 120_000,
    max_word_features: int = 80_000,
    hashing_features: int = 2**19,
    min_df: int = 3,
    max_chars: int = 0,
    use_zh_norm: bool = False,
    use_pinyin: bool = False,
    use_model2vec: bool = False,
    model2vec_name: str = DEFAULT_MODEL2VEC_NAME,
    model2vec_weight: float = 1.0,
    embedding_max_chars: int = 2000,
    source_weighting: str = "none",
    n_jobs: int = -1,
    target_precision: float | None = None,
    seed: int = 42,
    cross_source: bool = False,
    log: Any = print,
) -> Path:
    """Train and compare candidate backends, evaluate on test, save winning artifact."""
    if not use_sparse and not use_pinyin and not use_model2vec:
        raise ValueError("At least one feature channel must be enabled (sparse, pinyin, model2vec)")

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
    data_fp = data_summary.get("data_fingerprint")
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

    sample_weight = compute_source_weights(train_recs, mode=source_weighting)
    channels = [
        name
        for name, enabled in [
            (vectorizer_kind, use_sparse),
            ("zh_norm", use_zh_norm),
            ("pinyin", use_pinyin),
            ("model2vec", use_model2vec),
        ]
        if enabled
    ]
    log(
        f"[train] task={task.name} train={len(train_recs):,} "
        f"val={len(val_recs):,} test={len(test_recs):,} "
        f"channels={channels} weighting={source_weighting} target_P={eff_target_precision}"
    )

    x_train, x_val, x_test = _load_or_build_text_prep(
        task_name=task.name,
        data_fingerprint=data_fp,
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        max_chars=max_chars,
        use_zh_norm=use_zh_norm,
        cache_root=cache_root,
        use_cache=use_cache,
        n_jobs=n_jobs,
        log=log,
    )

    train_blocks: list[Any] = []
    val_blocks: list[Any] = []
    test_blocks: list[Any] = []
    total_vec_seconds = 0.0
    cache_hit = True

    sparse_vectorizer: Any | None = None
    if use_sparse:
        sparse_vectorizer, s_tr, s_va, s_te, s_sec, s_hit = _load_or_build_sparse(
            task_name=task.name,
            prefix="vec",
            data_fingerprint=data_fp,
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
            use_zh_norm=use_zh_norm,
            cache_root=cache_root,
            use_cache=use_cache,
            n_jobs=n_jobs,
            log=log,
        )
        train_blocks.append(s_tr)
        val_blocks.append(s_va)
        test_blocks.append(s_te)
        total_vec_seconds += s_sec
        cache_hit = cache_hit and s_hit

    pinyin_vectorizer: Any | None = None
    if use_pinyin:
        pinyin_vectorizer, p_tr, p_va, p_te, p_sec = _load_or_build_pinyin(
            task_name=task.name,
            data_fingerprint=data_fp,
            x_train=x_train,
            x_val=x_val,
            x_test=x_test,
            max_chars=max_chars,
            use_zh_norm=use_zh_norm,
            cache_root=cache_root,
            use_cache=use_cache,
            n_jobs=n_jobs,
            log=log,
        )
        train_blocks.append(p_tr)
        val_blocks.append(p_va)
        test_blocks.append(p_te)
        total_vec_seconds += p_sec

    if use_model2vec:
        e_tr, e_va, e_te, e_sec = _load_or_build_model2vec(
            task_name=task.name,
            data_fingerprint=data_fp,
            x_train=x_train,
            x_val=x_val,
            x_test=x_test,
            model_name=model2vec_name,
            use_zh_norm=use_zh_norm,
            max_chars=max_chars,
            embedding_max_chars=embedding_max_chars,
            cache_root=cache_root,
            use_cache=use_cache,
            log=log,
        )
        if model2vec_weight != 1.0:
            scale = np.float32(model2vec_weight)
            e_tr = e_tr * scale
            e_va = e_va * scale
            e_te = e_te * scale
        if not train_blocks:
            x_train_mat, x_val_mat, x_test_mat = e_tr, e_va, e_te
        else:
            train_blocks.append(csr_matrix(e_tr, dtype=np.float32))
            val_blocks.append(csr_matrix(e_va, dtype=np.float32))
            test_blocks.append(csr_matrix(e_te, dtype=np.float32))
            x_train_mat = hstack(train_blocks, format="csr", dtype=np.float32)
            x_val_mat = hstack(val_blocks, format="csr", dtype=np.float32)
            x_test_mat = hstack(test_blocks, format="csr", dtype=np.float32)
        total_vec_seconds += e_sec
    elif len(train_blocks) == 1:
        x_train_mat, x_val_mat, x_test_mat = train_blocks[0], val_blocks[0], test_blocks[0]
    else:
        x_train_mat = hstack(train_blocks, format="csr", dtype=np.float32)
        x_val_mat = hstack(val_blocks, format="csr", dtype=np.float32)
        x_test_mat = hstack(test_blocks, format="csr", dtype=np.float32)

    is_hybrid = use_zh_norm or use_pinyin or use_model2vec or (not use_sparse)

    # Filter out ComplementNB automatically if dense negative embedding values are present.
    eff_backends = tuple(b for b in backends if not (use_model2vec and b == "complement_nb"))
    if not eff_backends:
        raise ValueError("No compatible backends remain when using signed model2vec embeddings.")

    candidates: list[dict[str, Any]] = []
    best_name = ""
    best_estimator: Any = None
    best_val_scores: list[float] = []
    best_key: tuple[float, float, float] | None = None
    best_threshold = 0.5
    best_strategy = "default_0.5"

    for name in eff_backends:
        estimator = build_estimator(name, seed=seed)
        t0 = time.perf_counter()
        _fit_estimator(estimator, x_train_mat, y_train, sample_weight)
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
    log(f"[select] winner={best_name} threshold={best_threshold:.4f} ({best_strategy})")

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
    group_thresholds = compute_group_thresholds(
        val_recs,
        best_val_scores,
        positive_label=task.positive_label,
        target_precision=eff_target_precision,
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
        log("[loso] Running leave-one-source-out generalization check (shared feats) ...")
        all_recs = train_recs + val_recs + test_recs
        x_all = (
            np.vstack([x_train_mat, x_val_mat, x_test_mat])
            if isinstance(x_train_mat, np.ndarray)
            else vstack([x_train_mat, x_val_mat, x_test_mat], format="csr")
        )
        loso_report = run_cross_source_eval(
            all_recs,
            task,
            backend_name=best_name,
            threshold=best_threshold,
            seed=seed,
            x_all=x_all,
            source_weighting=source_weighting,
            target_precision=eff_target_precision,
            log=log,
        )

    suffix = "_hybrid" if is_hybrid else ""
    run_id = _make_run_id(best_name, suffix=suffix)
    run_dir = artifacts_root / task.name / run_id
    top_feats: dict[str, list[tuple[str, float]]] | None = None
    backend_cfg: dict[str, Any]

    if is_hybrid:
        hybrid = HybridPipeline(
            estimator=best_estimator,
            sparse_vectorizer=sparse_vectorizer,
            pinyin_vectorizer=pinyin_vectorizer,
            use_zh_norm=use_zh_norm,
            use_pinyin=use_pinyin,
            model2vec_name=model2vec_name if use_model2vec else None,
            model2vec_weight=model2vec_weight,
            max_chars=max_chars,
            embedding_max_chars=embedding_max_chars,
        )
        model_file, ser_format = hybrid.save(run_dir)
        backend_cfg = {
            "family": "hybrid",
            "backend_name": best_name,
            "channels": channels,
            "vectorizer_kind": vectorizer_kind if use_sparse else None,
            "char_ngram_range": list(char_ngram_range),
            "word_ngram_range": list(word_ngram_range),
            "max_chars": max_chars,
            "use_zh_norm": use_zh_norm,
            "use_pinyin": use_pinyin,
            "model2vec_name": model2vec_name if use_model2vec else None,
            "model2vec_weight": model2vec_weight,
            "source_weighting": source_weighting,
            "seed": seed,
        }
    else:
        assert sparse_vectorizer is not None
        best_backend = TfidfLinearBackend.from_fitted_parts(
            backend_name=best_name,
            labels=task.labels,
            positive_label=task.positive_label,
            vectorizer=sparse_vectorizer,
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
        model_file, ser_format = best_backend.save(run_dir)
        top_feats = best_backend.top_features(limit=25)
        backend_cfg = best_backend.config()
        backend_cfg["source_weighting"] = source_weighting

    model_size_bytes = (run_dir / model_file).stat().st_size

    eval_payload: dict[str, Any] = {
        "task": task.name,
        "run_id": run_id,
        "backend": best_name,
        "channels": channels,
        "vectorizer_kind": vectorizer_kind if use_sparse else None,
        "source_weighting": source_weighting,
        "cache_hit": cache_hit,
        "threshold": round(best_threshold, 6),
        "threshold_strategy": best_strategy,
        "vectorize_seconds": round(total_vec_seconds, 2),
        "test_infer_ms_per_sample": round(ms_per_item, 4),
        "candidates": candidates,
        "group_thresholds": group_thresholds,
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
        "backend": best_name,
        "backend_config": backend_cfg,
        "model_file": model_file,
        "serialization_format": ser_format,
        "model_size_bytes": model_size_bytes,
        "threshold": round(best_threshold, 6),
        "threshold_strategy": best_strategy,
        "source_thresholds": group_thresholds["by_source"],
        "domain_thresholds": group_thresholds["by_domain"],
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
