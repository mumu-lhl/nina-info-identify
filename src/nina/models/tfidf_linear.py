"""Dual-path TF-IDF / Hashing + linear classifiers with joblib/skops serialization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import skops.io as sio
from scipy.sparse import vstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from nina.models.zig_vec import ZigHashingVectorizer, ZigTfidfVectorizer

SUPPORTED_BACKENDS = ("logreg", "linear_svc_cal", "complement_nb", "sgd_logreg")
SUPPORTED_VECTORIZERS = ("tfidf", "hashing", "zig_hashing", "zig_tfidf")


def build_vectorizer(
    *,
    vectorizer_kind: str = "tfidf",
    max_char_features: int = 120_000,
    max_word_features: int = 80_000,
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    hashing_features: int = 2**19,
    min_df: int = 3,
    max_chars: int = 0,
    n_jobs: int = -1,
) -> FeatureUnion | Pipeline | ZigTfidfVectorizer:
    """Create a pure-sklearn or Zig-accelerated multilingual char + word vectorizer.

    Supports:
      - ``tfidf``: dual TfidfVectorizer (interpretable vocab for top_features).
      - ``hashing``: dual HashingVectorizer + TfidfTransformer (no vocab dict,
        low RAM, parallelizable transform across CPU cores).
      - ``zig_hashing``: multi-threaded Zig Wyhash UTF-8 n-gram CSR hasher +
        TfidfTransformer (fastest, zero Python GIL bottleneck).
    """
    if vectorizer_kind == "tfidf":
        return FeatureUnion(
            transformer_list=[
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=char_ngram_range,
                        min_df=min_df,
                        max_features=max_char_features,
                        sublinear_tf=True,
                        lowercase=False,
                        dtype=np.float32,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        token_pattern=r"(?u)\b\w+\b",
                        ngram_range=word_ngram_range,
                        min_df=min_df,
                        max_features=max_word_features,
                        sublinear_tf=True,
                        lowercase=False,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
    if vectorizer_kind == "hashing":
        # Non-negative counts (alternate_sign=False) keep ComplementNB compatible too.
        char_features = hashing_features
        word_features = max(2**16, hashing_features // 2)
        union = FeatureUnion(
            transformer_list=[
                (
                    "char",
                    HashingVectorizer(
                        analyzer="char",
                        ngram_range=char_ngram_range,
                        n_features=char_features,
                        alternate_sign=False,
                        norm=None,
                        lowercase=False,
                        dtype=np.float32,
                    ),
                ),
                (
                    "word",
                    HashingVectorizer(
                        analyzer="word",
                        token_pattern=r"(?u)\b\w+\b",
                        ngram_range=word_ngram_range,
                        n_features=word_features,
                        alternate_sign=False,
                        norm=None,
                        lowercase=False,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        return Pipeline(
            steps=[
                ("hash", union),
                ("tfidf", TfidfTransformer(sublinear_tf=True)),
            ]
        )
    if vectorizer_kind == "zig_hashing":
        char_features = hashing_features
        word_features = max(2**16, hashing_features // 2)
        return Pipeline(
            steps=[
                (
                    "hash",
                    ZigHashingVectorizer(
                        char_ngram_range=char_ngram_range,
                        word_ngram_range=word_ngram_range,
                        char_features=char_features,
                        word_features=word_features,
                        max_chars=max_chars,
                        n_jobs=n_jobs,
                    ),
                ),
                ("tfidf", TfidfTransformer(sublinear_tf=True)),
            ]
        )
    if vectorizer_kind == "zig_tfidf":
        return ZigTfidfVectorizer(
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            min_df=min_df,
            max_features=max_char_features + max_word_features,
            max_chars=max_chars,
            n_jobs=n_jobs,
        )
    raise ValueError(
        f"Unknown vectorizer_kind {vectorizer_kind!r}. Supported: {SUPPORTED_VECTORIZERS}"
    )


def fit_transform_splits(
    vectorizer: FeatureUnion | Pipeline | ZigTfidfVectorizer,
    vectorizer_kind: str,
    x_train: list[str],
    x_val: list[str],
    x_test: list[str],
    *,
    n_jobs: int = -1,
) -> tuple[Any, Any, Any]:
    """Fit vectorizer on train and transform train/val/test.

    In ``hashing`` mode, parallelizes stateless hashing across CPU cores so all
    cores participate on large corpora.
    """
    workers = os.cpu_count() or 1 if n_jobs == -1 else max(1, n_jobs)
    if vectorizer_kind == "hashing" and isinstance(vectorizer, Pipeline) and workers > 1:
        hasher = vectorizer.named_steps["hash"]
        tfidf = vectorizer.named_steps["tfidf"]

        def _parallel_hash(texts: list[str]) -> Any:
            if len(texts) < 2000:
                return hasher.transform(texts)
            step = max(1, (len(texts) + workers - 1) // workers)
            chunks = [texts[i : i + step] for i in range(0, len(texts), step)]
            mats = joblib.Parallel(n_jobs=workers, prefer="processes")(
                joblib.delayed(hasher.transform)(chunk) for chunk in chunks
            )
            return vstack(mats, format="csr")

        x_train_raw = _parallel_hash(x_train)
        x_val_raw = _parallel_hash(x_val)
        x_test_raw = _parallel_hash(x_test)
        x_train_mat = tfidf.fit_transform(x_train_raw)
        x_val_mat = tfidf.transform(x_val_raw)
        x_test_mat = tfidf.transform(x_test_raw)
        return x_train_mat, x_val_mat, x_test_mat

    x_train_mat = vectorizer.fit_transform(x_train)
    x_val_mat = vectorizer.transform(x_val)
    x_test_mat = vectorizer.transform(x_test)
    return x_train_mat, x_val_mat, x_test_mat


def build_estimator(backend_name: str, *, seed: int = 42) -> Any:
    if backend_name == "logreg":
        return LogisticRegression(
            alpha=1.0 / 3.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        )
    if backend_name == "linear_svc_cal":
        base = LinearSVC(C=1.0, class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(estimator=base, cv=3, method="sigmoid")
    if backend_name == "complement_nb":
        return ComplementNB(alpha=0.5)
    if backend_name == "sgd_logreg":
        return SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            max_iter=50,
            tol=1e-4,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unknown backend {backend_name!r}. Supported: {SUPPORTED_BACKENDS}")


class TfidfLinearBackend:
    """Traditional ML backend wrapping a dual-path TF-IDF/Hashing + linear pipeline."""

    def __init__(
        self,
        backend_name: str,
        labels: tuple[str, ...],
        positive_label: str,
        *,
        vectorizer_kind: str = "tfidf",
        char_ngram_range: tuple[int, int] = (2, 4),
        word_ngram_range: tuple[int, int] = (1, 2),
        max_char_features: int = 120_000,
        max_word_features: int = 80_000,
        hashing_features: int = 2**19,
        min_df: int = 3,
        seed: int = 42,
        pipeline: Pipeline | None = None,
    ) -> None:
        if positive_label not in labels:
            raise ValueError(f"positive_label {positive_label!r} not in labels {labels!r}")
        self._name = backend_name
        self._labels = labels
        self._positive_label = positive_label
        self._vectorizer_kind = vectorizer_kind
        self._char_ngram_range = char_ngram_range
        self._word_ngram_range = word_ngram_range
        self._seed = seed
        self._max_char_features = max_char_features
        self._max_word_features = max_word_features
        self._hashing_features = hashing_features
        self._min_df = min_df
        self._pipeline = pipeline or Pipeline(
            steps=[
                (
                    "features",
                    build_vectorizer(
                        vectorizer_kind=vectorizer_kind,
                        max_char_features=max_char_features,
                        max_word_features=max_word_features,
                        char_ngram_range=char_ngram_range,
                        word_ngram_range=word_ngram_range,
                        hashing_features=hashing_features,
                        min_df=min_df,
                    ),
                ),
                ("clf", build_estimator(backend_name, seed=seed)),
            ]
        )

    @classmethod
    def from_fitted_parts(
        cls,
        backend_name: str,
        labels: tuple[str, ...],
        positive_label: str,
        vectorizer: FeatureUnion | Pipeline | ZigTfidfVectorizer,
        estimator: Any,
        *,
        vectorizer_kind: str = "tfidf",
        char_ngram_range: tuple[int, int] = (2, 4),
        word_ngram_range: tuple[int, int] = (1, 2),
        max_char_features: int = 120_000,
        max_word_features: int = 80_000,
        hashing_features: int = 2**19,
        min_df: int = 3,
        seed: int = 42,
    ) -> TfidfLinearBackend:
        """Assemble a self-contained pipeline from a shared fitted vectorizer."""
        pipeline = Pipeline(steps=[("features", vectorizer), ("clf", estimator)])
        return cls(
            backend_name=backend_name,
            labels=labels,
            positive_label=positive_label,
            vectorizer_kind=vectorizer_kind,
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            max_char_features=max_char_features,
            max_word_features=max_word_features,
            hashing_features=hashing_features,
            min_df=min_df,
            seed=seed,
            pipeline=pipeline,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def positive_label(self) -> str:
        return self._positive_label

    def config(self) -> dict[str, Any]:
        return {
            "family": "tfidf_linear",
            "backend_name": self._name,
            "vectorizer_kind": self._vectorizer_kind,
            "max_char_features": self._max_char_features,
            "max_word_features": self._max_word_features,
            "hashing_features": self._hashing_features,
            "char_ngram_range": list(self._char_ngram_range),
            "word_ngram_range": list(self._word_ngram_range),
            "min_df": self._min_df,
            "seed": self._seed,
        }

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self._pipeline.fit(texts, labels)

    def predict_positive_scores(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        probs = self._pipeline.predict_proba(texts)
        classes = list(self._pipeline.classes_)
        pos_idx = classes.index(self._positive_label)
        return [float(row[pos_idx]) for row in probs]

    def top_features(self, limit: int = 20) -> dict[str, list[tuple[str, float]]] | None:
        """Return most informative n-grams for interpretable linear classifiers."""
        clf = self._pipeline.named_steps.get("clf")
        features = self._pipeline.named_steps.get("features")
        if (
            clf is None
            or features is None
            or not hasattr(clf, "coef_")
            or not hasattr(features, "get_feature_names_out")
        ):
            return None
        try:
            names = features.get_feature_names_out()
            coef = np.asarray(clf.coef_)
            if coef.ndim == 2 and coef.shape[0] == 1:
                weights = coef[0]
                classes = list(self._pipeline.classes_)
                if classes[0] == self._positive_label:
                    weights = -weights
            elif coef.ndim == 2 and coef.shape[0] == 2:
                classes = list(self._pipeline.classes_)
                pos_idx = classes.index(self._positive_label)
                neg_idx = 1 - pos_idx
                weights = coef[pos_idx] - coef[neg_idx]
            else:
                return None
            pos_top = np.argsort(weights)[-limit:][::-1]
            neg_top = np.argsort(weights)[:limit]
            return {
                self._positive_label: [
                    (str(names[i]), round(float(weights[i]), 4)) for i in pos_top
                ],
                "negative": [(str(names[i]), round(float(weights[i]), 4)) for i in neg_top],
            }
        except Exception:
            return None

    def save(self, directory: str | Path, *, preferred_format: str = "joblib") -> tuple[str, str]:
        """Save pipeline to directory.

        Uses ``joblib`` (compress=3) by default because ``skops`` becomes very slow
        on large (100k+ entry) TF-IDF vocabulary dicts; ``skops`` remains supported
        when explicitly requested via ``preferred_format="skops"``.

        Returns (filename, format_name).
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        if preferred_format == "skops":
            skops_path = out_dir / "model.skops"
            try:
                sio.dump(self._pipeline, skops_path)
                untrusted = sio.get_untrusted_types(file=skops_path)
                sio.load(skops_path, trusted=untrusted)
                return skops_path.name, "skops"
            except Exception:
                if skops_path.exists():
                    skops_path.unlink()
        joblib_path = out_dir / "model.joblib"
        joblib.dump(self._pipeline, joblib_path, compress=3)
        return joblib_path.name, "joblib"

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        serialization_format: str,
        backend_name: str,
        labels: tuple[str, ...],
        positive_label: str,
    ) -> TfidfLinearBackend:
        if serialization_format == "skops":
            untrusted = sio.get_untrusted_types(file=path)
            safe_types = [t for t in untrusted if t.startswith(("sklearn.", "numpy.", "scipy."))]
            if len(safe_types) != len(untrusted):
                raise ValueError(f"Refusing to load unexpected untrusted types: {untrusted}")
            pipeline = sio.load(path, trusted=safe_types)
        elif serialization_format == "joblib":
            pipeline = joblib.load(path)
        else:
            raise ValueError(f"Unsupported serialization format: {serialization_format!r}")
        return cls(
            backend_name=backend_name,
            labels=labels,
            positive_label=positive_label,
            pipeline=pipeline,
        )
