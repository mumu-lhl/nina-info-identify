"""Dual-path TF-IDF + linear classifiers with safe skops serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import skops.io as sio
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SUPPORTED_BACKENDS = ("logreg", "linear_svc_cal", "complement_nb", "sgd_logreg")


def _build_vectorizer(
    *,
    max_char_features: int = 120_000,
    max_word_features: int = 80_000,
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> FeatureUnion:
    """Create a pure-sklearn multilingual char + word TF-IDF union.

    Uses float32 matrices to keep RAM footprint small on CPU-only 4c8g hosts,
    and avoids custom Python callables so skops serialization works cleanly.
    """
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


def _build_estimator(backend_name: str, *, seed: int = 42) -> Any:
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
    """Traditional ML backend wrapping a dual-path TF-IDF + linear pipeline."""

    def __init__(
        self,
        backend_name: str,
        labels: tuple[str, ...],
        positive_label: str,
        *,
        max_char_features: int = 120_000,
        max_word_features: int = 80_000,
        min_df: int = 2,
        seed: int = 42,
        pipeline: Pipeline | None = None,
    ) -> None:
        if positive_label not in labels:
            raise ValueError(f"positive_label {positive_label!r} not in labels {labels!r}")
        self._name = backend_name
        self._labels = labels
        self._positive_label = positive_label
        self._seed = seed
        self._max_char_features = max_char_features
        self._max_word_features = max_word_features
        self._min_df = min_df
        self._pipeline = pipeline or Pipeline(
            steps=[
                (
                    "features",
                    _build_vectorizer(
                        max_char_features=max_char_features,
                        max_word_features=max_word_features,
                        min_df=min_df,
                    ),
                ),
                ("clf", _build_estimator(backend_name, seed=seed)),
            ]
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
            "max_char_features": self._max_char_features,
            "max_word_features": self._max_word_features,
            "char_ngram_range": [2, 4],
            "word_ngram_range": [1, 2],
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
        if clf is None or features is None or not hasattr(clf, "coef_"):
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

    def save(self, directory: str | Path) -> tuple[str, str]:
        """Save pipeline using skops (preferred) with joblib fallback.

        Returns (filename, format_name).
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        skops_path = out_dir / "model.skops"
        try:
            sio.dump(self._pipeline, skops_path)
            # Smoke-verify trusted types on reload so inference never fails later.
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
            # Allow sklearn/numpy types from our own locally generated artifact.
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
