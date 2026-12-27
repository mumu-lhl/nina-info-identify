"""Composable hybrid feature wrapper combining sparse text, pinyin, and model2vec."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from nina.models.semantic import encode_model2vec
from nina.zh import normalize_zh_batch, pinyin_batch


class HybridPipeline:
    """Self-contained inference wrapper for zh-norm / pinyin / model2vec / sparse fusion."""

    def __init__(
        self,
        *,
        estimator: Any,
        sparse_vectorizer: Any | None = None,
        pinyin_vectorizer: Any | None = None,
        use_zh_norm: bool = False,
        use_pinyin: bool = False,
        model2vec_name: str | None = None,
        model2vec_weight: float = 1.0,
        max_chars: int = 0,
        embedding_max_chars: int = 2000,
    ) -> None:
        self.estimator = estimator
        self.sparse_vectorizer = sparse_vectorizer
        self.pinyin_vectorizer = pinyin_vectorizer
        self.use_zh_norm = use_zh_norm
        self.use_pinyin = use_pinyin
        self.model2vec_name = model2vec_name
        self.model2vec_weight = model2vec_weight
        self.max_chars = max_chars
        self.embedding_max_chars = embedding_max_chars

    @property
    def classes_(self) -> Any:
        return self.estimator.classes_

    def _transform(self, texts: list[str]) -> Any:
        clipped = [
            t[: self.max_chars] if self.max_chars > 0 and len(t) > self.max_chars else t
            for t in texts
        ]
        workers = -1 if len(clipped) >= 4000 else 1
        work = normalize_zh_batch(clipped, n_jobs=workers) if self.use_zh_norm else clipped
        blocks: list[Any] = []
        if self.sparse_vectorizer is not None:
            blocks.append(self.sparse_vectorizer.transform(work))
        if self.use_pinyin and self.pinyin_vectorizer is not None:
            py_texts = pinyin_batch(work, n_jobs=workers)
            blocks.append(self.pinyin_vectorizer.transform(py_texts))
        if self.model2vec_name:
            emb = encode_model2vec(
                work,
                model_name=self.model2vec_name,
                max_chars=self.embedding_max_chars,
            )
            if self.model2vec_weight != 1.0:
                emb = emb * np.float32(self.model2vec_weight)
            if len(blocks) == 0:
                return emb
            blocks.append(csr_matrix(emb, dtype=np.float32))
        if len(blocks) == 1:
            return blocks[0]
        return hstack(blocks, format="csr", dtype=np.float32)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        feats = self._transform(texts)
        return np.asarray(self.estimator.predict_proba(feats))

    def save(self, directory: Path) -> tuple[str, str]:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.joblib"
        joblib.dump(self, path, compress=3)
        return path.name, "joblib"
