"""Optional static multilingual embeddings via model2vec (Rust backend)."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_MODEL2VEC_NAME = "minishlab/potion-multilingual-128M"
_MODEL_CACHE: dict[str, Any] = {}


def load_model2vec(model_name: str = DEFAULT_MODEL2VEC_NAME) -> Any:
    """Lazily load and cache a pretrained StaticModel."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        from model2vec import StaticModel
    except ImportError as exc:
        raise ImportError(
            "Semantic embeddings require `model2vec`. Install with: uv sync --extra semantic"
        ) from exc
    model = StaticModel.from_pretrained(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def encode_model2vec(
    texts: list[str],
    *,
    model_name: str = DEFAULT_MODEL2VEC_NAME,
    max_chars: int = 2000,
    batch_size: int = 1024,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    clipped = [t[:max_chars] if max_chars > 0 and len(t) > max_chars else t for t in texts]
    model = load_model2vec(model_name)
    emb = np.asarray(model.encode(clipped, batch_size=batch_size), dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return emb / norms
