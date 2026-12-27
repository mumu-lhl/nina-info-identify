"""ctypes binding to the optional Zig n-gram CSR hashing library."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

_DEFAULT_LIB_PATH = Path(__file__).with_name("libnina_vec.so")


class _NinaCsrResult(ctypes.Structure):
    _fields_ = [
        ("indptr", ctypes.POINTER(ctypes.c_int64)),
        ("indices", ctypes.POINTER(ctypes.c_int32)),
        ("values", ctypes.POINTER(ctypes.c_float)),
        ("nnz", ctypes.c_uint64),
        ("num_docs", ctypes.c_uint64),
        ("n_features", ctypes.c_uint64),
        ("indptr_cap", ctypes.c_uint64),
        ("data_cap", ctypes.c_uint64),
    ]


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _load_zig_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    path = (lib_path or _DEFAULT_LIB_PATH).resolve()
    key = str(path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    if not path.exists():
        raise FileNotFoundError(
            f"Zig library not found at {path}. Build it with `nina build-native`."
        )
    lib = ctypes.CDLL(key)
    lib.nina_version.argtypes = []
    lib.nina_version.restype = ctypes.c_uint32
    lib.nina_free_csr.argtypes = [ctypes.POINTER(_NinaCsrResult)]
    lib.nina_free_csr.restype = None
    lib.nina_hash_batch.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_NinaCsrResult),
    ]
    lib.nina_hash_batch.restype = ctypes.c_int
    _LIB_CACHE[key] = lib
    return lib


def is_zig_available(lib_path: Path | None = None) -> bool:
    """Return True if libnina_vec.so is built and loadable."""
    path = lib_path or _DEFAULT_LIB_PATH
    if not path.exists():
        return False
    try:
        lib = _load_zig_lib(path)
        return int(lib.nina_version()) >= 1
    except Exception:
        return False


def build_zig_library() -> Path:
    """Compile native/nina_vec/src/main.zig into src/nina/models/libnina_vec.so."""
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "native" / "nina_vec" / "build.sh"
    if not script.exists():
        raise FileNotFoundError(f"Zig build script not found at {script}")
    subprocess.run(["bash", str(script)], check=True)
    _LIB_CACHE.clear()
    return _DEFAULT_LIB_PATH


def hash_batch_to_csr(
    texts: list[str],
    *,
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    char_features: int = 2**19,
    word_features: int = 2**18,
    max_chars: int = 0,
    n_jobs: int = -1,
) -> csr_matrix:
    """Encode a batch of texts into a canonical sorted CSR count matrix via Zig."""
    num_docs = len(texts)
    n_features = char_features + word_features
    if num_docs == 0:
        return csr_matrix((0, n_features), dtype=np.float32)

    encoded = [t.encode("utf-8") for t in texts]
    blob = b"".join(encoded)
    offsets = np.empty(num_docs + 1, dtype=np.uint64)
    offsets[0] = 0
    lengths = np.fromiter((len(b) for b in encoded), dtype=np.uint64, count=num_docs)
    np.cumsum(lengths, out=offsets[1:])

    lib = _load_zig_lib()
    res = _NinaCsrResult()
    num_threads = 0 if n_jobs <= 0 else int(n_jobs)
    offsets_ptr = offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    rc = lib.nina_hash_batch(
        blob if blob else b"",
        len(blob),
        offsets_ptr,
        num_docs,
        int(char_ngram_range[0]),
        int(char_ngram_range[1]),
        int(char_features),
        int(word_ngram_range[0]),
        int(word_ngram_range[1]),
        int(word_features),
        int(max_chars),
        num_threads,
        ctypes.byref(res),
    )
    if rc != 0:
        lib.nina_free_csr(ctypes.byref(res))
        raise RuntimeError(f"nina_hash_batch failed with error code {rc}")

    try:
        nnz = int(res.nnz)
        indptr = np.ctypeslib.as_array(res.indptr, shape=(num_docs + 1,)).copy()
        if nnz > 0:
            indices = np.ctypeslib.as_array(res.indices, shape=(nnz,)).copy()
            values = np.ctypeslib.as_array(res.values, shape=(nnz,)).copy()
        else:
            indices = np.empty(0, dtype=np.int32)
            values = np.empty(0, dtype=np.float32)
    finally:
        lib.nina_free_csr(ctypes.byref(res))

    mat = csr_matrix((values, indices, indptr), shape=(num_docs, n_features), dtype=np.float32)
    mat.has_sorted_indices = True
    return mat


class ZigHashingVectorizer(TransformerMixin, BaseEstimator):
    """scikit-learn compatible wrapper around the multi-threaded Zig n-gram CSR hasher."""

    def __init__(
        self,
        char_ngram_range: tuple[int, int] = (2, 4),
        word_ngram_range: tuple[int, int] = (1, 2),
        char_features: int = 2**19,
        word_features: int = 2**18,
        max_chars: int = 0,
        n_jobs: int = -1,
    ) -> None:
        self.char_ngram_range = char_ngram_range
        self.word_ngram_range = word_ngram_range
        self.char_features = char_features
        self.word_features = word_features
        self.max_chars = max_chars
        self.n_jobs = n_jobs

    def fit(self, X: list[str], y: Any = None) -> ZigHashingVectorizer:
        return self

    def transform(self, X: list[str]) -> csr_matrix:
        texts = X if isinstance(X, list) else list(X)
        return hash_batch_to_csr(
            texts,
            char_ngram_range=self.char_ngram_range,
            word_ngram_range=self.word_ngram_range,
            char_features=self.char_features,
            word_features=self.word_features,
            max_chars=self.max_chars,
            n_jobs=self.n_jobs,
        )
