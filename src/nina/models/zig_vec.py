"""ctypes binding to the optional Zig n-gram CSR hashing and true TF-IDF library."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

_DEFAULT_LIB_PATH = Path(__file__).with_name("libnina_native.so")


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


class _NinaVocabResult(ctypes.Structure):
    _fields_ = [
        ("hashes", ctypes.POINTER(ctypes.c_uint64)),
        ("idf", ctypes.POINTER(ctypes.c_float)),
        ("size", ctypes.c_uint64),
        ("cap", ctypes.c_uint64),
    ]


class _NinaTextBatchResult(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("offsets", ctypes.POINTER(ctypes.c_uint64)),
        ("data_len", ctypes.c_uint64),
        ("num_docs", ctypes.c_uint64),
        ("data_cap", ctypes.c_uint64),
        ("offsets_cap", ctypes.c_uint64),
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

    if int(lib.nina_version()) >= 2:
        lib.nina_free_vocab.argtypes = [ctypes.POINTER(_NinaVocabResult)]
        lib.nina_free_vocab.restype = None
        lib.nina_tfidf_fit_vocab.argtypes = [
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
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_NinaVocabResult),
        ]
        lib.nina_tfidf_fit_vocab.restype = ctypes.c_int
        lib.nina_tfidf_transform.argtypes = [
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
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(_NinaCsrResult),
        ]
        lib.nina_tfidf_transform.restype = ctypes.c_int

    if int(lib.nina_version()) >= 3:
        lib.nina_free_text_batch.argtypes = [ctypes.POINTER(_NinaTextBatchResult)]
        lib.nina_free_text_batch.restype = None
        for fn_name in ("nina_zh_norm_batch", "nina_pinyin_batch"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.POINTER(_NinaTextBatchResult),
            ]
            fn.restype = ctypes.c_int

    _LIB_CACHE[key] = lib
    return lib


def is_zig_available(lib_path: Path | None = None, *, min_version: int = 1) -> bool:
    """Return True if libnina_vec.so is built and meets min_version."""
    path = lib_path or _DEFAULT_LIB_PATH
    if not path.exists():
        return False
    try:
        lib = _load_zig_lib(path)
        return int(lib.nina_version()) >= min_version
    except Exception:
        return False


def build_zig_library() -> Path:
    """Compile native/nina_native/src/main.zig into src/nina/models/libnina_native.so."""
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "native" / "nina_native" / "build.sh"
    if not script.exists():
        raise FileNotFoundError(f"Zig build script not found at {script}")
    subprocess.run(["bash", str(script)], check=True)
    _LIB_CACHE.clear()
    return _DEFAULT_LIB_PATH


def _pack_utf8_batch(texts: list[str]) -> tuple[bytes, np.ndarray]:
    num_docs = len(texts)
    encoded = [t.encode("utf-8") for t in texts]
    blob = b"".join(encoded)
    offsets = np.empty(num_docs + 1, dtype=np.uint64)
    offsets[0] = 0
    lengths = np.fromiter((len(b) for b in encoded), dtype=np.uint64, count=num_docs)
    np.cumsum(lengths, out=offsets[1:])
    return blob, offsets


def _csr_from_result(
    lib: ctypes.CDLL,
    res: _NinaCsrResult,
    num_docs: int,
    n_features: int,
) -> csr_matrix:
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

    blob, offsets = _pack_utf8_batch(texts)
    lib = _load_zig_lib()
    res = _NinaCsrResult()
    num_threads = 0 if n_jobs <= 0 else int(n_jobs)
    rc = lib.nina_hash_batch(
        blob if blob else b"",
        len(blob),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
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
    return _csr_from_result(lib, res, num_docs, n_features)


def tfidf_fit_vocab(
    texts: list[str],
    *,
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_features: int = 200_000,
    max_chars: int = 0,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a deterministic Zig true TF-IDF vocabulary (64-bit hashes + smooth IDF)."""
    num_docs = len(texts)
    if num_docs == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32)

    blob, offsets = _pack_utf8_batch(texts)
    lib = _load_zig_lib()
    if int(lib.nina_version()) < 2:
        raise RuntimeError(
            "libnina_native.so v2 required for true TF-IDF. Run `nina build-native`."
        )

    vocab = _NinaVocabResult()
    num_threads = 0 if n_jobs <= 0 else int(n_jobs)
    use_char = 1 if char_ngram_range[1] > 0 else 0
    use_word = 1 if word_ngram_range[1] > 0 else 0
    rc = lib.nina_tfidf_fit_vocab(
        blob if blob else b"",
        len(blob),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        num_docs,
        int(char_ngram_range[0]),
        int(char_ngram_range[1]),
        use_char,
        int(word_ngram_range[0]),
        int(word_ngram_range[1]),
        use_word,
        int(max_chars),
        int(min_df),
        int(max_features),
        num_threads,
        ctypes.byref(vocab),
    )
    if rc != 0:
        lib.nina_free_vocab(ctypes.byref(vocab))
        raise RuntimeError(f"nina_tfidf_fit_vocab failed with error code {rc}")

    try:
        size = int(vocab.size)
        if size == 0:
            hashes = np.empty(0, dtype=np.uint64)
            idf = np.empty(0, dtype=np.float32)
        else:
            hashes = np.ctypeslib.as_array(vocab.hashes, shape=(size,)).copy()
            idf = np.ctypeslib.as_array(vocab.idf, shape=(size,)).copy()
    finally:
        lib.nina_free_vocab(ctypes.byref(vocab))
    return hashes, idf


def tfidf_transform_csr(
    texts: list[str],
    vocab_hashes: np.ndarray,
    vocab_idf: np.ndarray,
    *,
    char_ngram_range: tuple[int, int] = (2, 4),
    word_ngram_range: tuple[int, int] = (1, 2),
    max_chars: int = 0,
    n_jobs: int = -1,
) -> csr_matrix:
    """Transform texts into L2-normalized sublinear TF-IDF CSR matrix via Zig."""
    num_docs = len(texts)
    vocab_size = len(vocab_hashes)
    if num_docs == 0 or vocab_size == 0:
        return csr_matrix((num_docs, vocab_size), dtype=np.float32)

    vh = np.ascontiguousarray(vocab_hashes, dtype=np.uint64)
    vi = np.ascontiguousarray(vocab_idf, dtype=np.float32)
    blob, offsets = _pack_utf8_batch(texts)
    lib = _load_zig_lib()
    res = _NinaCsrResult()
    num_threads = 0 if n_jobs <= 0 else int(n_jobs)
    use_char = 1 if char_ngram_range[1] > 0 else 0
    use_word = 1 if word_ngram_range[1] > 0 else 0
    rc = lib.nina_tfidf_transform(
        blob if blob else b"",
        len(blob),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        num_docs,
        int(char_ngram_range[0]),
        int(char_ngram_range[1]),
        use_char,
        int(word_ngram_range[0]),
        int(word_ngram_range[1]),
        use_word,
        int(max_chars),
        vh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        vi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vocab_size,
        num_threads,
        ctypes.byref(res),
    )
    if rc != 0:
        lib.nina_free_csr(ctypes.byref(res))
        raise RuntimeError(f"nina_tfidf_transform failed with error code {rc}")
    return _csr_from_result(lib, res, num_docs, vocab_size)


def _run_zh_text_batch(fn_name: str, texts: list[str], *, n_jobs: int = -1) -> list[str]:
    num_docs = len(texts)
    if num_docs == 0:
        return []
    lib = _load_zig_lib()
    if int(lib.nina_version()) < 3:
        raise RuntimeError(
            "libnina_native.so v3 required for Zig zh/pinyin. Run `nina build-native`."
        )
    blob, offsets = _pack_utf8_batch(texts)
    res = _NinaTextBatchResult()
    num_threads = 0 if n_jobs <= 0 else int(n_jobs)
    rc = getattr(lib, fn_name)(
        blob if blob else b"",
        len(blob),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        num_docs,
        num_threads,
        ctypes.byref(res),
    )
    if rc != 0:
        lib.nina_free_text_batch(ctypes.byref(res))
        raise RuntimeError(f"{fn_name} failed with error code {rc}")
    try:
        data_len = int(res.data_len)
        out_offsets = np.ctypeslib.as_array(res.offsets, shape=(num_docs + 1,)).copy()
        raw = bytes(np.ctypeslib.as_array(res.data, shape=(data_len,))) if data_len > 0 else b""
    finally:
        lib.nina_free_text_batch(ctypes.byref(res))
    return [
        raw[int(out_offsets[i]) : int(out_offsets[i + 1])].decode("utf-8", errors="replace")
        for i in range(num_docs)
    ]


def zig_zh_norm_batch(texts: list[str], *, n_jobs: int = -1) -> list[str]:
    """Convert traditional Chinese to simplified and fold evasion symbols via Zig."""
    return _run_zh_text_batch("nina_zh_norm_batch", texts, n_jobs=n_jobs)


def zig_pinyin_batch(texts: list[str], *, n_jobs: int = -1) -> list[str]:
    """Extract space-separated toneless pinyin for CJK characters via Zig."""
    return _run_zh_text_batch("nina_pinyin_batch", texts, n_jobs=n_jobs)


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


class ZigTfidfVectorizer(TransformerMixin, BaseEstimator):
    """scikit-learn compatible multi-threaded Zig true TF-IDF vectorizer.

    Uses exact document-frequency filtering (``min_df``), Top-K truncation
    (``max_features``), sublinear TF, smooth IDF, and L2 row normalization.
    """

    def __init__(
        self,
        char_ngram_range: tuple[int, int] = (2, 4),
        word_ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        max_features: int = 200_000,
        max_chars: int = 0,
        n_jobs: int = -1,
    ) -> None:
        self.char_ngram_range = char_ngram_range
        self.word_ngram_range = word_ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.max_chars = max_chars
        self.n_jobs = n_jobs
        self.vocab_hashes_: np.ndarray = np.empty(0, dtype=np.uint64)
        self.vocab_idf_: np.ndarray = np.empty(0, dtype=np.float32)

    def fit(self, X: list[str], y: Any = None) -> ZigTfidfVectorizer:
        texts = X if isinstance(X, list) else list(X)
        self.vocab_hashes_, self.vocab_idf_ = tfidf_fit_vocab(
            texts,
            char_ngram_range=self.char_ngram_range,
            word_ngram_range=self.word_ngram_range,
            min_df=self.min_df,
            max_features=self.max_features,
            max_chars=self.max_chars,
            n_jobs=self.n_jobs,
        )
        return self

    def transform(self, X: list[str]) -> csr_matrix:
        texts = X if isinstance(X, list) else list(X)
        return tfidf_transform_csr(
            texts,
            self.vocab_hashes_,
            self.vocab_idf_,
            char_ngram_range=self.char_ngram_range,
            word_ngram_range=self.word_ngram_range,
            max_chars=self.max_chars,
            n_jobs=self.n_jobs,
        )

    def fit_transform(self, X: list[str], y: Any = None, **fit_params: Any) -> csr_matrix:
        self.fit(X, y)
        return self.transform(X)
