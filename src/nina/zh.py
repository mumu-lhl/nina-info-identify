"""Optional Chinese normalization (t2s + confusables) and pinyin feature channel."""

from __future__ import annotations

import os
import re
from typing import Any

import joblib

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
# Remove filler punctuation commonly inserted between CJK chars to evade n-grams.
_CJK_NOISE_BETWEEN_RE = re.compile(
    r"(?<=[\u3400-\u4dbf\u4e00-\u9fff])[·•‧․∙・*_~`|/\\^—–\-+=★☆◆◇■□●○❤♥🔥💰🎁]{1,3}"
    r"(?=[\u3400-\u4dbf\u4e00-\u9fff])"
)
_CONFUSABLE_MAP = str.maketrans(
    {
        "〇": "0",
        "零": "0",
        "壹": "1",
        "贰": "2",
        "叁": "3",
        "肆": "4",
        "伍": "5",
        "陆": "6",
        "柒": "7",
        "捌": "8",
        "玖": "9",
        "①": "1",
        "②": "2",
        "③": "3",
        "④": "4",
        "⑤": "5",
        "⑥": "6",
        "⑦": "7",
        "⑧": "8",
        "⑨": "9",
        "⑩": "10",
    }
)

_OPENCC_T2S: Any | None = None


def _get_opencc() -> Any:
    global _OPENCC_T2S
    if _OPENCC_T2S is None:
        try:
            from opencc import OpenCC
        except ImportError as exc:
            raise ImportError(
                "Chinese normalization requires `opencc-python-reimplemented`. "
                "Install with: uv sync --extra zh"
            ) from exc
        _OPENCC_T2S = OpenCC("t2s")
    return _OPENCC_T2S


def _get_pinyin_fn() -> Any:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise ImportError(
            "Pinyin features require `pypinyin`. Install with: uv sync --extra zh"
        ) from exc
    return lambda s: lazy_pinyin(s, style=Style.NORMAL, errors="ignore")


def normalize_zh_text(text: str) -> str:
    """Convert traditional Chinese to simplified and fold common evasion markers."""
    if not text:
        return text
    has_non_ascii = any(ord(ch) > 127 for ch in text)
    if not has_non_ascii:
        return text
    cc = _get_opencc()
    out = cc.convert(text)
    out = out.translate(_CONFUSABLE_MAP)
    out = _CJK_NOISE_BETWEEN_RE.sub("", out)
    return out


def text_to_pinyin(text: str) -> str:
    """Extract toneless space-separated pinyin for CJK runs in text.

    Non-CJK text is skipped so the pinyin channel focuses purely on Chinese
    phonetic similarity (e.g., ``加薇信`` and ``加微信`` both map to ``jia wei xin``).
    """
    runs = _CJK_RUN_RE.findall(text)
    if not runs:
        return ""
    pinyin_fn = _get_pinyin_fn()
    tokens: list[str] = []
    for run in runs:
        tokens.extend(t for t in pinyin_fn(run) if t)
    return " ".join(tokens)


def normalize_zh_batch(texts: list[str], *, n_jobs: int = -1) -> list[str]:
    """Batch traditional-to-simplified + confusable folding (Zig v3 fast path)."""
    if not texts:
        return []
    from nina.models.zig_vec import is_zig_available, zig_zh_norm_batch

    if is_zig_available(min_version=3):
        return zig_zh_norm_batch(texts, n_jobs=n_jobs)
    _get_opencc()
    workers = os.cpu_count() or 1 if n_jobs == -1 else max(1, n_jobs)
    if workers <= 1 or len(texts) < 4000:
        return [normalize_zh_text(t) for t in texts]
    step = max(1, (len(texts) + workers - 1) // workers)
    chunks = [texts[i : i + step] for i in range(0, len(texts), step)]
    results = joblib.Parallel(n_jobs=workers, prefer="processes")(
        joblib.delayed(_normalize_chunk)(chunk) for chunk in chunks
    )
    out: list[str] = []
    for part in results:
        out.extend(part)
    return out


def _normalize_chunk(chunk: list[str]) -> list[str]:
    return [normalize_zh_text(t) for t in chunk]


def pinyin_batch(texts: list[str], *, n_jobs: int = -1) -> list[str]:
    """Batch conversion of CJK text runs into toneless pinyin strings (Zig v3 fast path)."""
    if not texts:
        return []
    from nina.models.zig_vec import is_zig_available, zig_pinyin_batch

    if is_zig_available(min_version=3):
        return zig_pinyin_batch(texts, n_jobs=n_jobs)
    _get_pinyin_fn()
    workers = os.cpu_count() or 1 if n_jobs == -1 else max(1, n_jobs)
    if workers <= 1 or len(texts) < 4000:
        return [text_to_pinyin(t) for t in texts]
    step = max(1, (len(texts) + workers - 1) // workers)
    chunks = [texts[i : i + step] for i in range(0, len(texts), step)]
    results = joblib.Parallel(n_jobs=workers, prefer="processes")(
        joblib.delayed(_pinyin_chunk)(chunk) for chunk in chunks
    )
    out: list[str] = []
    for part in results:
        out.extend(part)
    return out


def _pinyin_chunk(chunk: list[str]) -> list[str]:
    return [text_to_pinyin(t) for t in chunk]
