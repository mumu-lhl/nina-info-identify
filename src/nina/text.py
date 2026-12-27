"""Lightweight multilingual text normalization and language bucketing."""

from __future__ import annotations

import html
import re
import unicodedata

# Strip script/style blocks before generic HTML tags.
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()\[\]{}，。；：、！？]+|"
    r"\b[a-z0-9][a-z0-9\-]*\.(?:com|cn|net|org|io|vip|cc|top|xyz|info|biz|me|co|uk|ru|jp|tk|ml)"
    r"(?:/[^\s<>\"'()\[\]{}，。；：、！？]*)?",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s\-]?)?(?:1[3-9]\d{9}|\d{3,4}[\-\s]\d{7,8}|\d{7,15})(?!\d)"
)
_MONEY_RE = re.compile(
    r"(?:[¥￥$€£]|RMB|USD|CNY)\s*\d+(?:[.,]\d+)?(?:\s*[万亿元块kKmM])?|"
    r"\d+(?:[.,]\d+)?\s*(?:万元|亿元|元|块钱|美元|英镑|欧元|美金|人民币)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def strip_html(text: str) -> str:
    """Remove HTML scripts, styles, and tags, unescaping entities."""
    if "<" not in text and "&" not in text:
        return text
    cleaned = _SCRIPT_STYLE_RE.sub(" ", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return html.unescape(cleaned)


def normalize_text(text: str, subject: str = "", *, max_chars: int = 8000) -> str:
    """Normalize text for multilingual classification.

    Replaces high-entropy entities (URLs, emails, phone numbers, currency amounts,
    long standalone numbers) with stable placeholder tokens while keeping CJK, Latin,
    punctuation cues, and case-folded semantics intact.
    """
    combined = f"__subject__ {subject}\n{text}" if subject.strip() else text
    if len(combined) > max_chars:
        combined = combined[:max_chars]

    # NFKC folds full-width digits/letters often used to evade spam filters.
    out = unicodedata.normalize("NFKC", combined)
    out = _ZERO_WIDTH_RE.sub("", out)
    out = strip_html(out)
    out = _EMAIL_RE.sub(" __email__ ", out)
    out = _URL_RE.sub(" __url__ ", out)
    out = _MONEY_RE.sub(" __money__ ", out)
    out = _PHONE_RE.sub(" __phone__ ", out)
    out = _NUMBER_RE.sub(" __num__ ", out)
    out = out.lower()
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def detect_language(text: str) -> str:
    """Fast heuristic bucket: 'zh', 'en', 'mixed', or 'other'."""
    sample = text[:2000]
    cjk_count = len(_CJK_RE.findall(sample))
    latin_count = len(_LATIN_RE.findall(sample))

    total = cjk_count + latin_count
    if total == 0:
        return "other"

    cjk_ratio = cjk_count / total
    if cjk_ratio >= 0.70:
        return "zh"
    if cjk_ratio <= 0.15:
        return "en"
    return "mixed"


def dedup_key(normalized_text: str) -> str:
    """Compact key for exact/near-whitespace deduplication."""
    return _WHITESPACE_RE.sub("", normalized_text.lower())
