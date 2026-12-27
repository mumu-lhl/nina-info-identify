"""Unit tests for text normalization and language bucketing."""

from nina.text import dedup_key, detect_language, normalize_text


def test_normalize_replaces_entities_and_folds_fullwidth() -> None:
    raw = (
        "<b>免费领取￥５０００元</b> 点击 https://spam.example.com/win "
        "或致电 13800138000 发邮件 a@b.com"
    )
    out = normalize_text(raw)
    assert "<b>" not in out
    assert "__money__" in out
    assert "__url__" in out
    assert "__phone__" in out
    assert "__email__" in out
    assert "免费领取" in out


def test_normalize_includes_subject() -> None:
    out = normalize_text("See attached invoice.", subject="Urgent Payment")
    assert out.startswith("__subject__ urgent payment")
    assert "see attached invoice" in out


def test_detect_language_buckets() -> None:
    assert detect_language("这是一段纯中文测试短信内容") == "zh"
    assert detect_language("This is a purely English email message") == "en"
    assert detect_language("点击查看 Special Offer 今日限时折扣 sale now") == "mixed"
    assert detect_language("123456 !!!") == "other"


def test_dedup_key_ignores_whitespace_and_case() -> None:
    assert dedup_key("Hello   World") == dedup_key("hello\nworld")
