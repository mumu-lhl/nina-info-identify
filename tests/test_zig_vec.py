"""Tests for the Zig native n-gram CSR hashing library and sklearn wrapper."""

from pathlib import Path

import numpy as np
import pytest

from nina.datasets.prepare import write_jsonl
from nina.models.zig_vec import (
    hash_batch_to_csr,
    is_zig_available,
    tfidf_fit_vocab,
    tfidf_transform_csr,
    zig_pinyin_batch,
    zig_zh_norm_batch,
)
from nina.predict import NinaPredictor
from nina.tasks import get_task
from nina.train import train_task
from nina.types import DatasetRecord

pytestmark = pytest.mark.skipif(not is_zig_available(), reason="libnina_native.so not built")


def _synthetic_splits() -> dict[str, list[DatasetRecord]]:
    groups = (
        [
            (
                f"恭喜您中奖 __money__ 点击 __url__ 免费领取 联系客服 __phone__ 批次 {i}",
                "spam",
                "zh",
            )
            for i in range(25)
        ]
        + [
            (f"你好，明天上午会议室讨论项目进度，请记得带资料，编号 {i}", "ham", "zh")
            for i in range(25)
        ]
        + [
            (f"winner claim free prize cash __money__ click __url__ now urgent {i}", "spam", "en")
            for i in range(25)
        ]
        + [
            (f"hi team attached are the meeting notes from yesterday review item {i}", "ham", "en")
            for i in range(25)
        ]
    )
    records = [
        DatasetRecord(id=f"r-{i}", text=t, label=lbl, source="syn", domain="sms", language=lang)
        for i, (t, lbl, lang) in enumerate(groups)
    ]
    return {
        "train": [r for i, r in enumerate(records) if i % 5 not in (0, 1)],
        "val": [r for i, r in enumerate(records) if i % 5 == 0],
        "test": [r for i, r in enumerate(records) if i % 5 == 1],
    }


def test_zig_csr_canonical_and_deterministic_across_threads() -> None:
    texts = [
        "",
        "恭喜您中奖50000元，点击 __url__ 领取福利",
        "hello world meeting notes __subject__ urgent",
        "中英混杂 Special Offer 今日折扣 __money__ __phone__",
        "a",
    ] * 150

    m1 = hash_batch_to_csr(
        texts,
        char_ngram_range=(2, 4),
        word_ngram_range=(1, 2),
        char_features=2**16,
        word_features=2**15,
        n_jobs=1,
    )
    m4 = hash_batch_to_csr(
        texts,
        char_ngram_range=(2, 4),
        word_ngram_range=(1, 2),
        char_features=2**16,
        word_features=2**15,
        n_jobs=4,
    )
    assert m1.shape == (len(texts), 2**16 + 2**15)
    assert m1.dtype == np.float32
    assert m1.has_sorted_indices
    # Empty doc row must have zero nnz.
    assert m1.indptr[0] == m1.indptr[1]
    # Single-char doc with char_min=2 has only 1 word unigram.
    assert (m1.indptr[5] - m1.indptr[4]) == 1
    # Multi-threaded result must be bit-for-bit identical to single-threaded.
    assert np.array_equal(m1.indptr, m4.indptr)
    assert np.array_equal(m1.indices, m4.indices)
    assert np.array_equal(m1.data, m4.data)


def test_zig_hashing_train_save_load_predict(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    artifacts_root = tmp_path / "artifacts"
    cache_root = tmp_path / "cache"
    for split, recs in _synthetic_splits().items():
        write_jsonl(processed_root / "spam" / f"{split}.jsonl", recs)

    run_dir = train_task(
        get_task("spam"),
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        vectorizer_kind="zig_hashing",
        char_ngram_range=(2, 4),
        hashing_features=2**14,
        backends=("logreg",),
        n_jobs=2,
        log=lambda _msg: None,
    )
    predictor = NinaPredictor.from_run(run_dir)
    assert predictor.predict_one("恭喜中奖 5000元 点击 https://win.example.com").label == "spam"
    assert predictor.predict_one("明天上午会议讨论项目进度，请带好资料").label == "ham"


def test_zig_true_tfidf_min_df_l2_norm_and_determinism() -> None:
    assert is_zig_available(min_version=2)
    texts = [
        "恭喜您中奖 免费领取 点击链接 领取奖品",
        "恭喜您中奖 免费领取 联系客服 领取现金",
        "明天上午开会讨论项目进度 请带好资料",
        "明天上午开会讨论需求评审 请准时参加",
        "独一无二的罕见词汇 xyzzyqwerty",
    ] * 120
    vh1, vi1 = tfidf_fit_vocab(texts, char_ngram_range=(2, 4), min_df=5, max_features=200, n_jobs=1)
    vh4, vi4 = tfidf_fit_vocab(texts, char_ngram_range=(2, 4), min_df=5, max_features=200, n_jobs=4)
    assert 0 < len(vh1) <= 200
    assert np.array_equal(vh1, vh4)
    assert np.array_equal(vi1, vi4)

    m1 = tfidf_transform_csr(texts, vh1, vi1, char_ngram_range=(2, 4), n_jobs=1)
    m4 = tfidf_transform_csr(texts, vh4, vi4, char_ngram_range=(2, 4), n_jobs=4)
    assert m1.has_sorted_indices
    assert np.array_equal(m1.indptr, m4.indptr)
    assert np.array_equal(m1.indices, m4.indices)
    assert np.allclose(m1.data, m4.data, atol=1e-6)
    # Every non-empty row should be L2 normalized to ~1.0.
    norms = np.sqrt(np.asarray(m1.multiply(m1).sum(axis=1)).ravel())
    nonzero = norms > 0
    assert np.allclose(norms[nonzero], 1.0, atol=1e-5)


def test_zig_tfidf_train_save_load_predict(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    artifacts_root = tmp_path / "artifacts"
    cache_root = tmp_path / "cache"
    for split, recs in _synthetic_splits().items():
        write_jsonl(processed_root / "spam" / f"{split}.jsonl", recs)

    run_dir = train_task(
        get_task("spam"),
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        vectorizer_kind="zig_tfidf",
        char_ngram_range=(2, 4),
        min_df=2,
        backends=("logreg",),
        n_jobs=2,
        log=lambda _msg: None,
    )
    predictor = NinaPredictor.from_run(run_dir)
    assert predictor.predict_one("恭喜中奖 5000元 点击 https://win.example.com").label == "spam"
    assert predictor.predict_one("明天上午会议讨论项目进度，请带好资料").label == "ham"


def test_zig_zh_norm_and_pinyin_equivalence_and_determinism() -> None:
    assert is_zig_available(min_version=3)
    texts = [
        "免費領取①萬·元",
        "加薇信联系我们",
        "加微信联系我们",
        "Hello world 123",
        "",
    ] * 150
    zn1 = zig_zh_norm_batch(texts, n_jobs=1)
    zn4 = zig_zh_norm_batch(texts, n_jobs=4)
    assert zn1 == zn4
    assert zn1[0] == "免费领取1万元"
    assert zn1[3] == "Hello world 123"
    assert zn1[4] == ""

    py1 = zig_pinyin_batch(texts, n_jobs=1)
    py4 = zig_pinyin_batch(texts, n_jobs=4)
    assert py1 == py4
    # Homophones must map identically to the same pinyin string.
    assert py1[1] == py1[2]
    assert "wei xin" in py1[1]
    assert py1[3] == ""
