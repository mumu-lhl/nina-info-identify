"""End-to-end tests for training, persistence, threshold selection, and prediction."""

from pathlib import Path

import numpy as np

from nina.cli import main as cli_main
from nina.datasets.prepare import write_jsonl
from nina.eval import select_recommended_threshold
from nina.predict import NinaPredictor
from nina.tasks import get_task
from nina.train import train_task
from nina.types import DatasetRecord


def _make_synthetic_records() -> dict[str, list[DatasetRecord]]:
    zh_spam = [
        f"恭喜您中奖 __money__ 点击 __url__ 免费领取 联系客服 __phone__ 批次 {i}" for i in range(30)
    ]
    zh_ham = [f"你好，明天上午会议室讨论项目进度，请记得带资料，编号 {i}" for i in range(30)]
    en_spam = [
        f"winner claim free prize cash __money__ click __url__ now urgent {i}" for i in range(30)
    ]
    en_ham = [
        f"hi team attached are the meeting notes from yesterday review item {i}" for i in range(30)
    ]

    def build(
        items: list[str], label: str, lang: str, src: str, prefix: str
    ) -> list[DatasetRecord]:
        return [
            DatasetRecord(
                id=f"{prefix}-{i}",
                text=t,
                label=label,
                source=src,
                domain="sms",
                language=lang,
            )
            for i, t in enumerate(items)
        ]

    all_recs = (
        build(zh_spam, "spam", "zh", "zh_syn", "zs")
        + build(zh_ham, "ham", "zh", "zh_syn", "zh")
        + build(en_spam, "spam", "en", "en_syn", "es")
        + build(en_ham, "ham", "en", "en_syn", "eh")
    )
    return {
        "train": [r for i, r in enumerate(all_recs) if i % 5 not in (0, 1)],
        "val": [r for i, r in enumerate(all_recs) if i % 5 == 0],
        "test": [r for i, r in enumerate(all_recs) if i % 5 == 1],
    }


def test_threshold_selection_prefers_high_precision() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.55, 0.7, 0.8, 0.9])
    thr, strategy = select_recommended_threshold(y_true, scores, target_precision=0.98)
    assert strategy == "precision_ge_98"
    assert thr >= 0.65


def test_train_save_load_predict_roundtrip(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    artifacts_root = tmp_path / "artifacts"
    splits = _make_synthetic_records()
    for split, recs in splits.items():
        write_jsonl(processed_root / "spam" / f"{split}.jsonl", recs)

    task = get_task("spam")
    run_dir = train_task(
        task,
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        backends=("logreg", "complement_nb"),
        target_precision=0.95,
        seed=42,
        log=lambda _msg: None,
    )
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "eval_report.json").exists()

    predictor = NinaPredictor.from_task("spam", artifacts_root=artifacts_root)
    spam_pred = predictor.predict_one("恭喜中奖 5000元 点击 https://win.example.com")
    ham_pred = predictor.predict_one("明天上午会议讨论项目进度，请带好资料")
    assert spam_pred.label == "spam"
    assert ham_pred.label == "ham"

    rc = cli_main(
        [
            "predict",
            "--task",
            "spam",
            "--artifacts-dir",
            str(artifacts_root),
            "--text",
            "URGENT claim your free cash prize at http://scam.example.com",
            "--json",
        ]
    )
    assert rc == 0


def test_feature_cache_and_hashing_vectorizer(tmp_path: Path) -> None:
    import json

    processed_root = tmp_path / "processed"
    artifacts_root = tmp_path / "artifacts"
    cache_root = tmp_path / "cache"
    splits = _make_synthetic_records()
    for split, recs in splits.items():
        write_jsonl(processed_root / "spam" / f"{split}.jsonl", recs)

    task = get_task("spam")
    # First run populates cache with hashing vectorizer (char 2,3 + max_chars).
    run1 = train_task(
        task,
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        vectorizer_kind="hashing",
        char_ngram_range=(2, 3),
        max_chars=500,
        hashing_features=2**12,
        backends=("logreg",),
        n_jobs=1,
        log=lambda _msg: None,
    )
    report1 = json.loads((run1 / "eval_report.json").read_text(encoding="utf-8"))
    assert report1["cache_hit"] is False
    assert report1["vectorizer_kind"] == "hashing"

    # Second run reuses cached sparse matrices.
    run2 = train_task(
        task,
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        vectorizer_kind="hashing",
        char_ngram_range=(2, 3),
        max_chars=500,
        hashing_features=2**12,
        backends=("sgd_logreg",),
        n_jobs=1,
        log=lambda _msg: None,
    )
    report2 = json.loads((run2 / "eval_report.json").read_text(encoding="utf-8"))
    assert report2["cache_hit"] is True

    predictor = NinaPredictor.from_run(run2)
    assert predictor.predict_one("恭喜中奖 5000元 点击 https://win.example.com").label == "spam"
    assert predictor.predict_one("明天上午会议讨论项目进度，请带好资料").label == "ham"
