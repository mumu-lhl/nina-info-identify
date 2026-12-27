"""Tests for zh normalization, pinyin channel, source weighting, and domain calibration."""

from pathlib import Path

from nina.cli import main as cli_main
from nina.datasets.prepare import write_jsonl
from nina.eval import compute_group_thresholds
from nina.predict import NinaPredictor
from nina.tasks import get_task
from nina.train import compute_source_weights, train_task
from nina.types import DatasetRecord
from nina.zh import normalize_zh_text, text_to_pinyin


def test_zh_normalization_and_pinyin_collapse_homophones() -> None:
    trad = normalize_zh_text("免費領取①萬·元")
    assert "免费领取" in trad
    assert "1万" in trad
    assert "·" not in trad

    py1 = text_to_pinyin("加薇信联系")
    py2 = text_to_pinyin("加微信联系")
    assert py1 == py2
    assert "wei xin" in py1


def test_source_weights_balance_skewed_sources() -> None:
    records = [
        DatasetRecord(id=f"big-{i}", text=f"m {i}", label="ham", source="big") for i in range(100)
    ] + [DatasetRecord(id=f"sml-{i}", text=f"s {i}", label="spam", source="sml") for i in range(10)]
    w = compute_source_weights(records, mode="sqrt")
    assert w is not None
    assert abs(float(w.mean()) - 1.0) < 1e-5
    # Minority source samples get larger weight than majority source samples.
    assert float(w[-1]) > float(w[0])


def test_group_thresholds_and_hybrid_zh_pinyin_roundtrip(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    artifacts_root = tmp_path / "artifacts"
    cache_root = tmp_path / "cache"

    groups = (
        [
            (f"恭喜中奖 免费领取 加薇信 sx{i} 稳定日赚", "spam", "zh_chat", "chat", "zh")
            for i in range(25)
        ]
        + [
            (f"明天上午会议室讨论项目进度，请带资料 {i}", "ham", "zh_chat", "chat", "zh")
            for i in range(25)
        ]
        + [
            (f"urgent winner free prize cash click __url__ {i}", "spam", "en_mail", "email", "en")
            for i in range(25)
        ]
        + [
            (f"hi team attached meeting notes from yesterday {i}", "ham", "en_mail", "email", "en")
            for i in range(25)
        ]
    )
    records = [
        DatasetRecord(id=f"r-{i}", text=t, label=lbl, source=src, domain=dom, language=lang)
        for i, (t, lbl, src, dom, lang) in enumerate(groups)
    ]
    splits = {
        "train": [r for i, r in enumerate(records) if i % 5 not in (0, 1)],
        "val": [r for i, r in enumerate(records) if i % 5 == 0],
        "test": [r for i, r in enumerate(records) if i % 5 == 1],
    }
    for split, recs in splits.items():
        write_jsonl(processed_root / "spam" / f"{split}.jsonl", recs)

    run_dir = train_task(
        get_task("spam"),
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        vectorizer_kind="zig_hashing",
        use_zh_norm=True,
        use_pinyin=True,
        source_weighting="sqrt",
        hashing_features=2**14,
        backends=("logreg",),
        n_jobs=1,
        log=lambda _msg: None,
    )
    predictor = NinaPredictor.from_run(run_dir)
    # Homophone unseen exact chars ("加微信") should still classify strongly via pinyin channel.
    assert predictor.predict_one("免費領取 加微信 稳定日赚").label == "spam"
    assert predictor.predict_one("明天上午会议讨论项目进度，请带好资料").label == "ham"

    cal_file = tmp_path / "cal.jsonl"
    write_jsonl(cal_file, splits["test"])
    rc = cli_main(
        [
            "calibrate",
            "--run",
            str(run_dir),
            "--file",
            str(cal_file),
            "--target-name",
            "new_chat",
            "--target-precision",
            "0.95",
            "--save",
        ]
    )
    assert rc == 0
    reloaded = NinaPredictor.from_run(run_dir)
    assert "new_chat" in reloaded.source_thresholds

    # Verify group thresholds helper directly on small min_support.
    gt = compute_group_thresholds(
        splits["test"],
        predictor.backend.predict_positive_scores([r.text for r in splits["test"]]),
        positive_label="spam",
        target_precision=0.95,
        min_support=5,
    )
    assert "zh_chat" in gt["by_source"]
    assert "email" in gt["by_domain"]


def test_feedback_loop_records_and_applies_with_gate(tmp_path: Path) -> None:
    from nina.feedback import apply_feedback_with_gate, list_feedback, record_feedback

    processed_root = tmp_path / "processed"
    artifacts_root = tmp_path / "artifacts"
    fb_root = tmp_path / "feedback"
    cache_root = tmp_path / "cache"

    groups = (
        [(f"恭喜中奖 免费领取 点击 __url__ 批次 {i}", "spam", "s1", "zh") for i in range(25)]
        + [(f"明天上午会议室讨论项目进度，请带资料 {i}", "ham", "s1", "zh") for i in range(25)]
        + [
            (f"urgent winner free prize cash click __url__ {i}", "spam", "s2", "en")
            for i in range(25)
        ]
        + [
            (f"hi team attached meeting notes from yesterday {i}", "ham", "s2", "en")
            for i in range(25)
        ]
    )
    records = [
        DatasetRecord(id=f"f-{i}", text=t, label=lbl, source=src, domain="chat", language=lang)
        for i, (t, lbl, src, lang) in enumerate(groups)
    ]
    for split, recs in {
        "train": [r for i, r in enumerate(records) if i % 5 not in (0, 1)],
        "val": [r for i, r in enumerate(records) if i % 5 == 0],
        "test": [r for i, r in enumerate(records) if i % 5 == 1],
    }.items():
        write_jsonl(processed_root / "spam" / f"{split}.jsonl", recs)

    task = get_task("spam")
    train_task(
        task,
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        cache_root=cache_root,
        vectorizer_kind="zig_tfidf",
        min_df=2,
        backends=("logreg",),
        n_jobs=1,
        log=lambda _msg: None,
    )
    record_feedback(
        task,
        text="加黑话新套路 暗语返佣私聊我领取",
        label="spam",
        note="missed spam",
        feedback_root=fb_root,
    )
    record_feedback(
        task,
        text="部门周会同步一下下周发版安排",
        label="ham",
        note="legit msg",
        feedback_root=fb_root,
    )
    assert len(list_feedback("spam", feedback_root=fb_root)) == 2

    res = apply_feedback_with_gate(
        task,
        processed_root=processed_root,
        artifacts_root=artifacts_root,
        feedback_root=fb_root,
        cache_root=cache_root,
        vectorizer_kind="zig_tfidf",
        backend="logreg",
        feedback_repeat=3,
        max_f1_drop=0.05,
        min_precision_floor=0.90,
        log=lambda _msg: None,
    )
    assert res["promoted"] is True
    assert res["feedback_hits"] == 2
