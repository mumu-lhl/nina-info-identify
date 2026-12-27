"""Unit tests for deduplication, conflict resolution, and stratified splitting."""

from nina.datasets.prepare import deduplicate_records, stratified_split
from nina.types import DatasetRecord


def _rec(idx: str, text: str, label: str, source: str = "s1") -> DatasetRecord:
    return DatasetRecord(
        id=idx,
        text=text,
        label=label,
        source=source,
        domain="sms",
        language="en",
    )


def test_deduplicate_removes_dups_and_drops_conflicts() -> None:
    records = [
        _rec("1", "hello world", "ham"),
        _rec("2", "Hello   World", "ham"),
        _rec("3", "free prize now", "spam"),
        _rec("4", "free prize now", "ham"),
        _rec("5", "unique message", "spam"),
    ]
    kept, dups, conflicts = deduplicate_records(records)
    assert len(kept) == 2
    assert {r.id for r in kept} == {"1", "5"}
    assert dups == 1
    assert conflicts == 1


def test_stratified_split_preserves_sources_and_no_overlap() -> None:
    records = [
        _rec(f"a-{i}", f"alpha msg {i}", "ham" if i % 2 == 0 else "spam", source="src_a")
        for i in range(40)
    ] + [
        _rec(f"b-{i}", f"beta msg {i}", "ham" if i % 2 == 0 else "spam", source="src_b")
        for i in range(40)
    ]
    splits = stratified_split(records, val_ratio=0.1, test_ratio=0.1, seed=7)
    train_ids = {r.id for r in splits["train"]}
    val_ids = {r.id for r in splits["val"]}
    test_ids = {r.id for r in splits["test"]}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == 80
    assert {r.source for r in splits["test"]} == {"src_a", "src_b"}
