"""Dataset fetching, parsing, and preparation."""

from __future__ import annotations

from nina.datasets.prepare import (
    PreparedSummary,
    deduplicate_records,
    load_jsonl,
    load_splits,
    prepare_task_datasets,
    stratified_split,
)
from nina.datasets.registry import DATASETS, DatasetSpec, get_dataset_spec, list_dataset_specs

__all__ = [
    "DATASETS",
    "DatasetSpec",
    "PreparedSummary",
    "deduplicate_records",
    "get_dataset_spec",
    "list_dataset_specs",
    "load_jsonl",
    "load_splits",
    "prepare_task_datasets",
    "stratified_split",
]
