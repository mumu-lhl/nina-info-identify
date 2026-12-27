"""Core types, dataclasses, and protocols for nina."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

LanguageCode = Literal["zh", "en", "mixed", "other"]
DomainCode = Literal["email", "sms", "chat", "general"]
SplitName = Literal["train", "val", "test"]


@dataclass(slots=True, frozen=True)
class DatasetRecord:
    """Single normalized example stored in processed JSONL splits."""

    id: str
    text: str
    label: str
    source: str
    domain: str = "general"
    language: str = "other"
    subject: str = ""
    raw_label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetRecord:
        return cls(
            id=str(data["id"]),
            text=str(data["text"]),
            label=str(data["label"]),
            source=str(data["source"]),
            domain=str(data.get("domain", "general")),
            language=str(data.get("language", "other")),
            subject=str(data.get("subject", "")),
            raw_label=str(data.get("raw_label", "")),
            meta=dict(data.get("meta", {})),
        )


@dataclass(slots=True, frozen=True)
class TaskConfig:
    """Declarative specification for a classification task."""

    name: str
    description: str
    labels: tuple[str, ...]
    positive_label: str
    default_datasets: tuple[str, ...]
    dataset_profiles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    target_precision: float = 0.98

    def resolve_datasets(self, profile: str = "default") -> tuple[str, ...]:
        if profile == "default":
            return self.default_datasets
        if profile not in self.dataset_profiles:
            available = ", ".join(sorted(["default", *self.dataset_profiles.keys()]))
            raise ValueError(
                f"Unknown dataset profile {profile!r} for task {self.name!r}. "
                f"Available: {available}"
            )
        return self.dataset_profiles[profile]


@dataclass(slots=True, frozen=True)
class Prediction:
    """Single classification prediction."""

    label: str
    score: float
    threshold: float
    is_positive: bool
    language: str
    scores_by_label: dict[str, float]
    model_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClassifierBackend(Protocol):
    """Pluggable interface for classification backends (TF-IDF, ONNX, LLM HTTP, etc.)."""

    @property
    def name(self) -> str: ...

    @property
    def labels(self) -> tuple[str, ...]: ...

    @property
    def positive_label(self) -> str: ...

    def fit(self, texts: list[str], labels: list[str]) -> None: ...

    def predict_positive_scores(self, texts: list[str]) -> list[float]: ...

    def save(self, directory: str) -> str: ...
