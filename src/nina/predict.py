"""Inference API for loading saved nina runs and predicting single/batch inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nina.models.tfidf_linear import TfidfLinearBackend
from nina.text import detect_language, normalize_text
from nina.types import Prediction


def resolve_latest_run(task_name: str, artifacts_root: Path = Path("artifacts")) -> Path:
    latest_file = artifacts_root / task_name / "latest.json"
    if not latest_file.exists():
        raise FileNotFoundError(
            f"No trained model found for task {task_name!r} at {latest_file}. "
            f"Run `nina train --task {task_name}` first."
        )
    meta = json.loads(latest_file.read_text(encoding="utf-8"))
    return artifacts_root / task_name / str(meta["run_id"])


class NinaPredictor:
    """High-level predictor wrapping a persisted run manifest and backend."""

    def __init__(self, manifest: dict[str, Any], backend: TfidfLinearBackend) -> None:
        self.manifest = manifest
        self.backend = backend
        self.task: str = str(manifest["task"])
        self.run_id: str = str(manifest["run_id"])
        self.labels: tuple[str, ...] = tuple(str(x) for x in manifest["labels"])
        self.positive_label: str = str(manifest["positive_label"])
        self.negative_label: str = str(
            manifest.get("negative_label")
            or next(lbl for lbl in self.labels if lbl != self.positive_label)
        )
        self.default_threshold: float = float(manifest["threshold"])
        self.source_thresholds: dict[str, float] = {
            str(k): float(v["threshold"] if isinstance(v, dict) else v)
            for k, v in (manifest.get("source_thresholds") or {}).items()
        }
        self.domain_thresholds: dict[str, float] = {
            str(k): float(v["threshold"] if isinstance(v, dict) else v)
            for k, v in (manifest.get("domain_thresholds") or {}).items()
        }

    def resolve_threshold(
        self,
        *,
        threshold: float | None = None,
        source: str | None = None,
        domain: str | None = None,
    ) -> float:
        if threshold is not None:
            return threshold
        if source and source in self.source_thresholds:
            return self.source_thresholds[source]
        if domain and domain in self.domain_thresholds:
            return self.domain_thresholds[domain]
        return self.default_threshold

    @classmethod
    def from_run(cls, run_dir: Path) -> NinaPredictor:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest.json in {run_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path = run_dir / str(manifest["model_file"])
        backend = TfidfLinearBackend.load(
            model_path,
            serialization_format=str(manifest["serialization_format"]),
            backend_name=str(manifest["backend"]),
            labels=tuple(str(x) for x in manifest["labels"]),
            positive_label=str(manifest["positive_label"]),
        )
        return cls(manifest=manifest, backend=backend)

    @classmethod
    def from_task(
        cls,
        task_name: str = "spam",
        *,
        artifacts_root: Path = Path("artifacts"),
    ) -> NinaPredictor:
        return cls.from_run(resolve_latest_run(task_name, artifacts_root))

    def predict_batch(
        self,
        items: list[tuple[str, str]],
        *,
        threshold: float | None = None,
        source: str | None = None,
        domain: str | None = None,
    ) -> list[Prediction]:
        """Predict a batch of (text, subject) pairs."""
        thr = self.resolve_threshold(threshold=threshold, source=source, domain=domain)
        normalized = [normalize_text(text, subject=subject) for text, subject in items]
        scores = self.backend.predict_positive_scores(normalized)
        results: list[Prediction] = []
        for norm, score in zip(normalized, scores, strict=True):
            is_pos = score >= thr
            label = self.positive_label if is_pos else self.negative_label
            results.append(
                Prediction(
                    label=label,
                    score=round(score, 6),
                    threshold=round(thr, 6),
                    is_positive=is_pos,
                    language=detect_language(norm),
                    scores_by_label={
                        self.positive_label: round(score, 6),
                        self.negative_label: round(1.0 - score, 6),
                    },
                    model_run_id=self.run_id,
                )
            )
        return results

    def predict_one(
        self,
        text: str,
        *,
        subject: str = "",
        threshold: float | None = None,
        source: str | None = None,
        domain: str | None = None,
    ) -> Prediction:
        return self.predict_batch(
            [(text, subject)], threshold=threshold, source=source, domain=domain
        )[0]
