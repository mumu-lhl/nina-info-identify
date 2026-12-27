"""Evaluation metrics, threshold analysis, sliced breakdowns, and error mining."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from nina.types import DatasetRecord


def binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary metrics at a given threshold plus threshold-free AUCs."""
    n = len(y_true)
    if n == 0:
        return {"support": 0}

    y_pred = (scores >= threshold).astype(np.int32)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / n
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    result: dict[str, Any] = {
        "support": n,
        "positive_support": int(y_true.sum()),
        "negative_support": int(n - y_true.sum()),
        "threshold": round(float(threshold), 6),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 6),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }

    has_both = 0 < int(y_true.sum()) < n
    if has_both:
        result["pr_auc"] = round(float(average_precision_score(y_true, scores)), 6)
        result["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 6)
        clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
        result["log_loss"] = round(float(log_loss(y_true, clipped, labels=[0, 1])), 6)
    else:
        result["pr_auc"] = None
        result["roc_auc"] = None
        result["log_loss"] = None
    return result


def _max_margin_threshold(thresholds: np.ndarray, tie_indices: np.ndarray) -> float:
    """Pick a stable max-margin threshold inside the valid PR plateau.

    When multiple adjacent thresholds share the same (precision >= target, best recall)
    plateau, pick the midpoint between the plateau's lower and upper edges (and when
    it's a single point, the midpoint with the immediately preceding threshold).
    """
    low_idx = int(tie_indices[0])
    high_idx = int(tie_indices[-1])
    high_t = float(thresholds[high_idx])
    if low_idx > 0:
        low_t = float(thresholds[low_idx - 1])
        return 0.5 * (low_t + high_t)
    # Plateau starts at the lowest threshold: split the gap only when high_t is well above 0.
    return 0.5 * (float(thresholds[low_idx]) + high_t) if high_idx > low_idx else high_t


def threshold_sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    target_precisions: tuple[float, ...] = (0.95, 0.98, 0.99),
) -> dict[str, dict[str, Any]]:
    """Find F1-optimal and precision-constrained thresholds from the PR curve."""
    if len(y_true) == 0 or int(y_true.sum()) == 0:
        return {}

    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    # Align arrays: precision_recall_curve returns len(thresholds) + 1 entries.
    p = precisions[:-1]
    r = recalls[:-1]
    t = thresholds
    if len(t) == 0:
        return {}

    f1_arr = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    best_f1 = float(np.max(f1_arr))
    f1_ties = np.where(f1_arr >= best_f1 - 1e-12)[0]
    best_f1_thr = _max_margin_threshold(t, f1_ties)

    out: dict[str, dict[str, Any]] = {
        "f1_optimal": binary_metrics(y_true, scores, threshold=best_f1_thr)
    }

    for target in target_precisions:
        key = f"precision_ge_{round(target * 100)}"
        mask = p >= target
        if not np.any(mask):
            continue
        valid_indices = np.where(mask)[0]
        best_recall = float(np.max(r[valid_indices]))
        tie_indices = valid_indices[r[valid_indices] >= best_recall - 1e-12]
        chosen_thr = _max_margin_threshold(t, tie_indices)
        out[key] = binary_metrics(y_true, scores, threshold=chosen_thr)

    return out


def select_recommended_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    target_precision: float = 0.98,
) -> tuple[float, str]:
    """Select default operating threshold favoring low false positives.

    Picks the highest-recall threshold achieving Precision >= target_precision,
    falling back to F1-optimal if the target cannot be met.
    """
    sweep = threshold_sweep(y_true, scores, target_precisions=(target_precision,))
    target_key = f"precision_ge_{round(target_precision * 100)}"
    if target_key in sweep:
        return float(sweep[target_key]["threshold"]), target_key
    if "f1_optimal" in sweep:
        return float(sweep["f1_optimal"]["threshold"]), "f1_optimal"
    return 0.5, "default_0.5"


def evaluate_predictions(
    records: list[DatasetRecord],
    scores: list[float],
    *,
    positive_label: str,
    threshold: float,
    include_sweep: bool = True,
) -> dict[str, Any]:
    """Full sliced evaluation report: overall, language, source, domain, and hard_ham."""
    y_true = np.array([1 if r.label == positive_label else 0 for r in records], dtype=np.int32)
    y_score = np.array(scores, dtype=np.float64)

    by_language_idx: dict[str, list[int]] = defaultdict(list)
    by_source_idx: dict[str, list[int]] = defaultdict(list)
    by_domain_idx: dict[str, list[int]] = defaultdict(list)
    hard_ham_idx: list[int] = []

    for i, rec in enumerate(records):
        by_language_idx[rec.language].append(i)
        by_source_idx[rec.source].append(i)
        by_domain_idx[rec.domain].append(i)
        if rec.meta.get("subset") == "hard_ham":
            hard_ham_idx.append(i)

    report: dict[str, Any] = {
        "overall": binary_metrics(y_true, y_score, threshold=threshold),
        "by_language": {
            k: binary_metrics(y_true[idxs], y_score[idxs], threshold=threshold)
            for k, idxs in sorted(by_language_idx.items())
        },
        "by_source": {
            k: binary_metrics(y_true[idxs], y_score[idxs], threshold=threshold)
            for k, idxs in sorted(by_source_idx.items())
        },
        "by_domain": {
            k: binary_metrics(y_true[idxs], y_score[idxs], threshold=threshold)
            for k, idxs in sorted(by_domain_idx.items())
        },
    }
    if hard_ham_idx:
        hh_scores = y_score[hard_ham_idx]
        hh_fp = int(np.sum(hh_scores >= threshold))
        report["hard_ham"] = {
            "support": len(hard_ham_idx),
            "false_positives": hh_fp,
            "fpr": round(hh_fp / len(hard_ham_idx), 6),
        }
    if include_sweep:
        report["threshold_sweep"] = threshold_sweep(y_true, y_score)
    return report


def compute_group_thresholds(
    records: list[DatasetRecord],
    scores: list[float],
    *,
    positive_label: str,
    target_precision: float = 0.98,
    min_support: int = 100,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-source and per-domain recommended thresholds."""
    y_true = np.array([1 if r.label == positive_label else 0 for r in records], dtype=np.int32)
    y_score = np.array(scores, dtype=np.float64)

    by_source: dict[str, list[int]] = defaultdict(list)
    by_domain: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        by_source[rec.source].append(i)
        by_domain[rec.domain].append(i)

    def _fit_group(index_map: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, idxs in sorted(index_map.items()):
            if len(idxs) < min_support:
                continue
            gt = y_true[idxs]
            if int(gt.sum()) == 0 or int(gt.sum()) == len(gt):
                continue
            gs = y_score[idxs]
            thr, strategy = select_recommended_threshold(gt, gs, target_precision=target_precision)
            metrics = binary_metrics(gt, gs, threshold=thr)
            out[name] = {
                "threshold": round(thr, 6),
                "strategy": strategy,
                "support": len(idxs),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        return out

    return {
        "by_source": _fit_group(by_source),
        "by_domain": _fit_group(by_domain),
    }


def collect_errors(
    records: list[DatasetRecord],
    scores: list[float],
    *,
    positive_label: str,
    threshold: float,
    limit: int = 30,
) -> dict[str, list[dict[str, Any]]]:
    """Collect highest-confidence false positives and false negatives for review."""
    fps: list[dict[str, Any]] = []
    fns: list[dict[str, Any]] = []
    for rec, score in zip(records, scores, strict=True):
        is_pos_true = rec.label == positive_label
        is_pos_pred = score >= threshold
        entry = {
            "id": rec.id,
            "source": rec.source,
            "domain": rec.domain,
            "language": rec.language,
            "true_label": rec.label,
            "score": round(float(score), 5),
            "text_preview": rec.text[:240],
        }
        if not is_pos_true and is_pos_pred:
            fps.append(entry)
        elif is_pos_true and not is_pos_pred:
            fns.append(entry)

    fps.sort(key=lambda x: x["score"], reverse=True)
    fns.sort(key=lambda x: x["score"])
    return {
        "false_positives": fps[:limit],
        "false_negatives": fns[:limit],
    }
