"""External held-out benchmarks (never used in training) for real-world evaluation."""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from nina.datasets.fetch import download_file
from nina.datasets.parsers import CCS_CLEAR_HAM_MULTI, _decode_bytes
from nina.datasets.prepare import load_jsonl, write_jsonl
from nina.eval import binary_metrics
from nina.predict import NinaPredictor
from nina.text import detect_language, normalize_text
from nina.types import DatasetRecord

FBS_BASE_URL = "https://raw.githubusercontent.com/Cypher-Z/FBS_SMS_Dataset/master"
FBS_CATEGORIES = (
    "AD:Loan",
    "AD:Network_service",
    "AD:Other",
    "AD:Real_estate",
    "AD:Retail",
    "FR:Financial",
    "FR:Other",
    "FR:Phishing(Bank)",
    "FR:Phishing(Other)",
    "IL:Escort_service",
    "IL:Fake_ID_and_invoice",
    "IL:Gambling",
    "IL:Political_propaganda",
    "Other",
)

LING_SPAM_URL = (
    "https://huggingface.co/datasets/intelli-zen/spam_detect/resolve/main/data/ling_spam.jsonl"
)

_SPACE_BETWEEN_CJK_RE = re.compile(
    r"(?<=[\u3400-\u4dbf\u4e00-\u9fff])\s+(?=[\u3400-\u4dbf\u4e00-\u9fff])"
)


def _clean_fbs_line(line: str) -> str:
    text = line.strip()
    text = text.replace("CELLPHONE", " __phone__ ")
    text = text.replace("URLdfge", " __url__ ")
    text = text.replace("URL", " __url__ ")
    text = text.replace("DIGIT", " __num__ ")
    text = text.replace("PLACE", " ")
    text = _SPACE_BETWEEN_CJK_RE.sub("", text)
    return normalize_text(text)


def prepare_external_benchmarks(
    *,
    raw_root: Path = Path("data/raw"),
    bench_root: Path = Path("data/benchmarks"),
    force: bool = False,
    log: Any = print,
) -> dict[str, dict[str, Any]]:
    """Download and prepare strictly held-out external benchmark suites."""
    summary: dict[str, dict[str, Any]] = {}
    bench_root.mkdir(parents=True, exist_ok=True)

    # 1) Ling-Spam (English email ham + spam, never in training)
    log("[bench] Preparing ling_spam (EN email) ...")
    ling_file = download_file(
        LING_SPAM_URL, raw_root / "benchmarks" / "ling_spam.jsonl", force=force
    )
    ling_recs: list[DatasetRecord] = []
    with ling_file.path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            lbl = str(obj.get("label", "")).strip().lower()
            if lbl not in {"ham", "spam"}:
                continue
            norm = normalize_text(str(obj.get("text", "")))
            if not norm:
                continue
            ling_recs.append(
                DatasetRecord(
                    id=f"ling_spam:{idx}",
                    text=norm,
                    label=lbl,
                    source="ling_spam",
                    domain="email",
                    language=detect_language(norm),
                    raw_label=lbl,
                )
            )
    write_jsonl(bench_root / "ling_spam.jsonl", ling_recs)
    summary["ling_spam"] = {
        "total": len(ling_recs),
        "labels": dict(sorted(Counter(r.label for r in ling_recs).items())),
    }
    log(f"  -> {len(ling_recs):,} records ({summary['ling_spam']['labels']})")

    # 2) CCS'20 FBS Chinese Spam SMS (14 real-world fake-base-station spam categories)
    log("[bench] Preparing fbs_zh_sms (ZH fake-base-station spam, 14 categories) ...")
    fbs_recs: list[DatasetRecord] = []
    cat_counts: dict[str, int] = {}
    for cat in FBS_CATEGORIES:
        encoded = cat.replace(":", "%3A")
        dest = raw_root / "benchmarks" / "fbs_sms" / f"{cat.replace(':', '_')}.txt"
        ff = download_file(f"{FBS_BASE_URL}/{encoded}", dest, force=force)
        count = 0
        for idx, raw_line in enumerate(
            ff.path.read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            norm = _clean_fbs_line(raw_line)
            if not norm:
                continue
            fbs_recs.append(
                DatasetRecord(
                    id=f"fbs:{cat}:{idx}",
                    text=norm,
                    label="spam",
                    source="fbs_zh_sms",
                    domain="sms",
                    language=detect_language(norm),
                    raw_label=cat,
                    meta={"category": cat},
                )
            )
            count += 1
        cat_counts[cat] = count
    write_jsonl(bench_root / "fbs_zh_sms.jsonl", fbs_recs)
    summary["fbs_zh_sms"] = {"total": len(fbs_recs), "categories": cat_counts}
    log(f"  -> {len(fbs_recs):,} spam records across {len(cat_counts)} categories")

    # 3) CCS commercial promotion boundary set (excluded from training ham/spam)
    ccs_csv = raw_root / "ccs_zh_sms" / "ccs_data_3.csv"
    if ccs_csv.exists():
        log("[bench] Preparing ccs_promo_boundary (excluded commercial SMS stress test) ...")
        text_data = _decode_bytes(ccs_csv.read_bytes(), preferred=("gb18030", "utf-8-sig", "utf-8"))
        promo_recs: list[DatasetRecord] = []
        for idx, row in enumerate(csv.DictReader(io.StringIO(text_data))):
            raw_label = (row.get("label") or "").strip()
            multi = (row.get("multi") or "").strip()
            if raw_label == "0" and multi not in CCS_CLEAR_HAM_MULTI:
                norm = normalize_text(row.get("text") or "")
                if not norm:
                    continue
                promo_recs.append(
                    DatasetRecord(
                        id=f"ccs_promo:{idx}",
                        text=norm,
                        label="ham",
                        source="ccs_promo_boundary",
                        domain="sms",
                        language=detect_language(norm),
                        raw_label=f"0:{multi}",
                        meta={"multi": multi},
                    )
                )
        write_jsonl(bench_root / "ccs_promo_boundary.jsonl", promo_recs)
        summary["ccs_promo_boundary"] = {
            "total": len(promo_recs),
            "by_multi": dict(sorted(Counter(r.meta.get("multi", "") for r in promo_recs).items())),
        }
        log(f"  -> {len(promo_recs):,} commercial SMS records")

    (bench_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _score_records_cached(
    predictor: NinaPredictor,
    suite_name: str,
    records: list[DatasetRecord],
    *,
    cache_root: Path = Path("data/cache/benchmarks"),
) -> list[float]:
    """Score benchmark records reusing cached zh_norm, pinyin, and model2vec features."""
    import hashlib

    from scipy.sparse import csr_matrix, hstack

    from nina.models.hybrid import HybridPipeline
    from nina.models.semantic import encode_model2vec
    from nina.zh import normalize_zh_batch, pinyin_batch

    pipe = predictor.backend._pipeline
    if not isinstance(pipe, HybridPipeline):
        return predictor.backend.predict_positive_scores([r.text for r in records])

    texts = [
        r.text[: pipe.max_chars] if pipe.max_chars > 0 and len(r.text) > pipe.max_chars else r.text
        for r in records
    ]
    base_key = hashlib.sha256(
        f"{suite_name}:{len(records)}:{pipe.max_chars}:{int(pipe.use_zh_norm)}".encode()
    ).hexdigest()[:12]
    cache_dir = cache_root / suite_name
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1) zh_norm cache
    if pipe.use_zh_norm:
        zn_path = cache_dir / f"zhnorm_{base_key}.json"
        if zn_path.exists():
            work = json.loads(zn_path.read_text(encoding="utf-8"))
        else:
            work = normalize_zh_batch(texts, n_jobs=-1)
            zn_path.write_text(json.dumps(work, ensure_ascii=False), encoding="utf-8")
    else:
        work = texts

    blocks: list[Any] = []
    if pipe.sparse_vectorizer is not None:
        blocks.append(pipe.sparse_vectorizer.transform(work))
    if pipe.use_pinyin and pipe.pinyin_vectorizer is not None:
        py_path = cache_dir / f"pinyin_{base_key}.json"
        if py_path.exists():
            py_texts = json.loads(py_path.read_text(encoding="utf-8"))
        else:
            py_texts = pinyin_batch(work, n_jobs=-1)
            py_path.write_text(json.dumps(py_texts, ensure_ascii=False), encoding="utf-8")
        blocks.append(pipe.pinyin_vectorizer.transform(py_texts))
    if pipe.model2vec_name:
        m2v_slug = hashlib.sha256(
            f"{pipe.model2vec_name}:{pipe.embedding_max_chars}:{base_key}".encode()
        ).hexdigest()[:12]
        emb_path = cache_dir / f"m2v_{m2v_slug}.npy"
        if emb_path.exists():
            emb = np.load(emb_path)
        else:
            emb = encode_model2vec(
                work,
                model_name=pipe.model2vec_name,
                max_chars=pipe.embedding_max_chars,
            )
            np.save(emb_path, emb)
        if pipe.model2vec_weight != 1.0:
            emb = emb * np.float32(pipe.model2vec_weight)
        if not blocks:
            probs = pipe.estimator.predict_proba(emb)
            pos_idx = list(pipe.estimator.classes_).index(predictor.positive_label)
            return [float(row[pos_idx]) for row in probs]
        blocks.append(csr_matrix(emb, dtype=np.float32))

    feats = blocks[0] if len(blocks) == 1 else hstack(blocks, format="csr", dtype=np.float32)
    probs = pipe.estimator.predict_proba(feats)
    pos_idx = list(pipe.estimator.classes_).index(predictor.positive_label)
    return [float(row[pos_idx]) for row in probs]


def run_benchmarks(
    run_dir: Path,
    *,
    bench_root: Path = Path("data/benchmarks"),
    suites: tuple[str, ...] | None = None,
    threshold: float | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Evaluate a trained run against prepared external benchmark JSONL files."""
    predictor = NinaPredictor.from_run(run_dir)
    thr = predictor.default_threshold if threshold is None else threshold
    available = sorted(p.stem for p in bench_root.glob("*.jsonl"))
    chosen = list(suites) if suites else available
    results: dict[str, Any] = {
        "run_id": predictor.run_id,
        "backend": predictor.manifest.get("backend"),
        "channels": predictor.manifest.get("backend_config", {}).get("channels"),
        "threshold": round(thr, 6),
        "suites": {},
    }

    for name in chosen:
        path = bench_root / f"{name}.jsonl"
        if not path.exists():
            continue
        records = load_jsonl(path)
        if not records:
            continue
        scores = _score_records_cached(predictor, name, records)
        y_true = np.array(
            [1 if r.label == predictor.positive_label else 0 for r in records],
            dtype=np.int32,
        )
        y_score = np.array(scores, dtype=np.float64)
        entry: dict[str, Any] = {"overall": binary_metrics(y_true, y_score, threshold=thr)}

        # Per-category breakdown for FBS spam or commercial boundary SMS.
        cat_groups: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(records):
            cat = rec.meta.get("category") or rec.meta.get("multi")
            if cat:
                cat_groups[str(cat)].append(i)
        if cat_groups:
            entry["by_category"] = {
                cat: {
                    "support": len(idxs),
                    "flag_rate": round(float(np.mean(y_score[idxs] >= thr)), 4),
                    "mean_score": round(float(np.mean(y_score[idxs])), 4),
                }
                for cat, idxs in sorted(cat_groups.items())
            }

        results["suites"][name] = entry
        ov = entry["overall"]
        if int(y_true.sum()) == len(y_true):
            log(
                f"  [bench] {name:<20} n={ov['support']:<6} "
                f"spam_recall={ov['recall']:.4f} (all-spam)"
            )
        elif int(y_true.sum()) == 0:
            log(
                f"  [bench] {name:<20} n={ov['support']:<6} "
                f"flagged_as_spam={ov['fpr']:.4f} (boundary/ham-like)"
            )
        else:
            log(
                f"  [bench] {name:<20} n={ov['support']:<6} "
                f"P={ov['precision']:.4f} R={ov['recall']:.4f} "
                f"F1={ov['f1']:.4f} PR-AUC={ov.get('pr_auc')}"
            )
    return results
