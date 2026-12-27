"""Command-line interface for nina-info-identify."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from nina.benchmark import prepare_external_benchmarks, run_benchmarks
from nina.datasets.prepare import load_jsonl, prepare_task_datasets
from nina.datasets.registry import list_dataset_specs
from nina.eval import binary_metrics, evaluate_predictions, select_recommended_threshold
from nina.feedback import (
    apply_feedback_with_gate,
    feedback_summary,
    list_feedback,
    log_grayzone_sample,
    record_feedback,
)
from nina.models.semantic import DEFAULT_MODEL2VEC_NAME
from nina.models.tfidf_linear import SUPPORTED_BACKENDS, SUPPORTED_VECTORIZERS
from nina.models.zig_vec import build_zig_library, is_zig_available
from nina.predict import NinaPredictor, resolve_latest_run
from nina.tasks import get_task, list_tasks
from nina.train import SUPPORTED_SOURCE_WEIGHTINGS, train_task


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "run", None):
        return Path(args.run)
    return resolve_latest_run(args.task, Path(args.artifacts_dir))


def _cmd_datasets(_args: argparse.Namespace) -> int:
    for spec in list_dataset_specs():
        print(f"{spec.name:<22} [{spec.domain:<5}/{spec.language_hint:<2}] {spec.description}")
        print(f"  license: {spec.license} | {spec.homepage}")
    return 0


def _cmd_tasks(_args: argparse.Namespace) -> int:
    for task in list_tasks():
        profiles = ", ".join(sorted(["default", *task.dataset_profiles]))
        print(f"{task.name:<10} labels={list(task.labels)} profiles=[{profiles}]")
        print(f"  {task.description}")
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    task = get_task(args.task)
    if args.datasets:
        ds_names = tuple(x.strip() for x in args.datasets.split(",") if x.strip())
    else:
        ds_names = task.resolve_datasets(args.profile)
    summary = prepare_task_datasets(
        task,
        dataset_names=ds_names,
        raw_root=Path(args.raw_dir),
        processed_root=Path(args.processed_dir),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_per_source_label=args.max_per_source_label,
        seed=args.seed,
        force_download=args.force,
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _parse_ngram_range(raw: str) -> tuple[int, int]:
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) != 2 or parts[0] < 1 or parts[1] < parts[0]:
        raise ValueError(f"Invalid ngram range {raw!r}; expected e.g. '2,4'")
    return (parts[0], parts[1])


def _cmd_train(args: argparse.Namespace) -> int:
    task = get_task(args.task)
    backends = tuple(x.strip() for x in args.backends.split(",") if x.strip())
    run_dir = train_task(
        task,
        processed_root=Path(args.processed_dir),
        artifacts_root=Path(args.artifacts_dir),
        cache_root=Path(args.cache_dir),
        use_cache=not args.no_cache,
        backends=backends,
        vectorizer_kind=args.vectorizer,
        use_sparse=not args.no_sparse,
        char_ngram_range=_parse_ngram_range(args.char_ngram),
        max_chars=args.max_chars,
        use_zh_norm=args.zh_norm,
        use_pinyin=args.pinyin,
        use_model2vec=args.model2vec,
        model2vec_name=args.m2v_model,
        model2vec_weight=args.m2v_weight,
        source_weighting=args.source_weighting,
        n_jobs=args.n_jobs,
        target_precision=args.target_precision,
        seed=args.seed,
        cross_source=args.cross_source,
    )
    print(str(run_dir))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    run_dir = _resolve_run_dir(args)
    if args.split == "stored":
        report_path = run_dir / "eval_report.json"
        print(report_path.read_text(encoding="utf-8"))
        return 0
    predictor = NinaPredictor.from_run(run_dir)
    records = load_jsonl(Path(args.processed_dir) / args.task / f"{args.split}.jsonl")
    scores = predictor.backend.predict_positive_scores([r.text for r in records])
    thr = predictor.default_threshold if args.threshold is None else args.threshold
    report = evaluate_predictions(
        records,
        scores,
        positive_label=predictor.positive_label,
        threshold=thr,
        include_sweep=True,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    run_dir = _resolve_run_dir(args)
    predictor = NinaPredictor.from_run(run_dir)
    items: list[tuple[str, str]] = []
    if args.text is not None:
        items.append((args.text, args.subject or ""))
    elif args.file:
        path = Path(args.file)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if path.suffix == ".jsonl":
                obj = json.loads(line)
                items.append((str(obj.get("text", "")), str(obj.get("subject", ""))))
            else:
                items.append((line, ""))
    else:
        raw = sys.stdin.read()
        if raw.strip():
            items.append((raw, args.subject or ""))

    preds = predictor.predict_batch(
        items,
        threshold=args.threshold,
        source=args.source,
        domain=args.domain,
    )
    if args.log_grayzone:
        lo, hi = (float(x) for x in args.grayzone_range.split(","))
        for (text, subj), pred in zip(items, preds, strict=True):
            if lo <= pred.score <= hi:
                log_grayzone_sample(
                    args.task,
                    text=text,
                    subject=subj,
                    score=pred.score,
                    threshold=pred.threshold,
                    label=pred.label,
                )
    if args.json:
        payload: Any = [p.to_dict() for p in preds] if len(preds) != 1 else preds[0].to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for (text, _subj), pred in zip(items, preds, strict=True):
            preview = text.replace("\n", " ")[:60]
            print(
                f"{pred.label:<5} score={pred.score:.4f} (thr={pred.threshold:.4f}) "
                f"lang={pred.language:<5} | {preview}"
            )
    return 0


def _cmd_errors(args: argparse.Namespace) -> int:
    run_dir = _resolve_run_dir(args)
    errors = json.loads((run_dir / "errors.json").read_text(encoding="utf-8"))
    kind = args.kind
    keys = ["false_positives", "false_negatives"] if kind == "all" else [kind]
    for k in keys:
        items = errors.get(k, [])[: args.limit]
        print(f"=== {k} ({len(items)}) ===")
        for item in items:
            print(
                f"  [{item['source']}/{item['language']}] score={item['score']:.4f} "
                f"true={item['true_label']} | {item['text_preview']}"
            )
    return 0


def _cmd_feedback(args: argparse.Namespace) -> int:
    task = get_task(args.task)
    action = args.feedback_action
    fb_root = Path(args.feedback_dir)
    if action == "add":
        rec = record_feedback(
            task,
            text=args.text,
            label=args.label,
            subject=args.subject or "",
            source=args.source,
            domain=args.domain,
            note=args.note or "",
            feedback_root=fb_root,
        )
        print(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if action == "list":
        summary = feedback_summary(task.name, feedback_root=fb_root)
        recent = list_feedback(task.name, feedback_root=fb_root)[-args.limit :]
        print(
            json.dumps(
                {
                    "summary": summary,
                    "recent": [
                        {
                            "id": r.id,
                            "label": r.label,
                            "source": r.source,
                            "language": r.language,
                            "text_preview": r.text[:120],
                        }
                        for r in recent
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if action == "apply":
        result = apply_feedback_with_gate(
            task,
            processed_root=Path(args.processed_dir),
            artifacts_root=Path(args.artifacts_dir),
            feedback_root=fb_root,
            cache_root=Path(args.cache_dir),
            vectorizer_kind=args.vectorizer,
            backend=args.backend,
            feedback_repeat=args.repeat,
            target_precision=args.target_precision,
            max_f1_drop=args.max_f1_drop,
            min_precision_floor=args.min_precision_floor,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["promoted"] else 2
    raise ValueError(f"Unknown feedback action: {action!r}")


def _cmd_benchmark(args: argparse.Namespace) -> int:
    action = args.bench_action
    if action == "prepare":
        summary = prepare_external_benchmarks(
            raw_root=Path(args.raw_dir),
            bench_root=Path(args.bench_dir),
            force=args.force,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if action == "run":
        run_dir = _resolve_run_dir(args)
        suites = (
            tuple(x.strip() for x in args.suites.split(",") if x.strip()) if args.suites else None
        )
        res = run_benchmarks(
            run_dir,
            bench_root=Path(args.bench_dir),
            suites=suites,
            threshold=args.threshold,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    raise ValueError(f"Unknown benchmark action: {action!r}")


def _cmd_calibrate(args: argparse.Namespace) -> int:
    run_dir = _resolve_run_dir(args)
    predictor = NinaPredictor.from_run(run_dir)
    records = load_jsonl(Path(args.file))
    if not records:
        raise ValueError(f"No records found in {args.file}")
    scores = predictor.backend.predict_positive_scores([r.text for r in records])
    y_true = np.array(
        [1 if r.label == predictor.positive_label else 0 for r in records],
        dtype=np.int32,
    )
    y_score = np.array(scores, dtype=np.float64)
    thr, strategy = select_recommended_threshold(
        y_true, y_score, target_precision=args.target_precision
    )
    before = binary_metrics(y_true, y_score, threshold=predictor.default_threshold)
    after = binary_metrics(y_true, y_score, threshold=thr)
    payload = {
        "run_dir": str(run_dir),
        "target_name": args.target_name,
        "target_precision": args.target_precision,
        "threshold": round(thr, 6),
        "strategy": strategy,
        "before": before,
        "after": after,
    }
    if args.save and args.target_name:
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("source_thresholds", {})[args.target_name] = {
            "threshold": round(thr, 6),
            "strategy": strategy,
            "support": len(records),
            "precision": after["precision"],
            "recall": after["recall"],
            "f1": after["f1"],
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        payload["saved_to_manifest"] = True
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_build_native(_args: argparse.Namespace) -> int:
    out = build_zig_library()
    print(f"Built {out} (available={is_zig_available()})")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    run_dir = _resolve_run_dir(args)
    print((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nina",
        description="nina-info-identify: lightweight multilingual text classification CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ds = sub.add_parser("datasets", help="List available public datasets.")
    p_ds.set_defaults(func=_cmd_datasets)

    p_tasks = sub.add_parser("tasks", help="List registered classification tasks.")
    p_tasks.set_defaults(func=_cmd_tasks)

    p_prep = sub.add_parser("prepare", help="Fetch, parse, deduplicate, and split datasets.")
    p_prep.add_argument("--task", default="spam")
    p_prep.add_argument("--profile", default="default", help="default | fast | full")
    p_prep.add_argument("--datasets", help="Comma-separated dataset names (overrides --profile).")
    p_prep.add_argument("--raw-dir", default="data/raw")
    p_prep.add_argument("--processed-dir", default="data/processed")
    p_prep.add_argument("--val-ratio", type=float, default=0.1)
    p_prep.add_argument("--test-ratio", type=float, default=0.1)
    p_prep.add_argument(
        "--max-per-source-label",
        type=int,
        default=0,
        help="Optional cap per (source, label) stratum to balance huge datasets (0 = no cap).",
    )
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--force", action="store_true", help="Re-download raw files.")
    p_prep.set_defaults(func=_cmd_prepare)

    p_train = sub.add_parser("train", help="Train and compare models on prepared data.")
    p_train.add_argument("--task", default="spam")
    p_train.add_argument("--processed-dir", default="data/processed")
    p_train.add_argument("--artifacts-dir", default="artifacts")
    p_train.add_argument(
        "--backends",
        default=",".join(SUPPORTED_BACKENDS),
        help="Comma-separated backends to compare.",
    )
    p_train.add_argument(
        "--vectorizer",
        default="tfidf",
        choices=list(SUPPORTED_VECTORIZERS),
        help="Feature vectorizer: tfidf, hashing (parallel sklearn), or zig_hashing (Zig native).",
    )
    p_train.add_argument(
        "--char-ngram",
        default="2,4",
        help="Character n-gram range, e.g. '2,4' or faster '2,3'.",
    )
    p_train.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="Optional text truncation length before vectorizing (0 = no extra cap).",
    )
    p_train.add_argument("--cache-dir", default="data/cache")
    p_train.add_argument("--no-cache", action="store_true", help="Disable feature matrix cache.")
    p_train.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel worker processes for hashing vectorizer (-1 = all CPUs).",
    )
    p_train.add_argument(
        "--no-sparse",
        action="store_true",
        help="Disable sparse char/word vectorizer (use with --model2vec for pure semantic).",
    )
    p_train.add_argument(
        "--zh-norm",
        action="store_true",
        help="Enable traditional->simplified and confusable Chinese normalization.",
    )
    p_train.add_argument(
        "--pinyin",
        action="store_true",
        help="Add toneless pinyin n-gram channel for Chinese homophone robustness.",
    )
    p_train.add_argument(
        "--model2vec",
        action="store_true",
        help="Add static multilingual embeddings via model2vec (Rust).",
    )
    p_train.add_argument("--m2v-model", default=DEFAULT_MODEL2VEC_NAME)
    p_train.add_argument("--m2v-weight", type=float, default=1.0)
    p_train.add_argument(
        "--source-weighting",
        default="none",
        choices=list(SUPPORTED_SOURCE_WEIGHTINGS),
        help="Per-source sample weighting: none | sqrt | balanced.",
    )
    p_train.add_argument("--target-precision", type=float, default=None)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument(
        "--cross-source",
        action="store_true",
        help="Also run leave-one-source-out generalization evaluation.",
    )
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Show stored eval report or evaluate a split.")
    p_eval.add_argument("--task", default="spam")
    p_eval.add_argument("--run", help="Specific run directory (defaults to latest).")
    p_eval.add_argument("--artifacts-dir", default="artifacts")
    p_eval.add_argument("--processed-dir", default="data/processed")
    p_eval.add_argument("--split", default="stored", choices=["stored", "val", "test"])
    p_eval.add_argument("--threshold", type=float, default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_pred = sub.add_parser("predict", help="Classify text from --text, --file, or stdin.")
    p_pred.add_argument("--task", default="spam")
    p_pred.add_argument("--run", help="Specific run directory (defaults to latest).")
    p_pred.add_argument("--artifacts-dir", default="artifacts")
    p_pred.add_argument("--text", help="Single text to classify.")
    p_pred.add_argument("--subject", help="Optional email subject.")
    p_pred.add_argument("--file", help="Path to text or JSONL file.")
    p_pred.add_argument("--threshold", type=float, default=None)
    p_pred.add_argument("--source", help="Use source-calibrated threshold if stored in manifest.")
    p_pred.add_argument("--domain", help="Use domain-calibrated threshold if stored in manifest.")
    p_pred.add_argument(
        "--log-grayzone",
        action="store_true",
        help="Log uncertain predictions to data/feedback/<task>_grayzone.jsonl.",
    )
    p_pred.add_argument("--grayzone-range", default="0.25,0.75")
    p_pred.add_argument("--json", action="store_true", help="Output JSON.")
    p_pred.set_defaults(func=_cmd_predict)

    p_err = sub.add_parser("errors", help="Inspect top false positives / negatives.")
    p_err.add_argument("--task", default="spam")
    p_err.add_argument("--run", help="Specific run directory (defaults to latest).")
    p_err.add_argument("--artifacts-dir", default="artifacts")
    p_err.add_argument(
        "--kind",
        default="all",
        choices=["all", "false_positives", "false_negatives"],
    )
    p_err.add_argument("--limit", type=int, default=15)
    p_err.set_defaults(func=_cmd_errors)

    p_fb = sub.add_parser("feedback", help="Record manual corrections and safely retrain.")
    p_fb_sub = p_fb.add_subparsers(dest="feedback_action", required=True)

    p_fb_add = p_fb_sub.add_parser("add", help="Add a user-corrected sample.")
    p_fb_add.add_argument("--task", default="spam")
    p_fb_add.add_argument("--text", required=True)
    p_fb_add.add_argument("--subject", default="")
    p_fb_add.add_argument("--label", required=True)
    p_fb_add.add_argument("--source", default="user_feedback")
    p_fb_add.add_argument("--domain", default="general")
    p_fb_add.add_argument("--note", default="")
    p_fb_add.add_argument("--feedback-dir", default="data/feedback")
    p_fb_add.set_defaults(func=_cmd_feedback)

    p_fb_list = p_fb_sub.add_parser("list", help="List queued user corrections.")
    p_fb_list.add_argument("--task", default="spam")
    p_fb_list.add_argument("--feedback-dir", default="data/feedback")
    p_fb_list.add_argument("--limit", type=int, default=20)
    p_fb_list.set_defaults(func=_cmd_feedback)

    p_fb_apply = p_fb_sub.add_parser(
        "apply", help="Merge corrections, retrain, and promote only if regression gate passes."
    )
    p_fb_apply.add_argument("--task", default="spam")
    p_fb_apply.add_argument("--processed-dir", default="data/processed")
    p_fb_apply.add_argument("--artifacts-dir", default="artifacts")
    p_fb_apply.add_argument("--feedback-dir", default="data/feedback")
    p_fb_apply.add_argument("--cache-dir", default="data/cache")
    p_fb_apply.add_argument(
        "--vectorizer",
        default="zig_tfidf",
        choices=list(SUPPORTED_VECTORIZERS),
    )
    p_fb_apply.add_argument("--backend", default="logreg", choices=list(SUPPORTED_BACKENDS))
    p_fb_apply.add_argument("--repeat", type=int, default=3)
    p_fb_apply.add_argument("--target-precision", type=float, default=None)
    p_fb_apply.add_argument("--max-f1-drop", type=float, default=0.005)
    p_fb_apply.add_argument("--min-precision-floor", type=float, default=0.96)
    p_fb_apply.set_defaults(func=_cmd_feedback)

    p_bench = sub.add_parser("benchmark", help="Prepare and run held-out external benchmarks.")
    p_bench_sub = p_bench.add_subparsers(dest="bench_action", required=True)

    p_b_prep = p_bench_sub.add_parser("prepare", help="Download external benchmark suites.")
    p_b_prep.add_argument("--raw-dir", default="data/raw")
    p_b_prep.add_argument("--bench-dir", default="data/benchmarks")
    p_b_prep.add_argument("--force", action="store_true")
    p_b_prep.set_defaults(func=_cmd_benchmark)

    p_b_run = p_bench_sub.add_parser("run", help="Evaluate a trained run on external benchmarks.")
    p_b_run.add_argument("--task", default="spam")
    p_b_run.add_argument("--run", help="Specific run directory (defaults to latest).")
    p_b_run.add_argument("--artifacts-dir", default="artifacts")
    p_b_run.add_argument("--bench-dir", default="data/benchmarks")
    p_b_run.add_argument("--suites", help="Comma-separated benchmark suite names.")
    p_b_run.add_argument("--threshold", type=float, default=None)
    p_b_run.set_defaults(func=_cmd_benchmark)

    p_cal = sub.add_parser("calibrate", help="Recalibrate threshold on target-domain JSONL.")
    p_cal.add_argument("--task", default="spam")
    p_cal.add_argument("--run", help="Specific run directory (defaults to latest).")
    p_cal.add_argument("--artifacts-dir", default="artifacts")
    p_cal.add_argument("--file", required=True, help="Labeled target-domain JSONL file.")
    p_cal.add_argument("--target-name", help="Source/domain name to save in manifest.")
    p_cal.add_argument("--target-precision", type=float, default=0.98)
    p_cal.add_argument("--save", action="store_true", help="Persist threshold into manifest.json.")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_build = sub.add_parser("build-native", help="Compile optional Zig acceleration library.")
    p_build.set_defaults(func=_cmd_build_native)

    p_info = sub.add_parser("info", help="Print manifest.json for a trained run.")
    p_info.add_argument("--task", default="spam")
    p_info.add_argument("--run", help="Specific run directory (defaults to latest).")
    p_info.add_argument("--artifacts-dir", default="artifacts")
    p_info.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
