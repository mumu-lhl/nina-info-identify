"""Command-line interface for nina-info-identify."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from nina.datasets.prepare import load_jsonl, prepare_task_datasets
from nina.datasets.registry import list_dataset_specs
from nina.eval import evaluate_predictions
from nina.models.tfidf_linear import SUPPORTED_BACKENDS, SUPPORTED_VECTORIZERS
from nina.models.zig_vec import build_zig_library, is_zig_available
from nina.predict import NinaPredictor, resolve_latest_run
from nina.tasks import get_task, list_tasks
from nina.train import train_task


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
        char_ngram_range=_parse_ngram_range(args.char_ngram),
        max_chars=args.max_chars,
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

    preds = predictor.predict_batch(items, threshold=args.threshold)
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
