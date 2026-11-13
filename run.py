from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from avito_rank.features import prepare_sampled_split
from avito_rank.predict import predict_full_test
from avito_rank.train import train_and_save


def _add_training_arguments(p: argparse.ArgumentParser, *, defaults: bool = True) -> None:
    p.add_argument("--train-fraction", type=float, default=0.03)
    p.add_argument("--val-fraction", type=float, default=1.0)
    p.add_argument("--train-seed", type=int, default=4201)
    p.add_argument("--val-seed", type=int, default=9201)
    p.add_argument("--seeds", type=str, default="42,2026,2027")
    p.add_argument("--iterations", type=int, default=1600)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--early-stopping-rounds", type=int, default=180)
    p.add_argument("--classifier-iterations", type=int, default=1300)
    p.add_argument("--classifier-depth", type=int, default=7)
    p.add_argument("--classifier-learning-rate", type=float, default=0.05)
    p.add_argument("--classifier-seed", type=int, default=31415)
    p.add_argument("--classifier-early-stopping-rounds", type=int, default=150)
    p.add_argument("--skip-classifier", action="store_true")
    p.add_argument("--skip-position-model", action="store_true")
    p.add_argument("--position-iterations", type=int, default=1100)
    p.add_argument("--position-learning-rate", type=float, default=0.04)
    p.add_argument("--position-l2-leaf-reg", type=float, default=10.0)
    p.add_argument("--position-seed", type=int, default=8128)
    p.add_argument("--position-bins", type=int, default=8)
    p.add_argument("--history-ablation-iterations", type=int, default=1300)
    p.add_argument("--history-ablation-seed", type=int, default=7117)
    p.add_argument("--max-ctr-complexity", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--metric-period", type=int, default=200)
    p.add_argument("--devices", type=str, default="auto")
    p.add_argument("--max-train-val-candidates", type=int, default=15_000_000)
    p.add_argument("--no-refit", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Avito Ranking v4.0: position debiasing, full candidate-history matching and stratified whole-part Train sampling."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/avito_work_v4"))
        p.add_argument("--output", type=Path, default=Path("/kaggle/working/submission_v4.parquet"))
        p.add_argument("--sample-submission", type=Path, default=None)
        p.add_argument("--batch-feeds", type=int, default=128)

    all_cmd = sub.add_parser("all", help="Prepare sampled Train/full Val -> train models -> full Test prediction")
    common(all_cmd)
    _add_training_arguments(all_cmd)
    all_cmd.add_argument("--force-features", action="store_true")
    all_cmd.add_argument("--no-prefetch-embeddings", action="store_true")

    feat_cmd = sub.add_parser("features", help="Prepare stratified Train/full or sampled Val features only")
    common(feat_cmd)
    feat_cmd.add_argument("--train-fraction", type=float, default=0.03)
    feat_cmd.add_argument("--val-fraction", type=float, default=1.0)
    feat_cmd.add_argument("--train-seed", type=int, default=4201)
    feat_cmd.add_argument("--val-seed", type=int, default=9201)
    feat_cmd.add_argument("--force-features", action="store_true")
    feat_cmd.add_argument("--no-prefetch-embeddings", action="store_true")

    train_cmd = sub.add_parser("train", help="Train from existing v4 feature cache")
    train_cmd.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/avito_work_v4"))
    train_cmd.add_argument("--cache-dir", type=Path, default=None)
    _add_training_arguments(train_cmd)

    pred_cmd = sub.add_parser("predict", help="Predict all Test feeds using saved v4 models")
    common(pred_cmd)
    return parser


def _set_runtime() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")


def _sample_submission_path(args) -> Path:
    path = args.sample_submission or (args.data_root / "sample_submission.parquet")
    if not path.exists():
        raise FileNotFoundError(f"sample_submission.parquet not found: {path}")
    return path


def main() -> None:
    _set_runtime()
    args = build_parser().parse_args()
    if args.command in {"all", "features"}:
        cache_dir = args.work_dir / "features"
        args.work_dir.mkdir(parents=True, exist_ok=True)
        prefetch = not bool(getattr(args, "no_prefetch_embeddings", False))
        prepare_sampled_split(
            args.data_root, "train", cache_dir, args.train_fraction, args.train_seed,
            args.batch_feeds, args.force_features, prefetch_embeddings=prefetch,
        )
        prepare_sampled_split(
            args.data_root, "val", cache_dir, args.val_fraction, args.val_seed,
            args.batch_feeds, args.force_features, prefetch_embeddings=prefetch,
        )
        if args.command == "features":
            return
        args.cache_dir = cache_dir
        config = train_and_save(args)
        predict_full_test(
            args.data_root, args.work_dir, args.output, _sample_submission_path(args), args.batch_feeds
        )
        summary = {
            "version": "4.0",
            "validation_ndcg_at_30_full_val": config["validation_ndcg_at_30"],
            "blend_weights": config["blend_weights"],
            "submission": str(args.output),
        }
        print("[COMPLETE] " + json.dumps(summary, ensure_ascii=False), flush=True)
    elif args.command == "train":
        if args.cache_dir is None:
            args.cache_dir = args.work_dir / "features"
        train_and_save(args)
    elif args.command == "predict":
        predict_full_test(
            args.data_root, args.work_dir, args.output, _sample_submission_path(args), args.batch_feeds
        )
    else:
        raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
