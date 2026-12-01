from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from catboost.utils import get_gpu_device_count

from avito_rank.v46_pipeline import run_v46


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Avito Ranking V4.6: CatBoost objective sweep + XGBoost LambdaMART + Transformers + holdout ensemble"
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-fraction", type=float, default=0.03)
    parser.add_argument("--val-fraction", type=float, default=1.0)
    parser.add_argument("--train-seed", type=int, default=4201)
    parser.add_argument("--val-seed", type=int, default=9201)
    parser.add_argument("--batch-feeds", type=int, default=128)
    parser.add_argument("--catboost-iterations", type=int, default=650)
    parser.add_argument("--catboost-depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--position-iterations", type=int, default=500)
    parser.add_argument("--position-bins", type=int, default=8)
    parser.add_argument("--xgb-estimators", type=int, default=650)
    parser.add_argument("--xgb-device", type=str, default="cuda:0")
    parser.add_argument("--transformer-epochs", type=int, default=2)
    parser.add_argument("--transformer-batch-size", type=int, default=16)
    parser.add_argument("--max-train-val-candidates", type=int, default=15_000_000)
    parser.add_argument("--devices", type=str, default="auto", help="CatBoost devices, e.g. auto or 0:1")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--metric-period", type=int, default=200)
    parser.add_argument("--max-ctr-complexity", type=int, default=1)
    parser.add_argument("--no-classifier", action="store_true")
    parser.add_argument("--no-position", action="store_true")
    parser.add_argument("--no-history-ablation", action="store_true")
    parser.add_argument("--no-pairwise", action="store_true")
    parser.add_argument("--pairwise-train-fraction", type=float, default=1.0)
    parser.add_argument("--no-xgboost", action="store_true")
    parser.add_argument("--no-transformer", action="store_true")
    parser.add_argument("--no-refit", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--force-neural-cache", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for path, label in (
        (args.data_root, "data root"),
        (args.sample_submission, "sample_submission.parquet"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if not (args.data_root / "train" / "impressions").is_dir():
        raise FileNotFoundError(f"Expected train/impressions under {args.data_root}")
    if not (args.data_root / "val" / "impressions").is_dir():
        raise FileNotFoundError(f"Expected val/impressions under {args.data_root}")
    if not (args.data_root / "test" / "impressions").is_dir():
        raise FileNotFoundError(f"Expected test/impressions under {args.data_root}")
    gpu_count = int(get_gpu_device_count())
    if gpu_count < 1:
        raise RuntimeError("CatBoost sees no NVIDIA GPU. Select GPU T4 x2 in Kaggle settings.")
    devices = ":".join(str(i) for i in range(gpu_count)) if args.devices == "auto" else args.devices
    print(f"[RUNTIME] CatBoost GPU count={gpu_count}; devices={devices}", flush=True)

    result = run_v46(
        args.data_root, args.work_dir, args.sample_submission, args.output,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        train_seed=args.train_seed,
        val_seed=args.val_seed,
        batch_feeds=args.batch_feeds,
        catboost_iterations=args.catboost_iterations,
        catboost_depth=args.catboost_depth,
        learning_rate=args.learning_rate,
        early_stopping_rounds=args.early_stopping_rounds,
        position_iterations=args.position_iterations,
        position_bins=args.position_bins,
        xgb_estimators=args.xgb_estimators,
        xgb_device=args.xgb_device,
        transformer_epochs=args.transformer_epochs,
        transformer_batch_size=args.transformer_batch_size,
        max_train_val_candidates=args.max_train_val_candidates,
        devices=devices,
        threads=args.threads,
        metric_period=args.metric_period,
        max_ctr_complexity=args.max_ctr_complexity,
        include_classifier=not args.no_classifier,
        run_position=not args.no_position,
        run_history_ablation=not args.no_history_ablation,
        skip_pairwise=args.no_pairwise,
        pairwise_train_fraction=args.pairwise_train_fraction,
        run_xgboost=not args.no_xgboost,
        run_transformer=not args.no_transformer,
        refit_selected=not args.no_refit,
        force_features=args.force_features,
        force_neural_cache=args.force_neural_cache,
    )
    print("[RESULT]", json.dumps({
        "submission": result["submission"],
        "full_val_ensemble_ndcg_at_30": result["report"].get("full_val_ensemble_ndcg_at_30"),
        "calibration_ensemble_ndcg_at_30": result["report"].get("calibration_ensemble_ndcg_at_30"),
        "holdout_ensemble_ndcg_at_30": result["report"].get("holdout_ensemble_ndcg_at_30"),
        "selected_blend_weights": result["report"].get("selected_blend_weights"),
        "transformer_enabled": result["report"].get("transformer_enabled"),
        "report": str(args.work_dir / "validation_v46.json"),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
