from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import avito_rank.train as train_module
from avito_rank.features import NUMERIC_FEATURES


def _make_frame(rng: np.random.Generator, feeds: int, start: int) -> pd.DataFrame:
    rows_per_feed = 8
    n = feeds * rows_per_feed
    data = {
        "feed_id": np.repeat(np.arange(start, start + feeds, dtype=np.int64), rows_per_feed),
        "user_id": rng.integers(1, 25, n, dtype=np.int32),
        "item_id": rng.integers(1, 500, n, dtype=np.int32),
        "category_id": rng.integers(0, 8, n, dtype=np.int32),
    }
    for name in NUMERIC_FEATURES:
        if name == "position_percentile":
            data[name] = rng.uniform(0.0, 1.0, n).astype(np.float32)
        else:
            data[name] = rng.normal(size=n).astype(np.float32)
    labels = (data["f1"] + 0.4 * data["f2"] > 0.4).astype(np.int8)
    labels[np.arange(0, n, rows_per_feed)] = 1
    data["target"] = labels
    return pd.DataFrame(data)


def test_validation_blend_and_refit_pipeline_on_synthetic_feeds(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(123)
    train = _make_frame(rng, feeds=105, start=1000)
    val = _make_frame(rng, feeds=105, start=10000)

    monkeypatch.setattr(
        train_module,
        "_cached_candidate_count",
        lambda _cache, split: len(train if split == "train" else val),
    )
    monkeypatch.setattr(
        train_module,
        "load_feature_frame",
        lambda _cache, split: (train if split == "train" else val).copy(),
    )
    monkeypatch.setattr(train_module, "_resolve_devices", lambda _requested: "0")

    def cpu_ranker_params(args, profile, iterations, _devices):
        return {
            "loss_function": "YetiRank:mode=Classic",
            "eval_metric": "NDCG:top=30",
            "iterations": iterations,
            "learning_rate": profile["learning_rate"],
            "depth": min(4, profile["depth"]),
            "l2_leaf_reg": profile["l2_leaf_reg"],
            "random_seed": profile["seed"],
            "task_type": "CPU",
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": 2,
        }

    def cpu_classifier_params(args, seed, iterations, _devices):
        return {
            "loss_function": "Logloss",
            "eval_metric": "NDCG:top=30",
            "iterations": iterations,
            "learning_rate": args.classifier_learning_rate,
            "depth": 3,
            "l2_leaf_reg": 6,
            "auto_class_weights": "Balanced",
            "random_seed": seed,
            "task_type": "CPU",
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": 2,
        }

    monkeypatch.setattr(train_module, "_ranker_params", cpu_ranker_params)
    monkeypatch.setattr(train_module, "_classifier_params", cpu_classifier_params)

    args = SimpleNamespace(
        work_dir=tmp_path,
        cache_dir=tmp_path / "features",
        devices="auto",
        max_train_val_candidates=100_000,
        train_fraction=0.02,
        val_fraction=1.0,
        depth=4,
        learning_rate=0.05,
        verbose=False,
        metric_period=2,
        threads=2,
        seeds="42,2026,2027",
        iterations=8,
        early_stopping_rounds=3,
        skip_classifier=False,
        classifier_learning_rate=0.05,
        classifier_depth=3,
        classifier_iterations=8,
        classifier_seed=31415,
        classifier_early_stopping_rounds=3,
        no_refit=False,
        skip_position_model=False,
        max_ctr_complexity=1,
        position_iterations=8,
        position_learning_rate=0.04,
        position_l2_leaf_reg=10.0,
        position_seed=8128,
        position_bins=8,
        history_ablation_iterations=8,
        history_ablation_seed=7117,
    )

    config = train_module.train_and_save(args)
    assert config["model_specs"]
    assert config["validation_ndcg_at_30"] > 0
    assert config["blend_weights"]
    report = __import__("json").loads(Path(tmp_path, "validation_v4.json").read_text())
    assert report["position_bias_experiment"]["enabled"] is True
    assert "ranker_position_debiased" in report["individual_model_ndcg_at_30"]
    assert Path(tmp_path, "models", "config.json").exists()
    for spec in config["model_specs"]:
        assert Path(tmp_path, "models", spec["file"]).exists()
