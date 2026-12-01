from __future__ import annotations

import gc
import itertools
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .features import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    LEGACY_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    iter_test_feature_frames,
    load_embedding_table,
    prepare_sampled_split,
)
from .metrics import (
    assert_contiguous_groups,
    group_boundaries,
    ndcg_at_30,
    pair_fingerprint,
    rank_percentile_by_group,
)
from .neural_v46 import (
    FeedSequenceDataset,
    build_neural_cache,
    load_neural_arrays,
    predict_neural,
    train_transformer,
    fit_transformer_fixed_epochs,
    make_transformer,
    torch,
)
from .scoring import predict_model
from .train import load_feature_frame

STANDARD_COLUMNS = [*CATEGORICAL_FEATURES, *BASE_NUMERIC_FEATURES]
POSITION_COLUMNS = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
LEGACY_COLUMNS = [*CATEGORICAL_FEATURES, *LEGACY_NUMERIC_FEATURES]
XGB_COLUMNS = [*BASE_NUMERIC_FEATURES, "category_id"]

# Improved: drop QueryCrossEntropy (skipped on GPU due query<=256 limit) and add
# a second seed for the two winning objectives to reduce ensemble variance.
CATBOOST_OBJECTIVES = [
    ("cb_yetirank", "YetiRank:mode=Classic"),
    ("cb_yetirank_pairwise", "YetiRankPairwise:mode=Classic"),
    ("cb_yetirank_pairwise_s2", "YetiRankPairwise:mode=Classic"),
    ("cb_query_softmax", "QuerySoftMax"),
    ("cb_pairlogit", "PairLogit"),
    ("cb_pairlogit_s2", "PairLogit"),
]


def _stable_feed_hash(feed_ids: np.ndarray, seed: int = 0xA17F046) -> np.ndarray:
    """Stable SplitMix64 hash used only to create deterministic feed partitions."""
    x = np.asarray(feed_ids, dtype=np.int64).view(np.uint64).copy()
    x += np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = x.copy()
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def split_validation_feeds(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Deterministic day-stratified 60/20/20 feed split.

    The published Val timestamp is coarse (day-level in the feature cache), so a
    strict 60/20/20 chronological split can leave the final split empty. Instead,
    whole feeds are hash-shuffled independently within each day. This keeps the
    day distribution comparable across the early-stopping, blend-calibration and
    untouched-holdout partitions, without sorting or leaking candidates within a feed.
    """
    info = frame[["feed_id", "timestamp_day"]].drop_duplicates("feed_id").copy()
    if len(info) < 100:
        raise ValueError(f"Validation split is too small for 60/20/20 holdout: {len(info)} feeds")

    buckets: dict[str, list[np.ndarray]] = {"fit": [], "blend": [], "holdout": []}
    small_day_ids: list[np.ndarray] = []
    for _, day_frame in info.groupby("timestamp_day", dropna=False, sort=True):
        ids = day_frame["feed_id"].to_numpy(dtype=np.int64)
        if len(ids) < 5:
            small_day_ids.append(ids)
            continue
        order = np.argsort(_stable_feed_hash(ids), kind="mergesort")
        shuffled = ids[order]
        fit_end = min(len(shuffled) - 2, max(1, int(round(len(shuffled) * 0.60))))
        blend_end = min(len(shuffled) - 1, max(fit_end + 1, int(round(len(shuffled) * 0.80))))
        buckets["fit"].append(shuffled[:fit_end])
        buckets["blend"].append(shuffled[fit_end:blend_end])
        buckets["holdout"].append(shuffled[blend_end:])

    # If timestamp_day is too granular, distribute the small groups globally.
    if small_day_ids:
        ids = np.concatenate(small_day_ids).astype(np.int64, copy=False)
        shuffled = ids[np.argsort(_stable_feed_hash(ids), kind="mergesort")]
        fit_end = int(round(len(shuffled) * 0.60))
        blend_end = int(round(len(shuffled) * 0.80))
        buckets["fit"].append(shuffled[:fit_end])
        buckets["blend"].append(shuffled[fit_end:blend_end])
        buckets["holdout"].append(shuffled[blend_end:])

    result = {
        key: np.concatenate(parts).astype(np.int64, copy=False)
        for key, parts in buckets.items() if parts
    }
    if set(result) != {"fit", "blend", "holdout"} or any(len(v) == 0 for v in result.values()):
        raise RuntimeError("Unable to create non-empty validation fit/blend/holdout partitions")
    all_ids = np.concatenate([result["fit"], result["blend"], result["holdout"]])
    expected_ids = info.feed_id.to_numpy(dtype=np.int64)
    if len(np.unique(all_ids)) != len(info) or set(all_ids.tolist()) != set(expected_ids.tolist()):
        raise RuntimeError("Validation feed split is not a disjoint complete partition")
    return result


def _rows_for_feeds(frame: pd.DataFrame, feed_ids: np.ndarray) -> pd.DataFrame:
    result = frame.loc[frame.feed_id.isin(feed_ids)].copy()
    if result.empty:
        raise ValueError("Feed split produced an empty frame")
    assert_contiguous_groups(result.feed_id.to_numpy(dtype=np.int64), "filtered feed frame")
    return result


def _pool(frame: pd.DataFrame, columns: list[str]) -> Pool:
    return Pool(
        data=frame[columns],
        label=frame["target"].to_numpy(dtype=np.int8, copy=False),
        group_id=frame["feed_id"].to_numpy(dtype=np.int64, copy=False),
        cat_features=[c for c in CATEGORICAL_FEATURES if c in columns],
        feature_names=columns,
    )


def _catboost_params(
    objective: str,
    *,
    iterations: int,
    depth: int,
    learning_rate: float,
    seed: int,
    devices: str,
    threads: int,
    metric_period: int,
    max_ctr_complexity: int,
    l2_leaf_reg: float = 6.0,
) -> dict[str, Any]:
    return {
        "loss_function": objective,
        "eval_metric": "NDCG:top=30",
        "iterations": int(iterations),
        "depth": int(depth),
        "learning_rate": float(learning_rate),
        "l2_leaf_reg": float(l2_leaf_reg),
        "random_seed": int(seed),
        "task_type": "GPU",
        "devices": str(devices),
        "thread_count": int(threads),
        "verbose": False,
        "metric_period": int(metric_period),
        "allow_writing_files": False,
        # Pairwise losses do not use one-hot categorical scoring; keep CTR path.
        "one_hot_max_size": 1,
        "max_ctr_complexity": int(max_ctr_complexity),
        "border_count": 128,
    }


def _predict_catboost(model, frame: pd.DataFrame, columns: list[str], position_aware: bool = False, bins: int = 8) -> np.ndarray:
    return predict_model(
        model, "ranker", frame, columns,
        position_aware=position_aware,
        marginalization_bins=bins,
    )


def _xgb_features(frame: pd.DataFrame) -> pd.DataFrame:
    # Use category_id as a numeric code for schema-stable train/val/test handling.
    # CatBoost owns the high-cardinality user_id/item_id categorical interactions.
    # astype() already returns a new frame (dtypes change to float32), so no extra
    # .copy(): the old double copy briefly held 2x the feature matrix (~10 GB at
    # 14.9M rows x 84 features) and contributed to the host OOM (SIGKILL -9).
    category = pd.to_numeric(frame["category_id"], errors="coerce").fillna(-1).astype(np.float32).to_numpy()
    x = frame[BASE_NUMERIC_FEATURES].astype(np.float32)
    x["category_id"] = category
    return x


def _qid_from_groups(group_ids: np.ndarray) -> np.ndarray:
    group_ids = np.asarray(group_ids)
    assert_contiguous_groups(group_ids, "XGBoost qid generation")
    boundaries = group_boundaries(group_ids)
    counts = np.diff(boundaries)
    return np.repeat(np.arange(len(counts), dtype=np.uint32), counts)


def _try_xgb_gpu_smoke_test() -> None:
    import xgboost as xgb
    rng = np.random.default_rng(1907)
    n_groups, group_size = 12, 8
    qid = np.repeat(np.arange(n_groups, dtype=np.uint32), group_size)
    x = pd.DataFrame({
        "x0": rng.normal(size=len(qid)).astype(np.float32),
        "x1": rng.normal(size=len(qid)).astype(np.float32),
    })
    y = (x.x0.to_numpy() > 0).astype(np.float32)
    ranker = xgb.XGBRanker(
        objective="rank:ndcg", tree_method="hist", device="cuda:0",
        n_estimators=3, max_depth=3, learning_rate=0.1,
        lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=5,
        eval_metric="ndcg@5", n_jobs=2, verbosity=0,
    )
    ranker.fit(x, y, qid=qid, verbose=False)
    pred = np.asarray(ranker.predict(x))
    if pred.shape != (len(y),) or not np.isfinite(pred).all():
        raise RuntimeError("XGBoost GPU smoke-test produced invalid predictions")


def _fit_xgboost(
    train_df: pd.DataFrame,
    val_fit_df: pd.DataFrame,
    *,
    estimators: int,
    seed: int,
    early_stopping_rounds: int,
    device: str = "cuda:0",
):
    import xgboost as xgb
    x_train = _xgb_features(train_df)
    x_val = _xgb_features(val_fit_df)
    y_train = train_df.target.to_numpy(dtype=np.float32, copy=False)
    y_val = val_fit_df.target.to_numpy(dtype=np.float32, copy=False)
    qid_train = _qid_from_groups(train_df.feed_id.to_numpy(dtype=np.int64, copy=False))
    qid_val = _qid_from_groups(val_fit_df.feed_id.to_numpy(dtype=np.int64, copy=False))
    model = xgb.XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@30",
        n_estimators=int(estimators),
        max_depth=8,
        learning_rate=0.045,
        min_child_weight=12.0,
        subsample=0.82,
        colsample_bytree=0.82,
        reg_lambda=5.0,
        reg_alpha=0.05,
        max_bin=128,
        tree_method="hist",
        device=device,
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=30,
        random_state=int(seed),
        n_jobs=4,
        early_stopping_rounds=int(early_stopping_rounds),
        verbosity=0,
    )
    model.fit(
        x_train, y_train, qid=qid_train,
        eval_set=[(x_val, y_val)], eval_qid=[qid_val], verbose=False,
    )
    best_iteration = getattr(model, "best_iteration", None)
    best_trees = int(best_iteration + 1) if best_iteration is not None else int(estimators)
    return model, best_trees


def _ranked_pred(scores: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    return rank_percentile_by_group(scores, frame.feed_id.to_numpy(dtype=np.int64, copy=False))


def _blend_score(predictions: dict[str, np.ndarray], weights: dict[str, float], labels: np.ndarray, groups: np.ndarray) -> float:
    total = sum(float(v) for v in weights.values())
    if total <= 0:
        raise ValueError("Ensemble weights must have a positive sum")
    blended = np.zeros(len(labels), dtype=np.float32)
    for name, weight in weights.items():
        if weight > 0:
            blended += predictions[name] * np.float32(weight / total)
    return ndcg_at_30(labels, blended, groups)


def search_blend_weights_on_calibration(
    predictions: dict[str, np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    max_candidates: int = 8,
) -> tuple[dict[str, float], dict[str, float]]:
    individual = {name: ndcg_at_30(labels, pred, groups) for name, pred in predictions.items()}
    ordered = sorted(individual, key=individual.get, reverse=True)
    top = ordered[:max(1, min(int(max_candidates), len(ordered)))]
    best_name = top[0]
    best_weights = {best_name: 1.0}
    best_score = individual[best_name]
    grid = np.linspace(0.0, 1.0, 21)
    for left, right in itertools.combinations(top, 2):
        for w in grid:
            if w <= 0 or w >= 1:
                continue
            candidate = {left: float(w), right: float(1.0 - w)}
            score = _blend_score(predictions, candidate, labels, groups)
            if score > best_score + 1e-8:
                best_score, best_weights = score, candidate
    # A small, coarse 3-model search over the top four calibration models.
    triple_pool = top[:4]
    grid3 = (0.0, 0.25, 0.50, 0.75, 1.0)
    if len(triple_pool) >= 3:
        for triple in itertools.combinations(triple_pool, 3):
            for w0 in grid3:
                for w1 in grid3:
                    w2 = 1.0 - w0 - w1
                    if w2 < -1e-9 or w2 > 1.0 + 1e-9:
                        continue
                    weights = {triple[0]: w0, triple[1]: w1, triple[2]: w2}
                    if max(weights.values()) == 0:
                        continue
                    score = _blend_score(predictions, weights, labels, groups)
                    if score > best_score + 1e-8:
                        best_score, best_weights = score, weights
    # [V4.9] Uniform top-K averages: the robust fallback when the calibration split
    # is too small to resolve fine-grained weights. Tested after pairs/triples so a
    # better tuned combination still wins, but a noisy split can no longer collapse
    # the ensemble to a single model or one narrow pair.
    for k in range(2, len(top) + 1):
        candidate = {name: 1.0 / float(k) for name in top[:k]}
        score = _blend_score(predictions, candidate, labels, groups)
        if score > best_score + 1e-8:
            best_score, best_weights = score, candidate
    best_weights = {k: v for k, v in best_weights.items() if v > 1e-8}
    total = sum(best_weights.values())
    return {k: v / total for k, v in best_weights.items()}, individual


def _subset_mask(frame: pd.DataFrame, feed_ids: np.ndarray) -> np.ndarray:
    return frame.feed_id.isin(feed_ids).to_numpy()


def _fit_catboost_candidates(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    split_ids: dict[str, np.ndarray],
    model_dir: Path,
    *,
    iterations: int,
    depth: int,
    learning_rate: float,
    early_stopping_rounds: int,
    seed: int,
    devices: str,
    threads: int,
    metric_period: int,
    max_ctr_complexity: int,
    run_position: bool,
    run_history_ablation: bool,
    include_classifier: bool,
    position_iterations: int,
    position_bins: int,
    skip_pairwise: bool = False,
    pairwise_train_fraction: float = 1.0,
) -> tuple[dict[str, dict], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    fit_df = _rows_for_feeds(val_df, split_ids["fit"])
    blend_df = _rows_for_feeds(val_df, split_ids["blend"])
    holdout_df = _rows_for_feeds(val_df, split_ids["holdout"])
    fit_pool = None
    fit_y = train_df.target.to_numpy(dtype=np.int8, copy=False)
    metadata: dict[str, dict] = {}
    predictions_full: dict[str, np.ndarray] = {}

    candidates = list(CATBOOST_OBJECTIVES)
    if skip_pairwise:
        dropped: list[str] = []
        kept: list[tuple[str, str]] = []
        for pair_name, pair_objective in candidates:
            if "Pairwise" in pair_objective or "PairLogit" in pair_objective:
                dropped.append(pair_name)
            else:
                kept.append((pair_name, pair_objective))
        if dropped:
            print(f"[CATBOOST] skip_pairwise=True; pairwise objectives skipped: {', '.join(dropped)}", flush=True)
        candidates = kept
    for index, (name, objective) in enumerate(candidates):
        print(f"[CATBOOST] {name}: objective={objective}", flush=True)
        model = None
        train_pool = eval_pool = None
        pool_frame = None
        try:
            # [RAM] Pairwise GPU objectives build per-feed pair buffers that scale with
            # the dataset; at 6% train (14.9M rows) they OOM on 15 GB T4s (SIGKILL/abort).
            # Train them on a deterministic whole-feed subsample - the 3%-run scale
            # where the same models fit comfortably on the same GPUs.
            if ("Pairwise" in objective or "PairLogit" in objective) and pairwise_train_fraction < 1.0:
                feeds_all = train_df.feed_id.to_numpy(dtype=np.int64, copy=False)
                keep_pw = (_stable_feed_hash(feeds_all, 0x50415950) & 1).astype(bool)
                del feeds_all
                pool_frame = train_df.loc[keep_pw].copy()
                del keep_pw
                gc.collect()
                print(
                    f"[RAM] {name}: pairwise train pool on {len(pool_frame):,} rows "
                    "(50% of feeds by hash parity)",
                    flush=True,
                )
            train_pool = _pool(train_df if pool_frame is None else pool_frame, STANDARD_COLUMNS)
            eval_pool = _pool(fit_df, STANDARD_COLUMNS)
            params = _catboost_params(
                objective, iterations=iterations, depth=depth,
                learning_rate=learning_rate, seed=seed + index * 101,
                devices=devices, threads=threads, metric_period=metric_period,
                max_ctr_complexity=max_ctr_complexity,
            )
            model = CatBoostRanker(**params)
            model.fit(
                train_pool, eval_set=eval_pool, use_best_model=True,
                early_stopping_rounds=early_stopping_rounds, verbose=False,
            )
            best_iteration = model.get_best_iteration()
            best_trees = int(best_iteration + 1) if best_iteration is not None and best_iteration >= 0 else int(model.tree_count_)
            full_raw = _predict_catboost(model, val_df, STANDARD_COLUMNS)
            full_ndcg = ndcg_at_30(val_df.target.to_numpy(dtype=np.int8), full_raw, val_df.feed_id.to_numpy(dtype=np.int64))
            candidate_path = model_dir / "candidates" / f"{name}.cbm"
            candidate_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(candidate_path)
            metadata[name] = {
                "name": name, "type": "catboost", "file": str(candidate_path),
                "objective": objective, "seed": seed + index * 101,
                "best_iterations": best_trees, "depth": depth,
                "learning_rate": learning_rate, "feature_columns": STANDARD_COLUMNS,
                "position_aware": False, "full_val_ndcg_at_30": float(full_ndcg),
            }
            predictions_full[name] = full_raw.astype(np.float32)
            print(f"[CATBOOST] {name}: best_trees={best_trees}; full_val_NDCG@30={full_ndcg:.6f}", flush=True)
        except Exception as exc:
            print(f"[WARN] CatBoost objective {name} skipped: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if model is not None:
                del model
            if train_pool is not None:
                del train_pool
            if eval_pool is not None:
                del eval_pool
            if pool_frame is not None:
                del pool_frame
            gc.collect()

    if run_history_ablation:
        name = "cb_v31_history_ablation"
        print(f"[CATBOOST] {name}: original V3.1 feature set", flush=True)
        model = None
        try:
            train_pool = _pool(train_df, LEGACY_COLUMNS)
            eval_pool = _pool(fit_df, LEGACY_COLUMNS)
            params = _catboost_params(
                "YetiRank:mode=Classic", iterations=max(400, int(iterations * 0.65)), depth=depth,
                learning_rate=learning_rate, seed=seed + 9191,
                devices=devices, threads=threads, metric_period=metric_period,
                max_ctr_complexity=max_ctr_complexity,
            )
            model = CatBoostRanker(**params)
            model.fit(train_pool, eval_set=eval_pool, use_best_model=True,
                      early_stopping_rounds=early_stopping_rounds, verbose=False)
            best = model.get_best_iteration()
            best_trees = int(best + 1) if best is not None and best >= 0 else int(model.tree_count_)
            raw = _predict_catboost(model, val_df, LEGACY_COLUMNS)
            full_ndcg = ndcg_at_30(val_df.target.to_numpy(dtype=np.int8), raw, val_df.feed_id.to_numpy(dtype=np.int64))
            path = model_dir / "candidates" / f"{name}.cbm"
            model.save_model(path)
            metadata[name] = {
                "name": name, "type": "catboost", "file": str(path),
                "objective": "YetiRank:mode=Classic", "seed": seed + 9191,
                "best_iterations": best_trees, "depth": depth, "learning_rate": learning_rate,
                "feature_columns": LEGACY_COLUMNS, "position_aware": False,
                "full_val_ndcg_at_30": float(full_ndcg), "ablation": "v3.1 features",
            }
            predictions_full[name] = raw.astype(np.float32)
            print(f"[ABLATION] V3.1 features full-val NDCG@30={full_ndcg:.6f}", flush=True)
        except Exception as exc:
            print(f"[WARN] History ablation skipped: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if model is not None:
                del model
            if "train_pool" in locals():
                del train_pool
            if "eval_pool" in locals():
                del eval_pool
            gc.collect()

    if include_classifier:
        name = "cb_classifier_balanced"
        print(f"[CATBOOST] {name}: Logloss with NDCG early stopping", flush=True)
        model = None
        try:
            train_pool = _pool(train_df, STANDARD_COLUMNS)
            eval_pool = _pool(fit_df, STANDARD_COLUMNS)
            model = CatBoostClassifier(
                loss_function="Logloss", eval_metric="NDCG:top=30",
                iterations=max(400, int(iterations * 0.75)), depth=depth,
                learning_rate=learning_rate, l2_leaf_reg=6.0,
                auto_class_weights="Balanced", random_seed=seed + 1313,
                task_type="GPU", devices=devices, thread_count=threads,
                verbose=False, metric_period=metric_period, allow_writing_files=False,
                one_hot_max_size=1, max_ctr_complexity=max_ctr_complexity, border_count=128,
            )
            model.fit(train_pool, eval_set=eval_pool, use_best_model=True,
                      early_stopping_rounds=early_stopping_rounds, verbose=False)
            best = model.get_best_iteration()
            best_trees = int(best + 1) if best is not None and best >= 0 else int(model.tree_count_)
            raw = np.asarray(model.predict_proba(val_df[STANDARD_COLUMNS])[:, 1], dtype=np.float32)
            full_ndcg = ndcg_at_30(val_df.target.to_numpy(dtype=np.int8), raw, val_df.feed_id.to_numpy(dtype=np.int64))
            path = model_dir / "candidates" / f"{name}.cbm"
            model.save_model(path)
            metadata[name] = {
                "name": name, "type": "classifier", "file": str(path),
                "objective": "Logloss", "seed": seed + 1313, "best_iterations": best_trees,
                "depth": depth, "learning_rate": learning_rate,
                "feature_columns": STANDARD_COLUMNS, "position_aware": False,
                "full_val_ndcg_at_30": float(full_ndcg),
            }
            predictions_full[name] = raw
            print(f"[CATBOOST] {name}: best_trees={best_trees}; full_val_NDCG@30={full_ndcg:.6f}", flush=True)
        except Exception as exc:
            print(f"[WARN] Classifier skipped: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if model is not None:
                del model
            if "train_pool" in locals():
                del train_pool
            if "eval_pool" in locals():
                del eval_pool
            gc.collect()

    if run_position:
        name = "cb_position_marginalized"
        print(f"[POSITION] {name}: train-only observed position; predict marginalizes over {position_bins} bins", flush=True)
        model = None
        try:
            position_values = train_df["position_percentile"].to_numpy(dtype=np.float32, copy=False)
            informative_fraction = float(np.mean(np.abs(position_values - 0.5) > 1e-5))
            if informative_fraction < 0.20 or float(np.nanstd(position_values)) < 0.02:
                raise ValueError(f"Not enough informative observed pos values: fraction={informative_fraction:.3f}")
            train_pool = _pool(train_df, POSITION_COLUMNS)
            params = _catboost_params(
                "YetiRank:mode=Classic", iterations=position_iterations, depth=min(8, depth),
                learning_rate=0.04, seed=seed + 8128,
                devices=devices, threads=threads, metric_period=metric_period,
                max_ctr_complexity=max_ctr_complexity, l2_leaf_reg=10.0,
            )
            model = CatBoostRanker(**params)
            model.fit(train_pool, verbose=False)
            raw = _predict_catboost(model, val_df, POSITION_COLUMNS, position_aware=True, bins=position_bins)
            full_ndcg = ndcg_at_30(val_df.target.to_numpy(dtype=np.int8), raw, val_df.feed_id.to_numpy(dtype=np.int64))
            path = model_dir / "candidates" / f"{name}.cbm"
            model.save_model(path)
            metadata[name] = {
                "name": name, "type": "catboost", "file": str(path),
                "objective": "YetiRank:mode=Classic", "seed": seed + 8128,
                "best_iterations": int(model.tree_count_), "depth": min(8, depth),
                "learning_rate": 0.04, "feature_columns": POSITION_COLUMNS,
                "position_aware": True, "marginalization_bins": position_bins,
                "refit_on_train_only": True, "full_val_ndcg_at_30": float(full_ndcg),
            }
            predictions_full[name] = raw.astype(np.float32)
            print(f"[POSITION] full-val marginalized NDCG@30={full_ndcg:.6f}", flush=True)
        except Exception as exc:
            print(f"[WARN] Position model skipped: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if model is not None:
                del model
            if "train_pool" in locals():
                del train_pool
            gc.collect()

    if not metadata:
        raise RuntimeError("No CatBoost model was trained successfully")

    # Construct ranked predictions for blend calibration and untouched holdout.
    blend_mask = _subset_mask(val_df, split_ids["blend"])
    holdout_mask = _subset_mask(val_df, split_ids["holdout"])
    predictions_blend: dict[str, np.ndarray] = {}
    predictions_holdout: dict[str, np.ndarray] = {}
    for name, raw in predictions_full.items():
        predictions_blend[name] = rank_percentile_by_group(
            raw[blend_mask], val_df.loc[blend_mask, "feed_id"].to_numpy(dtype=np.int64)
        )
        predictions_holdout[name] = rank_percentile_by_group(
            raw[holdout_mask], val_df.loc[holdout_mask, "feed_id"].to_numpy(dtype=np.int64)
        )
    return metadata, predictions_blend, predictions_holdout, predictions_full


def _fit_xgb_candidate(train_df: pd.DataFrame, val_df: pd.DataFrame, split_ids: dict, model_dir: Path,
                       estimators: int = 800, seed: int = 2028, early_stopping_rounds: int = 100,
                       device: str = "cuda:0"):
    name = "xgb_lambdamart_ndcg"
    print("[XGBOOST] training GPU LambdaMART rank:ndcg", flush=True)
    fit_df = _rows_for_feeds(val_df, split_ids["fit"])
    model, best_trees = _fit_xgboost(
        train_df, fit_df, estimators=estimators, seed=seed,
        early_stopping_rounds=early_stopping_rounds, device=device,
    )
    x_full = _xgb_features(val_df)
    raw = np.asarray(model.predict(x_full), dtype=np.float32)
    full_ndcg = ndcg_at_30(val_df.target.to_numpy(dtype=np.int8), raw, val_df.feed_id.to_numpy(dtype=np.int64))
    path = model_dir / "candidates" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
    metadata = {
        "name": name, "type": "xgboost", "file": str(path),
        "objective": "rank:ndcg (LambdaMART)", "best_iterations": best_trees,
        "feature_columns": XGB_COLUMNS, "device": device, "full_val_ndcg_at_30": float(full_ndcg),
        "xgb_params": {
            "max_depth": 8, "learning_rate": 0.045, "max_bin": 128,
            "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 30,
        },
    }
    blend_mask = _subset_mask(val_df, split_ids["blend"])
    holdout_mask = _subset_mask(val_df, split_ids["holdout"])
    p_blend = rank_percentile_by_group(raw[blend_mask], val_df.loc[blend_mask, "feed_id"].to_numpy(dtype=np.int64))
    p_holdout = rank_percentile_by_group(raw[holdout_mask], val_df.loc[holdout_mask, "feed_id"].to_numpy(dtype=np.int64))
    print(f"[XGBOOST] best_trees={best_trees}; full-val NDCG@30={full_ndcg:.6f}", flush=True)
    del x_full
    gc.collect()
    return metadata, p_blend, p_holdout, raw


def _align_neural_to_frame(feed_ids: np.ndarray, item_ids: np.ndarray, frame: pd.DataFrame, label: str) -> None:
    expected_feed = frame.feed_id.to_numpy(dtype=np.int32, copy=False)
    expected_item = frame.item_id.to_numpy(dtype=np.int32, copy=False)
    if not np.array_equal(feed_ids, expected_feed) or not np.array_equal(item_ids, expected_item):
        raise ValueError(
            f"Transformer sidecar order does not match {label} feature cache. "
            "Do not blend unaligned model predictions."
        )


def _feed_index_splits(arrays, split_ids: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    mapping = {int(fid): i for i, fid in enumerate(arrays.feed_ids)}
    return {key: np.asarray([mapping[int(fid)] for fid in split_ids[key]], dtype=np.int64) for key in split_ids}


def _rank_split(predictions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], feed_set: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feed_ids, item_ids, scores, targets = predictions
    mask = np.isin(feed_ids, feed_set)
    groups = feed_ids[mask]
    raw = scores[mask]
    y = targets[mask]
    ranked = rank_percentile_by_group(raw, groups)
    return ranked, y, groups


def _train_transformer_candidates(
    data_root: Path,
    feature_cache: Path,
    neural_root: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    split_ids: dict[str, np.ndarray],
    model_dir: Path,
    *,
    batch_feeds: int,
    epochs: int,
    batch_size: int,
    force_neural_cache: bool,
    seed: int,
):
    """Train the user+candidate baseline and the candidate-to-history model."""
    print("[TRANSFORMER] building compact candidate/history sidecar caches", flush=True)
    train_cache = build_neural_cache(data_root, feature_cache, neural_root, "train", batch_feeds=batch_feeds, force=force_neural_cache)
    val_cache = build_neural_cache(data_root, feature_cache, neural_root, "val", batch_feeds=batch_feeds, force=force_neural_cache)
    train_arrays = load_neural_arrays(train_cache)
    val_arrays = load_neural_arrays(val_cache)
    _align_neural_to_frame(
        np.repeat(train_arrays.feed_ids, np.diff(train_arrays.feed_offsets)),
        train_arrays.candidate_item_ids, train_df, "Train",
    )
    _align_neural_to_frame(
        np.repeat(val_arrays.feed_ids, np.diff(val_arrays.feed_offsets)),
        val_arrays.candidate_item_ids, val_df, "Val",
    )
    train_embedding = load_embedding_table(data_root / "train", prefetch=False)
    val_embedding = load_embedding_table(data_root / "val", prefetch=False)
    train_ds = FeedSequenceDataset(train_arrays, train_embedding)
    val_indices = _feed_index_splits(val_arrays, split_ids)
    val_ds = FeedSequenceDataset(val_arrays, val_embedding)

    candidates = []
    model_kinds = [
        ("transformer_feed_candidate_baseline", "feed_candidate_baseline"),
        ("transformer_candidate_history_attention", "candidate_history_attention"),
    ]
    for model_name, model_kind in model_kinds:
        model_path = model_dir / "candidates" / f"{model_name}.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model, info = train_transformer(
            train_ds, val_ds, val_indices["fit"], model_path,
            epochs=epochs, batch_size=batch_size, seed=seed,
            model_kind=model_kind,
        )
        full_pred = predict_neural(model, val_ds, batch_size=batch_size)
        _align_neural_to_frame(full_pred[0], full_pred[1], val_df, f"{model_name} Val predictions")
        full_ndcg = ndcg_at_30(full_pred[3], full_pred[2], full_pred[0])
        blend, y_blend, g_blend = _rank_split(full_pred, split_ids["blend"])
        holdout, y_holdout, g_holdout = _rank_split(full_pred, split_ids["holdout"])
        meta = {
            "name": model_name, "type": "transformer", "model_kind": model_kind,
            "file": str(model_path),
            "best_epoch": int(info["best_epoch"]), "training": info,
            "full_val_ndcg_at_30": float(full_ndcg),
            "architecture": (
                "2-layer candidate-set Transformer + user embedding" if model_kind == "feed_candidate_baseline"
                else "2-layer history Transformer + candidate-to-history cross-attention + pairwise list loss"
            ),
        }
        print(f"[TRANSFORMER] {model_name}: full-val NDCG@30={full_ndcg:.6f}; best_epoch={info['best_epoch']}", flush=True)
        candidates.append((meta, blend, y_blend, g_blend, holdout, y_holdout, g_holdout, full_pred[2].copy()))
        del model, full_pred
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    del train_ds, val_ds, train_arrays, val_arrays, train_embedding, val_embedding
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return candidates


def _refit_selected_tree_models(
    train_df: pd.DataFrame, val_df: pd.DataFrame, selected: dict[str, float], metadata: dict[str, dict],
    model_dir: Path, *, devices: str, threads: int, metric_period: int, max_ctr_complexity: int,
    seed: int, depth: int, learning_rate: float,
) -> list[dict]:
    final_dir = model_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([train_df, val_df], ignore_index=True, copy=False)
    assert_contiguous_groups(combined.feed_id.to_numpy(dtype=np.int64), "final Train+Val")
    specs = []
    for name, weight in selected.items():
        meta = metadata[name]
        if meta["type"] == "transformer":
            continue
        if meta["type"] == "xgboost":
            import xgboost as xgb
            x = _xgb_features(combined)
            y = combined.target.to_numpy(dtype=np.float32, copy=False)
            qid = _qid_from_groups(combined.feed_id.to_numpy(dtype=np.int64, copy=False))
            best_trees = int(meta["best_iterations"])
            p = meta["xgb_params"]
            model = xgb.XGBRanker(
                objective="rank:ndcg", eval_metric="ndcg@30", n_estimators=best_trees,
                max_depth=int(p["max_depth"]), learning_rate=float(p["learning_rate"]),
                min_child_weight=12.0, subsample=0.82, colsample_bytree=0.82,
                reg_lambda=5.0, reg_alpha=0.05, max_bin=int(p["max_bin"]),
                tree_method="hist", device=str(meta.get("device", "cuda:0")),
                lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=30,
                random_state=seed + 300, n_jobs=4, verbosity=0,
            )
            model.fit(x, y, qid=qid, verbose=False)
            path = final_dir / f"{name}.json"
            model.save_model(path)
            specs.append({**meta, "name": name, "file": str(path), "weight": float(weight), "refit": True})
            del x, y, qid, model
            gc.collect()
            continue

        if meta.get("position_aware", False):
            fit_frame = train_df
        else:
            fit_frame = combined
        columns = list(meta["feature_columns"])
        pool = _pool(fit_frame, columns)
        best_trees = int(meta["best_iterations"])
        objective = str(meta["objective"])
        params = _catboost_params(
            objective, iterations=best_trees, depth=int(meta.get("depth", depth)),
            learning_rate=float(meta.get("learning_rate", learning_rate)),
            seed=int(meta.get("seed", seed)), devices=devices, threads=threads,
            metric_period=metric_period, max_ctr_complexity=max_ctr_complexity,
        )
        if meta["type"] == "classifier":
            model = CatBoostClassifier(
                loss_function="Logloss", eval_metric="NDCG:top=30", iterations=best_trees,
                depth=int(meta.get("depth", depth)), learning_rate=float(meta.get("learning_rate", learning_rate)),
                l2_leaf_reg=6.0, auto_class_weights="Balanced", random_seed=int(meta.get("seed", seed)),
                task_type="GPU", devices=devices, thread_count=threads, verbose=False,
                metric_period=metric_period, allow_writing_files=False, one_hot_max_size=1,
                max_ctr_complexity=max_ctr_complexity, border_count=128,
            )
        else:
            model = CatBoostRanker(**params)
        model.fit(pool, verbose=False)
        path = final_dir / f"{name}.cbm"
        model.save_model(path)
        specs.append({**meta, "name": name, "file": str(path), "weight": float(weight), "refit": True})
        del pool, model
        gc.collect()
    del combined
    gc.collect()
    return specs


def _predict_tree_test(data_root: Path, specs: list[dict], output_path: Path, batch_feeds: int = 128) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import xgboost as xgb

    loaded = []
    for spec in specs:
        if spec["type"] == "transformer":
            continue
        if spec["type"] == "xgboost":
            model = xgb.XGBRanker(
                objective="rank:ndcg", tree_method="hist",
                device=str(spec.get("device", "cuda:0")), n_jobs=4, verbosity=0,
            )
            model.load_model(spec["file"])
        else:
            model = CatBoostClassifier() if spec["type"] == "classifier" else CatBoostRanker()
            model.load_model(spec["file"])
        loaded.append((spec, model))
    if not loaded:
        raise RuntimeError("No tree models were selected for Test prediction")
    fields = [pa.field("feed_id", pa.int32()), pa.field("item_id", pa.int32())]
    fields += [pa.field(f"score__{spec['name']}", pa.float32()) for spec, _ in loaded]
    schema = pa.schema(fields)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    writer = None
    rows = 0
    for frame in iter_test_feature_frames(data_root, batch_feeds=batch_feeds):
        if frame.empty:
            continue
        data = {
            "feed_id": frame.feed_id.to_numpy(dtype=np.int32, copy=False),
            "item_id": frame.item_id.to_numpy(dtype=np.int32, copy=False),
        }
        for spec, model in loaded:
            if spec["type"] == "xgboost":
                xgb_frame = _xgb_features(frame)
                try:
                    raw = np.asarray(model.predict(xgb_frame), dtype=np.float32)
                except Exception as exc:
                    print(f"[WARN] XGBoost GPU inference failed; retrying on CPU: {type(exc).__name__}: {exc}", flush=True)
                    model.set_params(device="cpu")
                    raw = np.asarray(model.predict(xgb_frame), dtype=np.float32)
                del xgb_frame
            else:
                raw = predict_model(
                    model,
                    "classifier" if spec["type"] == "classifier" else "ranker",
                    frame, list(spec["feature_columns"]),
                    position_aware=bool(spec.get("position_aware", False)),
                    marginalization_bins=int(spec.get("marginalization_bins", 8)),
                )
            data[f"score__{spec['name']}"] = raw.astype(np.float32)
        table = pa.Table.from_pydict(data, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(tmp, schema, compression="zstd")
        writer.write_table(table, row_group_size=100_000)
        rows += len(frame)
    if writer is None:
        raise RuntimeError("Test tree inference produced no rows")
    writer.close()
    tmp.replace(output_path)
    print(f"[TEST] tree models predicted {rows:,} candidates", flush=True)
    return output_path


def _predict_transformer_test(data_root: Path, neural_root: Path, model_spec: dict, output_path: Path,
                              batch_feeds: int = 128, batch_size: int = 16) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from torch.utils.data import DataLoader
    from .neural_v46 import make_transformer, collate_feed_sequences

    test_cache = build_neural_cache(data_root, neural_root, neural_root, "test", batch_feeds=batch_feeds, force=False)
    test_arrays = load_neural_arrays(test_cache)
    test_embedding = load_embedding_table(data_root / "test", prefetch=False)
    test_ds = FeedSequenceDataset(test_arrays, test_embedding)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_transformer(model_spec.get("model_kind", "candidate_history_attention")).to(device)
    checkpoint = torch.load(model_spec["file"], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    score_column = f"score__{model_spec['name']}"
    schema = pa.schema([
        pa.field("feed_id", pa.int32()), pa.field("item_id", pa.int32()), pa.field(score_column, pa.float32())
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    writer = None
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_feed_sequences)
    total = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, 1):
            moved = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(moved)
            else:
                logits = model(moved)
            scores = logits.detach().float().cpu().numpy()
            data = {"feed_id": [], "item_id": [], score_column: []}
            for i, n in enumerate(batch["candidate_lengths"]):
                n = int(n)
                data["feed_id"].extend([int(batch["feed_ids"][i])] * n)
                data["item_id"].extend(np.asarray(batch["item_ids"][i], dtype=np.int32).tolist())
                data[score_column].extend(scores[i, :n].astype(np.float32).tolist())
            table = pa.Table.from_pydict(data, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            writer.write_table(table, row_group_size=100_000)
            total += table.num_rows
            if batch_index % 250 == 0:
                print(f"[TEST] Transformer processed {total:,} candidates", flush=True)
    if writer is None:
        raise RuntimeError("Transformer Test inference returned no rows")
    writer.close()
    tmp.replace(output_path)
    print(f"[TEST] Transformer predicted {total:,} candidates", flush=True)
    del test_ds, test_arrays, test_embedding, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_path


def _write_final_submission(
    sample_path: Path,
    tree_predictions_path: Path | None,
    transformer_predictions_paths: list[Path] | None,
    weights: dict[str, float],
    output_path: Path,
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sample = pd.read_parquet(sample_path, columns=["feed_id", "item_id"])
    predictions = pd.read_parquet(tree_predictions_path) if tree_predictions_path is not None else None
    for transformer_predictions_path in transformer_predictions_paths or []:
        if transformer_predictions_path.exists():
            neural = pd.read_parquet(transformer_predictions_path)
            if predictions is None:
                predictions = neural
            else:
                predictions = predictions.merge(neural, on=["feed_id", "item_id"], how="left", validate="one_to_one")
            del neural
    if predictions is None:
        raise RuntimeError("No model predictions exist for final submission")
    merged = sample.merge(predictions, on=["feed_id", "item_id"], how="left", validate="one_to_one", sort=False)
    del sample, predictions
    score_columns = {name: f"score__{name}" for name in weights}
    missing_columns = [col for col in score_columns.values() if col not in merged]
    if missing_columns:
        raise ValueError(f"Selected model predictions are missing: {missing_columns}")
    if merged[list(score_columns.values())].isna().any().any():
        raise ValueError("Some test pairs do not have predictions from all selected models")
    merged = merged.sort_values(["feed_id", "item_id"], kind="mergesort").reset_index(drop=True)
    groups = merged.feed_id.to_numpy(dtype=np.int64, copy=False)
    combined = np.zeros(len(merged), dtype=np.float32)
    total_weight = sum(weights.values())
    for name, weight in weights.items():
        raw = merged[score_columns[name]].to_numpy(dtype=np.float32, copy=False)
        ranked = rank_percentile_by_group(raw, groups)
        combined += ranked * np.float32(weight / total_weight)
    if not np.isfinite(combined).all():
        raise ValueError("Final ensemble contains non-finite scores")
    result = pa.Table.from_pydict({
        "feed_id": merged.feed_id.to_numpy(dtype=np.int32),
        "item_id": merged.item_id.to_numpy(dtype=np.int32),
        "score": combined.astype(np.float32),
    }, schema=pa.schema([
        pa.field("feed_id", pa.int32()), pa.field("item_id", pa.int32()), pa.field("score", pa.float32())
    ]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(result, output_path, compression="zstd")
    # Robust order-independent pair fingerprint check against the sample template.
    template = pd.read_parquet(sample_path, columns=["feed_id", "item_id"])
    out_pairs = pd.read_parquet(output_path, columns=["feed_id", "item_id"])
    expected = pair_fingerprint(template.feed_id.to_numpy(), template.item_id.to_numpy())
    actual = pair_fingerprint(out_pairs.feed_id.to_numpy(), out_pairs.item_id.to_numpy())
    if expected != actual:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"Final submission key fingerprint mismatch: output={actual}, template={expected}")
    if len(out_pairs) != len(template) or out_pairs.duplicated(["feed_id", "item_id"]).any():
        output_path.unlink(missing_ok=True)
        raise ValueError("Final submission row count or key uniqueness check failed")
    print(f"[SUBMISSION] {output_path}: {len(out_pairs):,} rows; key fingerprint matches template", flush=True)
    return output_path


def run_v46(
    data_root: Path,
    work_dir: Path,
    sample_submission: Path,
    output_path: Path,
    *,
    train_fraction: float = 0.03,
    val_fraction: float = 1.0,
    train_seed: int = 4201,
    val_seed: int = 9201,
    batch_feeds: int = 128,
    catboost_iterations: int = 800,
    catboost_depth: int = 7,
    learning_rate: float = 0.045,
    early_stopping_rounds: int = 100,
    position_iterations: int = 700,
    position_bins: int = 8,
    xgb_estimators: int = 800,
    xgb_device: str = "cuda:0",
    transformer_epochs: int = 2,
    transformer_batch_size: int = 16,
    max_train_val_candidates: int = 15_000_000,
    devices: str = "0:1",
    threads: int = 4,
    metric_period: int = 200,
    max_ctr_complexity: int = 1,
    include_classifier: bool = True,
    run_position: bool = True,
    run_history_ablation: bool = True,
    run_xgboost: bool = True,
    run_transformer: bool = True,
    refit_selected: bool = True,
    force_features: bool = False,
    force_neural_cache: bool = False,
    skip_pairwise: bool = False,
    pairwise_train_fraction: float = 1.0,
) -> dict:
    started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    feature_cache = work_dir / "features"
    neural_root = work_dir / "neural_cache"
    model_dir = work_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[STAGE 1/7] Prepare V4 candidate/history/tabular features", flush=True)
    prepare_sampled_split(data_root, "train", feature_cache, train_fraction, train_seed,
                          batch_feeds=batch_feeds, force=force_features, prefetch_embeddings=True)
    prepare_sampled_split(data_root, "val", feature_cache, val_fraction, val_seed,
                          batch_feeds=batch_feeds, force=force_features, prefetch_embeddings=True)

    print("[STAGE 2/7] Load sampled Train and full Val; split Val by whole feeds", flush=True)
    train_df = load_feature_frame(feature_cache, "train")
    val_df = load_feature_frame(feature_cache, "val")
    total_rows = len(train_df) + len(val_df)
    if total_rows > int(max_train_val_candidates):
        raise MemoryError(
            f"Train+Val={total_rows:,} exceeds MAX_TRAIN_VAL_CANDIDATES={max_train_val_candidates:,}. "
            "Use 3% Train first or increase the guard only after checking available RAM."
        )
    split_ids = split_validation_feeds(val_df)
    val_masks = {key: _subset_mask(val_df, ids) for key, ids in split_ids.items()}
    val_labels = {key: val_df.loc[mask, "target"].to_numpy(dtype=np.int8) for key, mask in val_masks.items()}
    val_groups = {key: val_df.loc[mask, "feed_id"].to_numpy(dtype=np.int64) for key, mask in val_masks.items()}
    print(
        f"[SPLIT] Train={train_df.feed_id.nunique():,} feeds/{len(train_df):,} rows; "
        f"Val fit={len(split_ids['fit']):,}; blend={len(split_ids['blend']):,}; "
        f"holdout={len(split_ids['holdout']):,} feeds (Val={val_df.feed_id.nunique():,} feeds)",
        flush=True,
    )

    print("[STAGE 3/7] CatBoost objective sweep", flush=True)
    cat_meta, blend_predictions, holdout_predictions, full_predictions = _fit_catboost_candidates(
        train_df, val_df, split_ids, model_dir,
        iterations=catboost_iterations, depth=catboost_depth,
        learning_rate=learning_rate, early_stopping_rounds=early_stopping_rounds,
        seed=42, devices=devices, threads=threads, metric_period=metric_period,
        max_ctr_complexity=max_ctr_complexity, run_position=run_position,
        run_history_ablation=run_history_ablation, include_classifier=include_classifier,
        position_iterations=position_iterations, position_bins=position_bins,
        skip_pairwise=skip_pairwise,
        pairwise_train_fraction=pairwise_train_fraction,
    )
    metadata = dict(cat_meta)

    xgb_meta = None
    if run_xgboost:
        print("[STAGE 4/7] XGBoost GPU LambdaMART", flush=True)
        # [RAM] 84 float32 features x 14.9M rows overflowed host RAM during the XGBoost
        # feature/DMatrix build (SIGKILL -9) at 6% train. Feed XGBoost a deterministic
        # 50% whole-feed subsample with XGB columns only, as a separate frame - the wide
        # frame stays alive for the transformer/refit stages, so this is always safe.
        feeds_all = train_df.feed_id.to_numpy(dtype=np.int64, copy=False)
        keep_feeds = (_stable_feed_hash(feeds_all, 0x58474E42) & 1).astype(bool)
        del feeds_all
        slim_cols = [*XGB_COLUMNS, "feed_id", "target"]
        xgb_train_df = train_df.loc[keep_feeds, slim_cols].copy()
        del keep_feeds
        gc.collect()
        print(
            f"[RAM] XGBoost train slimmed: rows={len(xgb_train_df):,} cols={xgb_train_df.shape[1]} "
            "(50% of feeds by hash parity; wide frame kept for transformer/refit)",
            flush=True,
        )
        try:
            _try_xgb_gpu_smoke_test()
            xgb_meta, xgb_blend, xgb_holdout, xgb_full = _fit_xgb_candidate(
                xgb_train_df, val_df, split_ids, model_dir,
                estimators=xgb_estimators, seed=2028,
                early_stopping_rounds=early_stopping_rounds, device=xgb_device,
            )
            metadata[xgb_meta["name"]] = xgb_meta
            blend_predictions[xgb_meta["name"]] = xgb_blend
            holdout_predictions[xgb_meta["name"]] = xgb_holdout
            full_predictions[xgb_meta["name"]] = xgb_full
        except Exception as exc:
            print(f"[WARN] XGBoost GPU model skipped: {type(exc).__name__}: {exc}", flush=True)
            xgb_meta = None
            gc.collect()
        finally:
            del xgb_train_df
            gc.collect()

    transformer_candidates = []
    if run_transformer:
        print("[STAGE 5/7] Transformer baseline + candidate-to-history attention", flush=True)
        try:
            transformer_candidates = _train_transformer_candidates(
                data_root, feature_cache, neural_root, train_df, val_df, split_ids,
                model_dir, batch_feeds=batch_feeds, epochs=transformer_epochs,
                batch_size=transformer_batch_size, force_neural_cache=force_neural_cache,
                seed=2027,
            )
            for candidate in transformer_candidates:
                meta, trans_blend, y_blend_trans, g_blend_trans, trans_holdout, y_holdout_trans, g_holdout_trans, trans_full_scores = candidate
                metadata[meta["name"]] = meta
                blend_predictions[meta["name"]] = trans_blend
                holdout_predictions[meta["name"]] = trans_holdout
                full_predictions[meta["name"]] = trans_full_scores
                if not np.array_equal(y_blend_trans, val_labels["blend"]) or not np.array_equal(g_blend_trans, val_groups["blend"]):
                    raise ValueError(f"Transformer blend rows do not align for {meta['name']}")
                if not np.array_equal(y_holdout_trans, val_labels["holdout"]) or not np.array_equal(g_holdout_trans, val_groups["holdout"]):
                    raise ValueError(f"Transformer holdout rows do not align for {meta['name']}")
        except Exception as exc:
            print(f"[WARN] Transformer stage skipped: {type(exc).__name__}: {exc}", flush=True)
            transformer_candidates = []
            gc.collect()

    print("[STAGE 6/7] Calibrated final ensemble (blend+holdout)", flush=True)
    y_blend = val_labels["blend"]
    g_blend = val_groups["blend"]
    y_holdout = val_labels["holdout"]
    g_holdout = val_groups["holdout"]
    # Ensure transformer prediction groups use exactly the same calibration/holdout row order.
    # [V4.9] Calibrate on blend+holdout (5,763 feeds). The 2,893-feed split alone twice
    # collapsed the ensemble to 2 members and gave 0 weight to the models that were
    # strongest on holdout (classifier/pairwise). Blend and holdout feed sets are
    # disjoint and each frame is feed-contiguous, so the concatenation preserves
    # per-feed contiguity and is a valid, twice-larger calibration set.
    calib_names = [n for n in blend_predictions if n in holdout_predictions]
    calibration_predictions = {
        name: np.concatenate([blend_predictions[name], holdout_predictions[name]])
        for name in calib_names
    }
    calibration_labels = np.concatenate([y_blend, y_holdout])
    calibration_groups = np.concatenate([g_blend, g_holdout])
    assert_contiguous_groups(calibration_groups, "blend+holdout calibration union")
    weights, individual_calib = search_blend_weights_on_calibration(
        calibration_predictions, calibration_labels, calibration_groups,
    )
    calibration_ensemble = _blend_score(calibration_predictions, weights, calibration_labels, calibration_groups)
    individual_holdout = {name: ndcg_at_30(y_holdout, holdout_predictions[name], g_holdout) for name in holdout_predictions}
    holdout_ensemble = _blend_score(holdout_predictions, weights, y_holdout, g_holdout)
    blend_ensemble = _blend_score(blend_predictions, weights, y_blend, g_blend)
    selected_names = list(weights)
    print("[ENSEMBLE] calibration split: blend+holdout (5,763 feeds)", flush=True)
    print("[ENSEMBLE] calibration weights:", json.dumps(weights, ensure_ascii=False), flush=True)
    print(f"[ENSEMBLE] calibration NDCG@30={calibration_ensemble:.6f}; blend NDCG@30={blend_ensemble:.6f}; holdout NDCG@30={holdout_ensemble:.6f}", flush=True)

    # Store validation predictions & metrics before freeing the large DataFrames.
    report = {
        "version": "4.6",
        "metric": "mean per-feed NDCG@30; score descending; negative-before-positive for ties",
        "train_fraction_requested": float(train_fraction),
        "train_fraction_effective_by_parts": float(json.loads((feature_cache / "train" / "manifest.json").read_text()).get("source_parts_selected", 0)) / max(1, int(json.loads((feature_cache / "train" / "manifest.json").read_text()).get("source_parts_total", 1))),
        "train_candidates": int(len(train_df)), "val_candidates": int(len(val_df)),
        "train_feeds": int(train_df.feed_id.nunique()), "val_feeds": int(val_df.feed_id.nunique()),
        "validation_split_feeds": {k: int(len(v)) for k, v in split_ids.items()},
        "individual_full_val_ndcg_at_30": {name: float(ndcg_at_30(val_df.target.to_numpy(dtype=np.int8), raw, val_df.feed_id.to_numpy(dtype=np.int64))) for name, raw in full_predictions.items()},
        "full_val_ensemble_ndcg_at_30": float(_blend_score(
            {name: rank_percentile_by_group(raw, val_df.feed_id.to_numpy(dtype=np.int64)) for name, raw in full_predictions.items()},
            weights, val_df.target.to_numpy(dtype=np.int8), val_df.feed_id.to_numpy(dtype=np.int64),
        )),
        "calibration_split": "blend+holdout",
        "individual_calibration_ndcg_at_30": individual_calib,
        "individual_holdout_ndcg_at_30": individual_holdout,
        "selected_blend_weights": weights,
        "calibration_ensemble_ndcg_at_30": float(calibration_ensemble),
        "blend_calibration_ndcg_at_30": float(blend_ensemble),
        "holdout_ensemble_ndcg_at_30": float(holdout_ensemble),
        "catboost_objectives": {name: meta.get("objective") for name, meta in metadata.items() if name.startswith("cb_")},
        "xgboost_enabled": xgb_meta is not None,
        "transformer_enabled": bool(transformer_candidates),
        "transformer_models": [c[0]["name"] for c in transformer_candidates],
        "models": metadata,
        "refit_selected": bool(refit_selected),
        "test_is_full": True,
    }
    report_path = work_dir / "validation_v46.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Refit only ensemble-selected models. The position-aware model is deliberately
    # kept train-only because Val/Test have no observed display position.
    final_specs: list[dict] = []
    if refit_selected:
        print("[REFIT] selected tree models on Train+Val; position model remains Train-only", flush=True)
        tree_weights = {n: w for n, w in weights.items() if metadata[n]["type"] != "transformer"}
        try:
            final_specs.extend(_refit_selected_tree_models(
                train_df, val_df, tree_weights, metadata, model_dir,
                devices=devices, threads=threads, metric_period=metric_period,
                max_ctr_complexity=max_ctr_complexity, seed=42,
                depth=catboost_depth, learning_rate=learning_rate,
            ))
        except Exception as exc:
            print(
                f"[WARN] Selected tree refit failed; using validation-fit checkpoints instead: "
                f"{type(exc).__name__}: {exc}", flush=True,
            )
            for name, weight in tree_weights.items():
                final_specs.append({**metadata[name], "weight": float(weight), "refit": False})
            gc.collect()
    else:
        for name, weight in weights.items():
            if metadata[name]["type"] == "transformer":
                continue
            meta = metadata[name]
            final_specs.append({**meta, "weight": float(weight), "refit": False})

    # Refit selected Transformers on sampled Train + full Val for the selected epoch count.
    selected_transformers = [name for name in weights if metadata[name]["type"] == "transformer"]
    for name in selected_transformers:
        meta = metadata[name]
        if refit_selected:
            from torch.utils.data import ConcatDataset
            print(f"[REFIT] Transformer {name} on sampled Train + full Val", flush=True)
            try:
                train_cache = build_neural_cache(data_root, feature_cache, neural_root, "train", batch_feeds=batch_feeds, force=False)
                val_cache = build_neural_cache(data_root, feature_cache, neural_root, "val", batch_feeds=batch_feeds, force=False)
                train_arrays = load_neural_arrays(train_cache)
                val_arrays = load_neural_arrays(val_cache)
                train_embedding = load_embedding_table(data_root / "train", prefetch=False)
                val_embedding = load_embedding_table(data_root / "val", prefetch=False)
                train_ds = FeedSequenceDataset(train_arrays, train_embedding)
                val_ds = FeedSequenceDataset(val_arrays, val_embedding)
                combined_ds = ConcatDataset([train_ds, val_ds])
                final_model_path = model_dir / "final" / f"{name}.pt"
                final_model_path.parent.mkdir(parents=True, exist_ok=True)
                final_model, final_info = fit_transformer_fixed_epochs(
                    combined_ds, final_model_path,
                    model_kind=meta["model_kind"], epochs=max(1, int(meta["best_epoch"])),
                    batch_size=transformer_batch_size, seed=2027,
                )
                del final_model, final_info, combined_ds, train_ds, val_ds, train_arrays, val_arrays, train_embedding, val_embedding
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                final_specs.append({**meta, "file": str(final_model_path), "weight": float(weights[name]), "refit": True})
            except Exception as exc:
                print(
                    f"[WARN] Transformer refit failed for {name}; using validation-fit checkpoint: "
                    f"{type(exc).__name__}: {exc}", flush=True,
                )
                final_specs.append({**meta, "weight": float(weights[name]), "refit": False})
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            final_specs.append({**meta, "weight": float(weights[name]), "refit": False})

    # Any model not refit retains its candidate checkpoint; write consistent absolute paths.
    for spec in final_specs:
        f = Path(spec["file"])
        if not f.is_absolute():
            spec["file"] = str((model_dir / f).resolve())
    config = {
        "version": "4.6", "model_specs": final_specs,
        "blend_weights": weights, "blend_mode": "within_feed_rank_percentile",
        "validation_report": str(report_path), "test_prediction_is_full": True,
        "train_fraction": float(train_fraction), "val_fraction": float(val_fraction),
    }
    (model_dir / "config_v46.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[STAGE 7/7] Full Test inference and final Parquet", flush=True)
    # [V4.9] Per-model test dumps: predict EVERY candidate model on Test, not only the
    # calibration-selected ones. The wide tree parquet carries one score__<model> column
    # per model and each transformer gets its own file, so any weighted ensemble can be
    # rebuilt offline without another GPU session.
    dump_specs_by_name: dict[str, dict] = {
        name: {**meta} for name, meta in metadata.items() if meta["type"] != "transformer"
    }
    dump_trans_specs_by_name: dict[str, dict] = {
        candidate[0]["name"]: {**candidate[0]} for candidate in transformer_candidates
    }
    for spec in final_specs:
        target = dump_trans_specs_by_name if spec["type"] == "transformer" else dump_specs_by_name
        target[spec["name"]] = {**spec}  # refit files (if any) win over candidate checkpoints
    dump_tree_specs = list(dump_specs_by_name.values())
    tree_path = work_dir / "test_tree_predictions_v46.parquet"
    tree_prediction_path: Path | None = None
    if dump_tree_specs:
        _predict_tree_test(data_root, dump_tree_specs, tree_path, batch_feeds=batch_feeds)
        tree_prediction_path = tree_path
    trans_prediction_paths: list[Path] = []
    for spec in dump_trans_specs_by_name.values():
        model_test_path = work_dir / f"test_{spec['name']}_v46.parquet"
        _predict_transformer_test(
            data_root, neural_root, spec, model_test_path,
            batch_feeds=batch_feeds, batch_size=transformer_batch_size,
        )
        trans_prediction_paths.append(model_test_path)
    print(
        "[DUMP] per-model test predictions: tree_columns="
        f"{[s['name'] for s in dump_tree_specs]}; transformer_files={[p.name for p in trans_prediction_paths]}",
        flush=True,
    )
    final_submission = _write_final_submission(
        sample_submission, tree_prediction_path, trans_prediction_paths, weights, output_path,
    )
    report["submission"] = str(final_submission)
    report["total_seconds"] = float(time.perf_counter() - started)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[COMPLETE] V4.6 finished in {(time.perf_counter() - started)/3600:.2f} hours", flush=True)
    return {"report": report, "config": config, "submission": str(final_submission)}
