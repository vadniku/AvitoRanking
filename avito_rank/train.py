from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

from .features import BASE_NUMERIC_FEATURES, CATEGORICAL_FEATURES, LEGACY_NUMERIC_FEATURES, NUMERIC_FEATURES
from .metrics import assert_contiguous_groups, ndcg_at_30, rank_percentile_by_group
from .scoring import predict_model

MODEL_COLUMNS = [*CATEGORICAL_FEATURES, *BASE_NUMERIC_FEATURES]
POSITION_MODEL_COLUMNS = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
LEGACY_MODEL_COLUMNS = [*CATEGORICAL_FEATURES, *LEGACY_NUMERIC_FEATURES]
POSITION_FEATURE = "position_percentile"


def _cached_candidate_count(cache_dir: Path, split: str) -> int:
    if pq is None:
        raise ImportError("pyarrow is required. Install requirements.txt before training.")
    files = sorted((cache_dir / split).glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No cached {split} features found in {cache_dir / split}")
    return sum(int(pq.ParquetFile(path).metadata.num_rows) for path in files)



def _load_cache_manifest(cache_dir: Path, split: str) -> dict:
    path = cache_dir / split / "manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid feature-cache manifest: {path}") from exc


def load_feature_frame(cache_dir: Path, split: str) -> pd.DataFrame:
    files = sorted((cache_dir / split).glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No cached {split} features found in {cache_dir / split}")
    frames: list[pd.DataFrame] = []
    step = max(1, len(files) // 4)
    for i, path in enumerate(files, start=1):
        frames.append(pd.read_parquet(path))
        if i % step == 0 or i == len(files):
            print(f"[LOAD] {split}: read {i}/{len(files)} feature parts", flush=True)
    result = pd.concat(frames, ignore_index=True, copy=False)
    del frames
    gc.collect()

    required = {"feed_id", "user_id", "item_id", "category_id", "target", *NUMERIC_FEATURES}
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"Cached {split} features are missing columns: {missing}")
    result["feed_id"] = result["feed_id"].astype(np.int64, copy=False)
    for column in ("user_id", "item_id", "category_id"):
        result[column] = result[column].fillna(0).astype(np.int32, copy=False)
    result["target"] = result["target"].astype(np.int8, copy=False)
    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        result[column] = values
    if not result["target"].isin([0, 1]).all():
        raise ValueError(f"{split} target has values outside {{0, 1}}")
    if result.empty:
        raise ValueError(f"Cached {split} frame is empty")
    assert_contiguous_groups(result["feed_id"].to_numpy(), f"{split} feature frame")
    memory_gb = result.memory_usage(index=True, deep=True).sum() / (1024**3)
    print(
        f"[DATA] {split}: {len(result):,} candidates, {result['feed_id'].nunique():,} feeds, "
        f"positive_rate={result['target'].mean():.5f}, dataframe_ram={memory_gb:.2f} GB",
        flush=True,
    )
    return result


def _resolve_devices(requested: str) -> str:
    if requested.lower() != "auto":
        return requested
    from catboost.utils import get_gpu_device_count

    count = int(get_gpu_device_count())
    if count <= 0:
        raise RuntimeError("CatBoost cannot see an NVIDIA GPU. Enable GPU in Kaggle Notebook settings.")
    return ":".join(str(i) for i in range(count))


def _ranker_profile(index: int, args, seed: int) -> dict:
    profiles = [
        {"name": "ranker_d7", "depth": int(args.depth), "learning_rate": float(args.learning_rate), "l2_leaf_reg": 6.0},
        {"name": "ranker_d8", "depth": min(8, int(args.depth) + 1), "learning_rate": float(args.learning_rate) * 0.80, "l2_leaf_reg": 8.0},
        {"name": "ranker_d6", "depth": max(5, int(args.depth) - 1), "learning_rate": float(args.learning_rate) * 1.15, "l2_leaf_reg": 5.0},
    ]
    profile = profiles[index % len(profiles)].copy()
    profile["seed"] = int(seed)
    return profile


def _ranker_params(args, profile: dict, iterations: int, devices: str) -> dict:
    return {
        "loss_function": "YetiRank:mode=Classic",
        "eval_metric": "NDCG:top=30",
        "iterations": int(iterations),
        "learning_rate": float(profile["learning_rate"]),
        "depth": int(profile["depth"]),
        "l2_leaf_reg": float(profile["l2_leaf_reg"]),
        "random_seed": int(profile["seed"]),
        "task_type": "GPU",
        "devices": devices,
        "verbose": int(args.verbose),
        "metric_period": max(1, int(args.metric_period)),
        "allow_writing_files": False,
        "one_hot_max_size": 32,
        "max_ctr_complexity": int(getattr(args, "max_ctr_complexity", 1)),
        "border_count": 128,
        "thread_count": int(args.threads),
    }


def _classifier_params(args, seed: int, iterations: int, devices: str) -> dict:
    return {
        "loss_function": "Logloss",
        # Use the competition metric for early stopping, not AUC.
        "eval_metric": "NDCG:top=30",
        "iterations": int(iterations),
        "learning_rate": float(args.classifier_learning_rate),
        "depth": int(args.classifier_depth),
        "l2_leaf_reg": 6.0,
        "auto_class_weights": "Balanced",
        "random_seed": int(seed),
        "task_type": "GPU",
        "devices": devices,
        "verbose": int(args.verbose),
        "metric_period": max(1, int(args.metric_period)),
        "allow_writing_files": False,
        "one_hot_max_size": 32,
        "max_ctr_complexity": int(getattr(args, "max_ctr_complexity", 1)),
        "border_count": 128,
        "thread_count": int(args.threads),
    }


def _evaluate_weights(
    rank_predictions: dict[str, np.ndarray], weights: dict[str, float], y: np.ndarray, groups: np.ndarray
) -> float:
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("Blend weights must have a positive sum")
    prediction = np.zeros(len(y), dtype=np.float32)
    for name, weight in weights.items():
        if weight > 0:
            prediction += rank_predictions[name] * np.float32(weight / total)
    return ndcg_at_30(y, prediction, groups)


def _search_blend(
    rank_predictions: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray
) -> tuple[dict[str, float], dict[str, float]]:
    individual = {name: ndcg_at_30(y, prediction, groups) for name, prediction in rank_predictions.items()}
    ordered = sorted(individual, key=individual.get, reverse=True)
    best_weights = {ordered[0]: 1.0}
    best_score = individual[ordered[0]]
    grid = np.linspace(0.0, 1.0, 11)
    for left, right in itertools.combinations(ordered, 2):
        for left_weight in grid:
            weights = {left: float(left_weight), right: float(1.0 - left_weight)}
            score = _evaluate_weights(rank_predictions, weights, y, groups)
            if score > best_score + 1e-8:
                best_score, best_weights = score, weights
    if len(ordered) >= 3:
        top = ordered[:3]
        grid3 = np.linspace(0.0, 1.0, 6)
        for w0 in grid3:
            for w1 in grid3:
                if w0 + w1 > 1.0 + 1e-9:
                    continue
                weights = {top[0]: float(w0), top[1]: float(w1), top[2]: float(1.0 - w0 - w1)}
                score = _evaluate_weights(rank_predictions, weights, y, groups)
                if score > best_score + 1e-8:
                    best_score, best_weights = score, weights
    best_weights = {name: value for name, value in best_weights.items() if value > 1e-8}
    norm = sum(best_weights.values())
    return {name: value / norm for name, value in best_weights.items()}, individual


def _make_ranker_pool(frame: pd.DataFrame, columns: list[str] = MODEL_COLUMNS) -> Pool:
    return Pool(
        data=frame[columns], label=frame["target"], group_id=frame["feed_id"],
        cat_features=CATEGORICAL_FEATURES, feature_names=columns,
    )


def _make_classifier_pool(frame: pd.DataFrame) -> Pool:
    return Pool(
        data=frame[MODEL_COLUMNS], label=frame["target"], group_id=frame["feed_id"],
        cat_features=CATEGORICAL_FEATURES, feature_names=MODEL_COLUMNS,
    )


def _position_ranker_params(args, seed: int, iterations: int, devices: str) -> dict:
    profile = {
        "name": "ranker_position_debiased",
        "depth": min(8, int(args.depth)),
        "learning_rate": float(args.position_learning_rate),
        "l2_leaf_reg": float(args.position_l2_leaf_reg),
        "seed": int(seed),
    }
    return _ranker_params(args, profile, iterations, devices)


def train_and_save(args) -> dict:
    work_dir = Path(args.work_dir)
    model_dir = work_dir / "models"
    validation_dir = model_dir / "validation_tmp"
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(getattr(args, "cache_dir", work_dir / "features"))
    devices = _resolve_devices(args.devices)
    print(f"[GPU] CatBoost devices={devices}", flush=True)

    train_rows = _cached_candidate_count(cache_dir, "train")
    val_rows = _cached_candidate_count(cache_dir, "val")
    train_manifest = _load_cache_manifest(cache_dir, "train")
    val_manifest = _load_cache_manifest(cache_dir, "val")
    train_parts_selected = int(train_manifest.get("source_parts_selected", len(train_manifest.get("selected_parts", []))))
    train_parts_total = int(train_manifest.get("source_parts_total", 0))
    train_fraction_effective_parts = (
        train_parts_selected / train_parts_total if train_parts_total > 0 else None
    )
    total_rows = train_rows + val_rows
    if total_rows > int(args.max_train_val_candidates):
        raise MemoryError(
            f"Sampled train+val contain {total_rows:,} candidates, above safety budget "
            f"{args.max_train_val_candidates:,}. Reduce train_fraction or raise the guard only after checking RAM."
        )
    try:
        import psutil
        available_gb = psutil.virtual_memory().available / (1024**3)
        estimated_working_gb = total_rows * (len(NUMERIC_FEATURES) * 4 + 64) * 2.30 / (1024**3)
        print(f"[MEMORY GUARD] rows={total_rows:,}; estimated model-data working set={estimated_working_gb:.1f} GB; available RAM={available_gb:.1f} GB", flush=True)
        if estimated_working_gb > available_gb * 0.85:
            raise MemoryError("Estimated feature/Pandas/Pool working set exceeds 85% of currently available RAM.")
    except ImportError:
        print("[MEMORY GUARD] psutil unavailable; row-count guard only", flush=True)

    train_df = load_feature_frame(cache_dir, "train")
    val_df = load_feature_frame(cache_dir, "val")
    for frame, label in ((train_df, "train"), (val_df, "val")):
        missing = [name for name in POSITION_MODEL_COLUMNS if name not in frame]
        if missing:
            raise ValueError(f"{label} is missing model columns: {missing}")
        if frame["target"].sum() == 0:
            raise ValueError(f"{label} has no positive labels")
    position_feature_available = train_df["position_percentile"].nunique() >= 5
    if not position_feature_available:
        print(
            "[WARN] Train position feature is missing/constant; position-aware experiment will be skipped, "
            "while the standard and history models continue.",
            flush=True,
        )
    if train_df["feed_id"].nunique() < 100 or val_df["feed_id"].nunique() < 100:
        raise ValueError("Too few feeds were loaded.")

    train_feed_count = int(train_df["feed_id"].nunique())
    val_feed_count = int(val_df["feed_id"].nunique())
    y_val = val_df["target"].to_numpy(dtype=np.int8, copy=False)
    groups_val = val_df["feed_id"].to_numpy(dtype=np.int64, copy=False)
    rank_predictions: dict[str, np.ndarray] = {}
    model_metadata: dict[str, dict] = {}
    validation_dir.mkdir(parents=True, exist_ok=True)
    for old in validation_dir.glob("*.cbm"):
        old.unlink()

    train_rank_pool = _make_ranker_pool(train_df)
    val_rank_pool = _make_ranker_pool(val_df)
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds or len(seeds) > 4:
        raise ValueError("--seeds must contain between one and four integer seeds")

    for index, seed in enumerate(seeds):
        profile = _ranker_profile(index, args, seed)
        name = f"{profile['name']}_s{seed}"
        path = validation_dir / f"{name}.cbm"
        print(f"[FIT] {name}: depth={profile['depth']}; lr={profile['learning_rate']:.4f}", flush=True)
        model = CatBoostRanker(**_ranker_params(args, profile, args.iterations, devices))
        model.fit(
            train_rank_pool, eval_set=val_rank_pool, use_best_model=True,
            early_stopping_rounds=args.early_stopping_rounds, verbose=args.verbose,
        )
        best_iteration = model.get_best_iteration()
        if best_iteration is None or best_iteration < 0:
            best_iteration = model.tree_count_ - 1
        best_count = max(1, int(best_iteration) + 1)
        raw = predict_model(model, "ranker", val_df, MODEL_COLUMNS)
        rank_predictions[name] = rank_percentile_by_group(raw, groups_val)
        manual_score = ndcg_at_30(y_val, raw, groups_val)
        model.save_model(path)
        model_metadata[name] = {
            "type": "ranker", "file": path.name, "seed": seed, "profile": profile,
            "best_iterations": best_count, "tree_count": int(model.tree_count_),
            "ndcg_at_30": float(manual_score), "feature_columns": MODEL_COLUMNS,
            "position_aware": False,
        }
        print(f"[VALIDATION] {name}: trees={best_count}; NDCG@30={manual_score:.6f}", flush=True)
        del model, raw
        gc.collect()

    del train_rank_pool, val_rank_pool
    gc.collect()

    # Controlled ablation: same sampled feeds and training objective, but only
    # the exact v3.1 feature set. This quantifies the gain from Advanced History.
    history_ablation_name = "ranker_history_ablation_v31_features"
    history_score: float | None = None
    history_profile = {
        "name": "ranker_history_ablation_v31_features",
        "depth": int(args.depth),
        "learning_rate": float(args.learning_rate),
        "l2_leaf_reg": 6.0,
        "seed": int(args.history_ablation_seed),
    }
    history_pool = history_val_pool = history_model = history_raw = None
    try:
        history_pool = _make_ranker_pool(train_df, LEGACY_MODEL_COLUMNS)
        history_val_pool = _make_ranker_pool(val_df, LEGACY_MODEL_COLUMNS)
        history_model = CatBoostRanker(
            **_ranker_params(args, history_profile, args.history_ablation_iterations, devices)
        )
        print(f"[FIT] {history_ablation_name}: v3.1 feature ablation", flush=True)
        history_model.fit(
            history_pool, eval_set=history_val_pool, use_best_model=True,
            early_stopping_rounds=args.early_stopping_rounds, verbose=args.verbose,
        )
        history_best = history_model.get_best_iteration()
        if history_best is None or history_best < 0:
            history_best = history_model.tree_count_ - 1
        history_best_count = max(1, int(history_best) + 1)
        history_raw = predict_model(history_model, "ranker", val_df, LEGACY_MODEL_COLUMNS)
        history_score = ndcg_at_30(y_val, history_raw, groups_val)
        rank_predictions[history_ablation_name] = rank_percentile_by_group(history_raw, groups_val)
        history_path = validation_dir / f"{history_ablation_name}.cbm"
        history_model.save_model(history_path)
        model_metadata[history_ablation_name] = {
            "type": "ranker", "file": history_path.name, "seed": int(args.history_ablation_seed),
            "profile": history_profile, "best_iterations": history_best_count,
            "tree_count": int(history_model.tree_count_), "ndcg_at_30": float(history_score),
            "feature_columns": LEGACY_MODEL_COLUMNS, "position_aware": False,
            "ablation": "exact_v3_1_feature_set",
        }
        print(f"[ABLATION] v3.1 feature set NDCG@30={history_score:.6f}", flush=True)
        del history_model, history_pool, history_val_pool, history_raw
        gc.collect()
    except Exception as exc:
        print(f"[WARN] v3.1 history-ablation model failed; continue without this diagnostic: {type(exc).__name__}: {exc}", flush=True)
        rank_predictions.pop(history_ablation_name, None)
        model_metadata.pop(history_ablation_name, None)
        for path in validation_dir.glob(f"{history_ablation_name}*.cbm"):
            path.unlink(missing_ok=True)
        history_model = history_pool = history_val_pool = history_raw = None
        gc.collect()

    classifier_name = "classifier_balanced"
    classifier_trained = False
    if not args.skip_classifier:
        try:
            print("[FIT] CatBoostClassifier (early stopping on NDCG@30)", flush=True)
            train_cls_pool = _make_classifier_pool(train_df)
            val_cls_pool = _make_classifier_pool(val_df)
            classifier = CatBoostClassifier(**_classifier_params(args, args.classifier_seed, args.classifier_iterations, devices))
            classifier.fit(
                train_cls_pool, eval_set=val_cls_pool, use_best_model=True,
                early_stopping_rounds=args.classifier_early_stopping_rounds, verbose=args.verbose,
            )
            classifier_best = classifier.get_best_iteration()
            if classifier_best is None or classifier_best < 0:
                classifier_best = classifier.tree_count_ - 1
            classifier_best_count = max(1, int(classifier_best) + 1)
            classifier_raw = predict_model(classifier, "classifier", val_df, MODEL_COLUMNS)
            rank_predictions[classifier_name] = rank_percentile_by_group(classifier_raw, groups_val)
            classifier_score = ndcg_at_30(y_val, classifier_raw, groups_val)
            classifier_path = validation_dir / f"{classifier_name}.cbm"
            classifier.save_model(classifier_path)
            model_metadata[classifier_name] = {
                "type": "classifier", "file": classifier_path.name,
                "seed": int(args.classifier_seed), "best_iterations": classifier_best_count,
                "tree_count": int(classifier.tree_count_), "ndcg_at_30": float(classifier_score),
                "feature_columns": MODEL_COLUMNS, "position_aware": False,
            }
            classifier_trained = True
            print(f"[VALIDATION] {classifier_name}: trees={classifier_best_count}; NDCG@30={classifier_score:.6f}", flush=True)
            del classifier, classifier_raw, train_cls_pool, val_cls_pool
            gc.collect()
        except Exception as exc:
            print(f"[WARN] Classifier failed; continue with rankers: {type(exc).__name__}: {exc}", flush=True)
            classifier_trained = False
            rank_predictions.pop(classifier_name, None)
            model_metadata.pop(classifier_name, None)
            for path in validation_dir.glob(f"{classifier_name}*.cbm"):
                path.unlink(missing_ok=True)
            classifier = classifier_raw = train_cls_pool = val_cls_pool = None
            gc.collect()

    # Position-bias experiment: train on observed Train positions, evaluate on Val
    # by integrating each candidate's score over a uniform position distribution.
    position_name = "ranker_position_debiased"
    position_trained = False
    position_pool = position_model = position_raw = position_predictions = None
    if not args.skip_position_model and position_feature_available:
        try:
            print(f"[FIT] {position_name}: iterations={args.position_iterations}; marginalization_bins={args.position_bins}", flush=True)
            position_pool = _make_ranker_pool(train_df, POSITION_MODEL_COLUMNS)
            position_profile_seed = int(args.position_seed)
            position_model = CatBoostRanker(
                **_position_ranker_params(args, position_profile_seed, args.position_iterations, devices)
            )
            position_model.fit(position_pool, verbose=args.verbose)
            position_raw = predict_model(
                position_model, "ranker", val_df, POSITION_MODEL_COLUMNS,
                position_aware=True, marginalization_bins=args.position_bins,
            )
            position_predictions = rank_percentile_by_group(position_raw, groups_val)
            rank_predictions[position_name] = position_predictions
            position_score = ndcg_at_30(y_val, position_raw, groups_val)
            position_path = validation_dir / f"{position_name}.cbm"
            position_model.save_model(position_path)
            model_metadata[position_name] = {
                "type": "ranker", "file": position_path.name, "seed": position_profile_seed,
                "profile": {"name": position_name, "depth": min(8, int(args.depth)), "learning_rate": float(args.position_learning_rate), "l2_leaf_reg": float(args.position_l2_leaf_reg)},
                "best_iterations": int(position_model.tree_count_), "tree_count": int(position_model.tree_count_),
                "ndcg_at_30": float(position_score), "feature_columns": POSITION_MODEL_COLUMNS,
                "position_aware": True, "marginalization_bins": int(args.position_bins),
            }
            position_trained = True
            print(f"[VALIDATION] {position_name}: trees={position_model.tree_count_}; marginalized NDCG@30={position_score:.6f}", flush=True)
            del position_model, position_pool, position_raw, position_predictions
            gc.collect()
        except Exception as exc:
            print(f"[WARN] Position-marginalization model failed; continue with non-position models: {type(exc).__name__}: {exc}", flush=True)
            rank_predictions.pop(position_name, None)
            model_metadata.pop(position_name, None)
            for path in validation_dir.glob(f"{position_name}*.cbm"):
                path.unlink(missing_ok=True)
            position_model = position_pool = position_raw = position_predictions = None
            gc.collect()

    blend_weights, individual_scores = _search_blend(rank_predictions, y_val, groups_val)
    ensemble_score = _evaluate_weights(rank_predictions, blend_weights, y_val, groups_val)
    print("[VALIDATION] individual NDCG@30:", json.dumps(individual_scores, ensure_ascii=False), flush=True)
    print("[VALIDATION] selected blend weights:", json.dumps(blend_weights, ensure_ascii=False), flush=True)
    print(f"[VALIDATION] full-val selected NDCG@30={ensemble_score:.6f}", flush=True)

    selected_names = [name for name, weight in blend_weights.items() if weight > 0]
    if not selected_names:
        raise RuntimeError("Blend search did not select any model")
    del rank_predictions
    gc.collect()

    final_model_specs: list[dict] = []
    refit_succeeded = False
    if args.no_refit:
        print("[REFIT] disabled; use validation-fitted models", flush=True)
        for name in selected_names:
            meta = model_metadata[name]
            source_path = validation_dir / meta["file"]
            final_path = model_dir / meta["file"]
            source_path.replace(final_path)
            final_model_specs.append({**meta, "name": name, "file": final_path.name, "weight": blend_weights[name]})
    else:
        print("[REFIT] refit non-position models on sampled Train + full Val; keep debiased model trained on observed Train positions", flush=True)
        combined_df = pd.concat([train_df, val_df], ignore_index=True, copy=False)
        del train_df, val_df
        gc.collect()
        assert_contiguous_groups(combined_df["feed_id"].to_numpy(dtype=np.int64), "combined train+val")
        print(f"[REFIT DATA] {len(combined_df):,} candidates, {combined_df['feed_id'].nunique():,} feeds", flush=True)
        try:
            deferred_position_names: list[str] = []
            for name in selected_names:
                meta = model_metadata[name]
                final_path = model_dir / meta["file"]
                if meta.get("position_aware", False):
                    # Keep the validation checkpoint in place until all non-position
                    # refits have succeeded. This makes the all-model fallback atomic.
                    deferred_position_names.append(name)
                    continue
                iterations = int(meta["best_iterations"])
                if meta["type"] == "ranker":
                    profile = meta["profile"]
                    feature_columns = meta.get("feature_columns", MODEL_COLUMNS)
                    model = CatBoostRanker(**_ranker_params(args, profile, iterations, devices))
                    pool = _make_ranker_pool(combined_df, feature_columns)
                else:
                    model = CatBoostClassifier(**_classifier_params(args, args.classifier_seed, iterations, devices))
                    pool = _make_classifier_pool(combined_df)
                print(f"[REFIT] {name}: iterations={iterations}", flush=True)
                model.fit(pool, verbose=args.verbose)
                model.save_model(final_path)
                final_model_specs.append({**meta, "name": name, "file": final_path.name, "weight": blend_weights[name]})
                del model, pool
                gc.collect()
            for name in deferred_position_names:
                meta = model_metadata[name]
                source_path = validation_dir / meta["file"]
                final_path = model_dir / meta["file"]
                source_path.replace(final_path)
                final_model_specs.append({**meta, "name": name, "file": final_path.name, "weight": blend_weights[name]})
            refit_succeeded = any(not model_metadata[name].get("position_aware", False) for name in selected_names)
        except Exception as exc:
            print(f"[WARN] Refit failed; use validation-fitted models: {type(exc).__name__}: {exc}", flush=True)
            if "pool" in locals():
                pool = None
            if "model" in locals():
                model = None
            gc.collect()
            for spec in final_model_specs:
                if spec.get("file"):
                    (model_dir / spec["file"]).unlink(missing_ok=True)
            final_model_specs = []
            for name in selected_names:
                meta = model_metadata[name]
                source_path = validation_dir / meta["file"]
                final_path = model_dir / meta["file"]
                source_path.replace(final_path)
                final_model_specs.append({**meta, "name": name, "file": final_path.name, "weight": blend_weights[name]})
            refit_succeeded = False
        finally:
            if "combined_df" in locals():
                del combined_df
            gc.collect()

    report = {
        "version": "4.0",
        "metric": "mean per-feed NDCG@30; score descending; negative-before-positive for ties",
        "train_candidates": int(train_rows), "val_candidates": int(val_rows),
        "train_fraction_requested": float(args.train_fraction),
        "train_fraction_effective_by_parts": train_fraction_effective_parts,
        "train_parts_selected": train_parts_selected,
        "train_parts_total": train_parts_total,
        "train_sampling_strategy": "chronological_stratified_whole_parquet_parts_nested_across_fractions",
        "val_fraction": float(args.val_fraction),
        "val_parts_cached": int(val_manifest.get("cached_parts", 0)),
        "val_parts_total": int(val_manifest.get("source_parts_total", 0)),
        "train_feeds": train_feed_count, "val_feeds": val_feed_count,
        "individual_model_ndcg_at_30": individual_scores,
        "selected_blend_weights": blend_weights,
        "selected_full_val_ndcg_at_30": float(ensemble_score),
        "advanced_history_ablation": {
            "v3_1_feature_set_ndcg_at_30": (
                float(history_score) if history_score is not None else None
            ),
            "full_history_model_scores": {
                name: float(score) for name, score in individual_scores.items()
                if name.startswith("ranker_d")
            },
            "best_full_history_ranker": max(
                ((name, float(score)) for name, score in individual_scores.items() if name.startswith("ranker_d")),
                key=lambda item: item[1],
                default=("none", None),
            )[0],
            "feature_set_delta_best_full_minus_v3_1": (
                float(max(score for name, score in individual_scores.items() if name.startswith("ranker_d")) - history_score)
                if history_score is not None and any(name.startswith("ranker_d") for name in individual_scores)
                else None
            ),
        },
        "position_bias_experiment": {
            "enabled": position_trained,
            "train_feature": POSITION_FEATURE,
            "marginalization_bins": int(args.position_bins),
            "score": model_metadata.get(position_name, {}).get("ndcg_at_30"),
        },
        "models": model_metadata,
        "classifier_trained": classifier_trained,
        "devices": devices,
        "feature_count": len(MODEL_COLUMNS),
        "position_feature_count": len(POSITION_MODEL_COLUMNS),
        "feature_columns": MODEL_COLUMNS,
        "position_feature_columns": POSITION_MODEL_COLUMNS,
        "blend_mode": "within_feed_rank_percentile",
        "refit_non_position_models_on_sampled_train_plus_full_val": refit_succeeded,
    }
    (work_dir / "validation_v4.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    config = {
        "version": "4.0",
        "feature_cache_version": 4,
        "model_specs": final_model_specs,
        "feature_columns": MODEL_COLUMNS,
        "position_feature_columns": POSITION_MODEL_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "blend_weights": blend_weights,
        "blend_mode": "within_feed_rank_percentile",
        "validation_ndcg_at_30": float(ensemble_score),
        "train_fraction": float(args.train_fraction),
        "train_fraction_effective_by_parts": train_fraction_effective_parts,
        "train_parts_selected": train_parts_selected,
        "train_parts_total": train_parts_total,
        "val_fraction": float(args.val_fraction),
        "sampling_strategy": "chronological_stratified_whole_parquet_parts_nested_across_fractions",
        "refit_non_position_models": refit_succeeded,
        "test_prediction_is_full": True,
        "devices": devices,
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] V4 models and config saved to {model_dir}", flush=True)
    return config
