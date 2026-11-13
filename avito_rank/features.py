from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # Allows feature math unit tests outside the Kaggle I/O runtime.
    pa = None
    pq = None


def _require_pyarrow() -> None:
    if pa is None or pq is None:
        raise ImportError("pyarrow is required for Parquet input/output. Install requirements.txt.")

EMBED_DIM = 128
BASE_FEATURES = [f"f{i}" for i in range(1, 6)]
CATEGORICAL_FEATURES = ["user_id", "item_id", "category_id"]

PAIR_PRODUCTS = [f"f{i}_mul_f{j}" for i in range(1, 6) for j in range(i + 1, 6)]
BLOCK_DOT_FEATURES = [f"user_item_block_dot_{i:02d}" for i in range(8)]

HISTORY_WINDOWS = (30, 64, 128, 256)
HISTORY_SIM_FEATURES = [
    "history_candidate_similarity_all_max",
    "history_candidate_similarity_all_mean",
    "history_candidate_similarity_all_top5_mean",
    "history_candidate_similarity_all_top10_mean",
    "history_candidate_similarity_all_recent_weighted",
    "history_candidate_similarity_recent10_top5_mean",
    "history_same_category_similarity_max",
    "history_same_category_similarity_mean",
    "history_same_category_similarity_top5_mean",
    "history_same_category_similarity_recent_weighted",
    "history_top_event_type_similarity_max",
    "history_top_event_type_similarity_mean",
    "history_latest_event_type_similarity_max",
    "history_latest_event_type_similarity_mean",
    "history_top_event_source_similarity_max",
    "history_top_event_source_similarity_mean",
    "history_latest_event_source_similarity_max",
    "history_latest_event_source_similarity_mean",
    "history_same_category_top_event_type_fraction",
    "history_same_category_top_event_source_fraction",
]
for _window in HISTORY_WINDOWS:
    HISTORY_SIM_FEATURES.extend([
        f"history_candidate_similarity_recent{_window}_max",
        f"history_candidate_similarity_recent{_window}_mean",
        f"history_candidate_similarity_recent{_window}_top5_mean",
    ])

NUMERIC_FEATURES: list[str] = [*BASE_FEATURES]
NUMERIC_FEATURES += [f"{name}_rank" for name in BASE_FEATURES]
NUMERIC_FEATURES += [f"{name}_z" for name in BASE_FEATURES]
NUMERIC_FEATURES += PAIR_PRODUCTS
NUMERIC_FEATURES += [
    "item_embedding_present",
    "item_embedding_norm",
    "user_embedding_norm",
    "user_item_dot",
    "user_item_cosine",
    "user_item_l2",
    *BLOCK_DOT_FEATURES,
    "feed_size",
    "timestamp_day",
    "timestamp_hour_sin",
    "timestamp_hour_cos",
    "timestamp_dow_sin",
    "timestamp_dow_cos",
    "history_len",
    "history_unique_categories",
    "history_unique_items",
    "history_unique_event_types",
    "history_unique_event_sources",
    "history_embedding_coverage",
    "history_top_event_type_fraction",
    "history_top_event_source_fraction",
    "history_user_sim_mean",
    "history_user_sim_max",
    "history_user_sim_recent_weighted",
    "history_same_category_count",
    "history_same_category_recent_weighted",
    "history_same_category_latest_age",
    "history_category_is_top",
    "history_category_is_latest",
    "history_same_item_seen",
    "history_candidate_similarity_weighted_mean",
    "history_candidate_similarity_recent10_max",
    "history_candidate_similarity_recent10_mean",
    "history_candidate_similarity_recent5_max",
    "history_candidate_similarity_latest",
    "category_feed_count",
    "category_feed_fraction",
    "category_is_feed_majority",
    *HISTORY_SIM_FEATURES,
    "history_candidate_category_event_count",
    "history_candidate_category_event_recent_weighted",
    "history_candidate_category_last_age",
    "history_item_seen_last_age",
    "history_recent10_event_type_top_fraction",
    "history_recent30_event_type_top_fraction",
    "history_recent10_event_source_top_fraction",
    "history_recent30_event_source_top_fraction",
    "position_percentile",
]
BASE_NUMERIC_FEATURES = [name for name in NUMERIC_FEATURES if name != "position_percentile"]

# Exact v3.1 numeric feature set, retained for a controlled history-feature ablation.
LEGACY_NUMERIC_FEATURES = [*BASE_FEATURES]
LEGACY_NUMERIC_FEATURES += [f"{name}_rank" for name in BASE_FEATURES]
LEGACY_NUMERIC_FEATURES += [f"{name}_z" for name in BASE_FEATURES]
LEGACY_NUMERIC_FEATURES += PAIR_PRODUCTS
LEGACY_NUMERIC_FEATURES += [
    "item_embedding_present", "item_embedding_norm", "user_embedding_norm",
    "user_item_dot", "user_item_cosine", "user_item_l2", *BLOCK_DOT_FEATURES,
    "feed_size", "timestamp_day", "timestamp_hour_sin", "timestamp_hour_cos",
    "timestamp_dow_sin", "timestamp_dow_cos", "history_len",
    "history_unique_categories", "history_unique_items", "history_unique_event_types",
    "history_unique_event_sources", "history_embedding_coverage",
    "history_top_event_type_fraction", "history_top_event_source_fraction",
    "history_user_sim_mean", "history_user_sim_max", "history_user_sim_recent_weighted",
    "history_same_category_count", "history_same_category_recent_weighted",
    "history_same_category_latest_age", "history_category_is_top", "history_category_is_latest",
    "history_same_item_seen", "history_candidate_similarity_weighted_mean",
    "history_candidate_similarity_recent10_max", "history_candidate_similarity_recent10_mean",
    "history_candidate_similarity_recent5_max", "history_candidate_similarity_latest",
    "category_feed_count", "category_feed_fraction", "category_is_feed_majority",
]

REQUIRED_COLUMNS = [
    "feed_id",
    "timestamp",
    "user_id",
    "category_id",
    *BASE_FEATURES,
    "item_id__embedding_idx",
    "item_id",
    "user_embedding",
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]

FEATURE_CACHE_VERSION = 4


def _arr(value: Any, dtype: Any, length: int | None = None, fill: int | float = 0) -> np.ndarray:
    if value is None:
        out = np.empty(0, dtype=dtype)
    else:
        out = np.asarray(value, dtype=dtype).reshape(-1)
    if length is not None:
        if len(out) < length:
            padded = np.full(length, fill, dtype=dtype)
            padded[: len(out)] = out
            out = padded
        elif len(out) > length:
            out = out[:length]
    return out


def _rank_fraction(values: np.ndarray) -> np.ndarray:
    """Average ascending ranks / n; ties get their average rank."""
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    average_ranks = (starts.astype(np.float64) + 1.0 + ends.astype(np.float64)) / 2.0
    sorted_ranks = np.repeat(average_ranks / n, ends - starts).astype(np.float32)
    result = np.empty(n, dtype=np.float32)
    result[order] = sorted_ranks
    return result


def _cosine_rows_to_vector(matrix: np.ndarray, vector: np.ndarray, row_norms: np.ndarray | None = None) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    if row_norms is None:
        row_norms = np.linalg.norm(matrix, axis=1)
    vector_norm = float(np.linalg.norm(vector))
    dots = matrix @ vector
    denom = row_norms * vector_norm
    return np.divide(dots, denom, out=np.zeros(len(dots), dtype=np.float32), where=denom > 1e-8)


def load_embedding_table(split_dir: Path, prefetch: bool = False) -> np.memmap:
    emb_dir = split_dir / "item_embeddings"
    meta_path = emb_dir / "data.meta"
    data_path = emb_dir / "data.memmap"
    if not meta_path.exists() or not data_path.exists():
        raise FileNotFoundError(
            f"Embedding files are required but missing: {meta_path} / {data_path}. "
            "Check that the official archive was extracted without changing its directory structure."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dtype = np.dtype(meta["dtype"])
    shape = tuple(int(x) for x in meta["shape"])
    order = str(meta.get("order", "C"))
    if len(shape) != 2 or shape[1] != EMBED_DIM:
        raise ValueError(f"Expected embedding shape (N, {EMBED_DIM}), got {shape}")
    expected_bytes = int(np.prod(shape)) * dtype.itemsize
    actual_bytes = data_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Embedding file size mismatch: expected {expected_bytes:,} bytes from metadata, "
            f"found {actual_bytes:,} bytes ({data_path})"
        )
    if shape[0] == 0:
        raise ValueError(f"Embedding table is empty: {data_path}")
    table = np.memmap(data_path, dtype=dtype, mode="r", shape=shape, order=order)
    print(f"[EMBEDDINGS] {split_dir.name}: shape={shape}, dtype={dtype}, mode=memmap", flush=True)
    if prefetch:
        started = time.perf_counter()
        checksum = 0
        block_rows = max(1, (64 * 1024 * 1024) // (shape[1] * dtype.itemsize))
        for begin in range(0, shape[0], block_rows):
            block = table[begin : min(shape[0], begin + block_rows)]
            checksum += int(np.asarray(block).sum(dtype=np.int64))
        print(f"[EMBEDDINGS] {split_dir.name}: sequential prefetch completed in {time.perf_counter() - started:.1f}s; checksum={checksum % 997}", flush=True)
    return table


def _safe_topk_mean(values: np.ndarray, k: int = 5) -> np.ndarray:
    """Row-wise mean of the largest available values; input is 2-D."""
    if values.ndim != 2:
        raise ValueError("values must be a 2-D matrix")
    rows, cols = values.shape
    if cols == 0:
        return np.zeros(rows, dtype=np.float32)
    take = min(int(k), cols)
    selected = np.partition(values, cols - take, axis=1)[:, -take:]
    return selected.mean(axis=1).astype(np.float32)


def _similarity_summary(similarity: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-candidate max, mean and top-5 mean over selected history columns."""
    m = similarity.shape[0]
    if not np.any(mask):
        zero = np.zeros(m, dtype=np.float32)
        return zero, zero.copy(), zero.copy()
    values = similarity[:, mask]
    return (
        values.max(axis=1).astype(np.float32),
        values.mean(axis=1).astype(np.float32),
        _safe_topk_mean(values, 5),
    )


def build_feed_features(feed: dict[str, Any], embedding_table: np.ndarray) -> dict[str, np.ndarray]:
    """Build per-candidate features, including full candidate-to-history matching.

    History is at most 256 events, so an M x H similarity matrix is small and
    avoids the much larger M x H x 128 tensor. Missing embedding indices (-1)
    are excluded explicitly.
    """
    item_ids = _arr(feed.get("item_id"), np.int64)
    m = len(item_ids)
    if m == 0:
        return {}
    if np.unique(item_ids).size != m:
        raise ValueError(f"Duplicate item_id inside feed_id={feed.get('feed_id')}")

    cats = _arr(feed.get("category_id"), np.int32, m, 0)
    base = {
        name: np.nan_to_num(_arr(feed.get(name), np.float32, m, 0), nan=0.0, posinf=0.0, neginf=0.0)
        for name in BASE_FEATURES
    }
    timestamp = int(feed.get("timestamp") or 0)
    user_vec = _arr(feed.get("user_embedding"), np.float32, EMBED_DIM, 0)
    user_norm = float(np.linalg.norm(user_vec))

    candidate_idx = _arr(feed.get("item_id__embedding_idx"), np.int64, m, -1)
    candidate_valid = (candidate_idx >= 0) & (candidate_idx < embedding_table.shape[0])
    candidate_vec = np.zeros((m, EMBED_DIM), dtype=np.float32)
    if candidate_valid.any():
        candidate_vec[candidate_valid] = embedding_table[candidate_idx[candidate_valid]].astype(np.float32)
    candidate_norm = np.linalg.norm(candidate_vec, axis=1).astype(np.float32)
    user_dot = (candidate_vec @ user_vec).astype(np.float32)
    denominator = candidate_norm * max(user_norm, 1e-8)
    user_cosine = np.divide(
        user_dot, denominator, out=np.zeros(m, dtype=np.float32), where=denominator > 1e-8
    )
    l2_squared = np.maximum(candidate_norm * candidate_norm + user_norm * user_norm - 2.0 * user_dot, 0.0)
    user_l2 = np.sqrt(l2_squared).astype(np.float32)

    elementwise = candidate_vec * user_vec[None, :]
    block_dots = {
        f"user_item_block_dot_{block:02d}": elementwise[:, block * 16 : (block + 1) * 16].sum(axis=1).astype(np.float32)
        for block in range(8)
    }

    hist_items = _arr(feed.get("history__item_id"), np.int64)
    h = len(hist_items)
    hist_cats = _arr(feed.get("history__category_id"), np.int32, h, 0)
    hist_types = _arr(feed.get("history__event_type"), np.int32, h, 0)
    hist_sources = _arr(feed.get("history__event_source"), np.int32, h, 0)
    hist_idx = _arr(feed.get("history__item_id__embedding_idx"), np.int64, h, -1)
    history_valid = (hist_idx >= 0) & (hist_idx < embedding_table.shape[0])
    valid_ages = np.flatnonzero(history_valid).astype(np.int32)
    history_coverage = float(history_valid.sum() / max(h, 1))

    user_hist_mean = user_hist_max = user_hist_recent = 0.0
    candidate_hist_weighted_cos = np.zeros(m, dtype=np.float32)
    candidate_hist_recent_max = np.zeros(m, dtype=np.float32)
    candidate_hist_recent_mean = np.zeros(m, dtype=np.float32)
    candidate_hist_recent5_max = np.zeros(m, dtype=np.float32)
    candidate_hist_latest = np.zeros(m, dtype=np.float32)
    hist_sim_features = {name: np.zeros(m, dtype=np.float32) for name in HISTORY_SIM_FEATURES}
    same_category_count = np.zeros(m, dtype=np.float32)
    same_category_weight = np.zeros(m, dtype=np.float32)
    same_category_age = np.full(m, h + 1, dtype=np.float32)
    same_category_event_count = np.zeros(m, dtype=np.float32)
    same_category_event_weight = np.zeros(m, dtype=np.float32)
    same_category_last_age = np.full(m, h + 1, dtype=np.float32)
    same_category_type_fraction = np.zeros(m, dtype=np.float32)
    same_category_source_fraction = np.zeros(m, dtype=np.float32)
    item_last_age = np.full(m, h + 1, dtype=np.float32)

    valid_hist_cats = hist_cats[hist_cats > 0]
    valid_hist_types = hist_types[hist_types > 0]
    valid_hist_sources = hist_sources[hist_sources > 0]
    type_values, type_counts = (np.unique(valid_hist_types, return_counts=True) if len(valid_hist_types) else (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)))
    source_values, source_counts = (np.unique(valid_hist_sources, return_counts=True) if len(valid_hist_sources) else (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)))
    top_type = int(type_values[int(np.argmax(type_counts))]) if len(type_values) else 0
    top_source = int(source_values[int(np.argmax(source_counts))]) if len(source_values) else 0
    latest_type = int(hist_types[0]) if h else 0
    latest_source = int(hist_sources[0]) if h else 0

    if len(valid_ages):
        hist_vec = embedding_table[hist_idx[history_valid]].astype(np.float32)
        hist_norms = np.linalg.norm(hist_vec, axis=1).astype(np.float32)
        user_hist_cos = _cosine_rows_to_vector(hist_vec, user_vec, hist_norms)
        user_hist_mean = float(user_hist_cos.mean())
        user_hist_max = float(user_hist_cos.max())
        hist_weights = np.exp(-valid_ages.astype(np.float32) / 30.0)
        weights_sum = max(float(hist_weights.sum()), 1e-8)
        user_hist_recent = float(np.dot(user_hist_cos, hist_weights) / weights_sum)

        cand_unit = np.divide(
            candidate_vec, candidate_norm[:, None], out=np.zeros_like(candidate_vec),
            where=candidate_norm[:, None] > 1e-8,
        )
        hist_unit = np.divide(
            hist_vec, hist_norms[:, None], out=np.zeros_like(hist_vec),
            where=hist_norms[:, None] > 1e-8,
        )
        similarity = np.clip(cand_unit @ hist_unit.T, -1.0, 1.0).astype(np.float32)
        recency_weights = np.exp(-valid_ages.astype(np.float32) / 30.0)
        recency_weights /= max(float(recency_weights.sum()), 1e-8)

        all_mask = np.ones(len(valid_ages), dtype=bool)
        all_max, all_mean, all_top5 = _similarity_summary(similarity, all_mask)
        hist_sim_features["history_candidate_similarity_all_max"] = all_max
        hist_sim_features["history_candidate_similarity_all_mean"] = all_mean
        hist_sim_features["history_candidate_similarity_all_top5_mean"] = all_top5
        hist_sim_features["history_candidate_similarity_all_top10_mean"] = _safe_topk_mean(similarity, 10)
        hist_sim_features["history_candidate_similarity_all_recent_weighted"] = (similarity @ recency_weights).astype(np.float32)
        recent10_mask = valid_ages < 10
        if recent10_mask.any():
            hist_sim_features["history_candidate_similarity_recent10_top5_mean"] = _safe_topk_mean(similarity[:, recent10_mask], 5)

        for window in HISTORY_WINDOWS:
            mask = valid_ages < window
            mx, mean, top5 = _similarity_summary(similarity, mask)
            hist_sim_features[f"history_candidate_similarity_recent{window}_max"] = mx
            hist_sim_features[f"history_candidate_similarity_recent{window}_mean"] = mean
            hist_sim_features[f"history_candidate_similarity_recent{window}_top5_mean"] = top5

        same_cat_matrix = (cats[:, None] > 0) & (cats[:, None] == hist_cats[valid_ages][None, :])
        same_cat_count = same_cat_matrix.sum(axis=1).astype(np.float32)
        same_category_count = same_cat_count
        same_category_weight = (same_cat_matrix @ recency_weights).astype(np.float32) * weights_sum
        same_category_age = np.full(m, h + 1, dtype=np.float32)
        same_category_last_age = np.full(m, h + 1, dtype=np.float32)
        same_cat_similarity = np.where(same_cat_matrix, similarity, -2.0)
        has_same_cat = same_cat_matrix.any(axis=1)
        if has_same_cat.any():
            same_category_age[has_same_cat] = np.min(
                np.where(same_cat_matrix, valid_ages[None, :], h + 1), axis=1
            )[has_same_cat].astype(np.float32)
            same_category_last_age = same_category_age.copy()
            vals = same_cat_similarity[has_same_cat]
            hist_sim_features["history_same_category_similarity_max"][has_same_cat] = np.max(vals, axis=1)
            # Exclude non-matching history events from the mean. Their sentinel
            # value (-2) is only for top-k selection and must never enter the average.
            same_cat_values = np.where(
                same_cat_matrix[has_same_cat], similarity[has_same_cat], 0.0
            )
            hist_sim_features["history_same_category_similarity_mean"][has_same_cat] = (
                same_cat_values.sum(axis=1) / np.maximum(same_cat_count[has_same_cat], 1.0)
            ).astype(np.float32)
            # Vectorized top-5 mean; -2 is below the valid cosine range [-1, 1].
            top_take = min(5, same_cat_similarity.shape[1])
            top_values = np.partition(same_cat_similarity, -top_take, axis=1)[:, -top_take:]
            top_values = np.where(top_values > -1.0001, top_values, 0.0)
            top_counts = np.minimum(same_cat_count, 5.0)
            hist_sim_features["history_same_category_similarity_top5_mean"] = np.divide(
                top_values.sum(axis=1), top_counts,
                out=np.zeros(m, dtype=np.float32), where=top_counts > 0,
            ).astype(np.float32)
            hist_sim_features["history_same_category_similarity_recent_weighted"] = (
                np.where(same_cat_matrix, similarity, 0.0) @ recency_weights
            ).astype(np.float32) * weights_sum

        top_type_mask = (hist_types[valid_ages] == top_type) if top_type > 0 else np.zeros(len(valid_ages), bool)
        latest_type_mask = (hist_types[valid_ages] == latest_type) if latest_type > 0 else np.zeros(len(valid_ages), bool)
        top_source_mask = (hist_sources[valid_ages] == top_source) if top_source > 0 else np.zeros(len(valid_ages), bool)
        latest_source_mask = (hist_sources[valid_ages] == latest_source) if latest_source > 0 else np.zeros(len(valid_ages), bool)
        for mask, prefix in (
            (top_type_mask, "history_top_event_type"),
            (latest_type_mask, "history_latest_event_type"),
            (top_source_mask, "history_top_event_source"),
            (latest_source_mask, "history_latest_event_source"),
        ):
            mx, mean, _ = _similarity_summary(similarity, mask)
            hist_sim_features[f"{prefix}_similarity_max"] = mx
            hist_sim_features[f"{prefix}_similarity_mean"] = mean

        # Event-type/source proportions are computed from the full category history
        # below, independently of embedding coverage.

        recent_n = min(10, len(valid_ages))
        recent_similarity = similarity[:, :recent_n]
        candidate_hist_recent_max = recent_similarity.max(axis=1)
        candidate_hist_recent_mean = recent_similarity.mean(axis=1)
        candidate_hist_recent5_max = recent_similarity[:, : min(5, recent_n)].max(axis=1)
        candidate_hist_latest = recent_similarity[:, 0]
        candidate_hist_weighted_cos = hist_sim_features["history_candidate_similarity_all_recent_weighted"]

    # Exact item recency is independent of embedding coverage. Build a compact
    # sorted lookup once rather than scanning all H history ids for every M candidate.
    if h:
        positive_history_items = hist_items > 0
        if positive_history_items.any():
            positive_history_positions = np.flatnonzero(positive_history_items)
            unique_items, first_filtered_positions = np.unique(
                hist_items[positive_history_items], return_index=True
            )
            # np.unique returns sorted item ids and the first occurrence in the
            # filtered history; map it back to original newest-to-oldest indices.
            first_positions = positive_history_positions[first_filtered_positions]
            candidate_positions = np.searchsorted(unique_items, item_ids)
            in_range = candidate_positions < len(unique_items)
            matched = np.zeros(m, dtype=bool)
            matched[in_range] = unique_items[candidate_positions[in_range]] == item_ids[in_range]
            if matched.any():
                item_last_age[matched] = first_positions[candidate_positions[matched]].astype(np.float32)

    # Category-level frequency features, retaining candidate-specific matches.
    valid_cat_mask = hist_cats > 0
    valid_cat_ages = np.flatnonzero(valid_cat_mask).astype(np.float32)
    if len(valid_hist_cats):
        unique_hist_cats, hist_cat_inverse, hist_cat_counts = np.unique(
            valid_hist_cats, return_inverse=True, return_counts=True
        )
        hist_cat_weights = np.bincount(
            hist_cat_inverse,
            weights=np.exp(-valid_cat_ages / 30.0),
            minlength=len(unique_hist_cats),
        ).astype(np.float32)
        hist_cat_latest_age = np.full(len(unique_hist_cats), h + 1, dtype=np.int32)
        np.minimum.at(hist_cat_latest_age, hist_cat_inverse, valid_cat_ages.astype(np.int32))

        # Event-aware history summaries are computed once per category, then
        # broadcast to candidates through a vectorized category lookup.
        event_known = hist_types[valid_cat_mask] > 0
        source_known = hist_sources[valid_cat_mask] > 0
        hist_cat_event_count = np.bincount(
            hist_cat_inverse, weights=event_known.astype(np.float32), minlength=len(unique_hist_cats)
        ).astype(np.float32)
        hist_cat_event_recent_weight = np.bincount(
            hist_cat_inverse,
            weights=event_known.astype(np.float32) * np.exp(-valid_cat_ages / 30.0),
            minlength=len(unique_hist_cats),
        ).astype(np.float32)
        hist_cat_event_latest_age = np.full(len(unique_hist_cats), h + 1, dtype=np.int32)
        event_rows = np.flatnonzero(event_known)
        if len(event_rows):
            np.minimum.at(hist_cat_event_latest_age, hist_cat_inverse[event_rows], valid_cat_ages[event_rows].astype(np.int32))

        hist_cat_type_top_fraction = np.zeros(len(unique_hist_cats), dtype=np.float32)
        hist_cat_source_top_fraction = np.zeros(len(unique_hist_cats), dtype=np.float32)
        for category_index in range(len(unique_hist_cats)):
            rows = hist_cat_inverse == category_index
            types_for_category = hist_types[valid_cat_mask][rows]
            sources_for_category = hist_sources[valid_cat_mask][rows]
            types_for_category = types_for_category[types_for_category > 0]
            sources_for_category = sources_for_category[sources_for_category > 0]
            if len(types_for_category):
                hist_cat_type_top_fraction[category_index] = np.unique(types_for_category, return_counts=True)[1].max() / len(types_for_category)
            if len(sources_for_category):
                hist_cat_source_top_fraction[category_index] = np.unique(sources_for_category, return_counts=True)[1].max() / len(sources_for_category)

        top_history_category = int(unique_hist_cats[int(np.argmax(hist_cat_counts))])
        hist_cat_positions = np.searchsorted(unique_hist_cats, cats)
        hist_cat_positions = np.clip(hist_cat_positions, 0, len(unique_hist_cats) - 1)
        hist_cat_match = (cats > 0) & (unique_hist_cats[hist_cat_positions] == cats)
        same_category_count[hist_cat_match] = hist_cat_counts[hist_cat_positions[hist_cat_match]]
        same_category_weight[hist_cat_match] = hist_cat_weights[hist_cat_positions[hist_cat_match]]
        same_category_age[hist_cat_match] = hist_cat_latest_age[hist_cat_positions[hist_cat_match]]
        same_category_event_count[hist_cat_match] = hist_cat_event_count[hist_cat_positions[hist_cat_match]]
        same_category_event_weight[hist_cat_match] = hist_cat_event_recent_weight[hist_cat_positions[hist_cat_match]]
        same_category_last_age[hist_cat_match] = hist_cat_event_latest_age[hist_cat_positions[hist_cat_match]]
        same_category_type_fraction[hist_cat_match] = hist_cat_type_top_fraction[hist_cat_positions[hist_cat_match]]
        same_category_source_fraction[hist_cat_match] = hist_cat_source_top_fraction[hist_cat_positions[hist_cat_match]]
        n_unique_hist_categories = len(unique_hist_cats)
    else:
        top_history_category = 0
        n_unique_hist_categories = 0

    type_counts = np.unique(valid_hist_types, return_counts=True)[1] if len(valid_hist_types) else np.zeros(0, dtype=np.int64)
    source_counts = np.unique(valid_hist_sources, return_counts=True)[1] if len(valid_hist_sources) else np.zeros(0, dtype=np.int64)
    n_unique_types = int(len(type_counts))
    n_unique_sources = int(len(source_counts))
    top_type_fraction = float(type_counts.max() / type_counts.sum()) if len(type_counts) else 0.0
    top_source_fraction = float(source_counts.max() / source_counts.sum()) if len(source_counts) else 0.0

    latest_history_category = int(hist_cats[0]) if h else 0
    category_is_top = (cats == top_history_category).astype(np.float32) if top_history_category > 0 else np.zeros(m, np.float32)
    category_is_latest = (cats == latest_history_category).astype(np.float32) if latest_history_category > 0 else np.zeros(m, np.float32)
    history_same_item_seen = np.isin(item_ids, hist_items[hist_items > 0]).astype(np.float32) if h else np.zeros(m, np.float32)

    # Category proportions and event diversity in recent history windows.
    def recent_top_fraction(values: np.ndarray, window: int) -> float:
        selected = values[: min(window, len(values))]
        selected = selected[selected > 0]
        if not len(selected):
            return 0.0
        return float(np.unique(selected, return_counts=True)[1].max() / len(selected))

    recent10_type_fraction = recent_top_fraction(hist_types, 10)
    recent30_type_fraction = recent_top_fraction(hist_types, 30)
    recent10_source_fraction = recent_top_fraction(hist_sources, 10)
    recent30_source_fraction = recent_top_fraction(hist_sources, 30)

    _, inverse, category_counts = np.unique(cats, return_inverse=True, return_counts=True)
    feed_category_count = category_counts[inverse].astype(np.float32)
    max_category_count = float(category_counts.max()) if len(category_counts) else 0.0

    # Position is observed only in Train. Missing validation/test positions get 0.5;
    # the position-aware model marginalizes over synthetic uniform position bins.
    raw_pos = feed.get("pos")
    if raw_pos is None:
        position_percentile = np.full(m, 0.5, dtype=np.float32)
    else:
        pos = _arr(raw_pos, np.int32, m, -1)
        valid_pos = pos >= 0
        # Unknown positions stay neutral. Do not invent a pseudo-order from the
        # candidate array index: that order is not a documented position signal.
        position_percentile = np.full(m, 0.5, dtype=np.float32)
        if valid_pos.any():
            denominator_pos = max(int(pos[valid_pos].max()), m - 1, 1)
            position_percentile[valid_pos] = np.clip(
                pos[valid_pos] / float(denominator_pos), 0.0, 1.0
            )

    hour = (timestamp // 3600) % 24
    dow = ((timestamp // 86400) + 3) % 7
    out: dict[str, np.ndarray] = {}
    for name in BASE_FEATURES:
        x = base[name]
        mean = float(x.mean())
        std = float(x.std())
        out[name] = x
        out[f"{name}_rank"] = _rank_fraction(x)
        out[f"{name}_z"] = ((x - mean) / max(std, 1e-6)).astype(np.float32)
    for i in range(1, 6):
        for j in range(i + 1, 6):
            out[f"f{i}_mul_f{j}"] = (base[f"f{i}"] * base[f"f{j}"]).astype(np.float32)

    out.update({
        "item_embedding_present": candidate_valid.astype(np.float32),
        "item_embedding_norm": candidate_norm,
        "user_embedding_norm": np.full(m, user_norm, dtype=np.float32),
        "user_item_dot": user_dot,
        "user_item_cosine": user_cosine,
        "user_item_l2": user_l2,
        **block_dots,
        "feed_size": np.full(m, m, dtype=np.float32),
        "timestamp_day": np.full(m, timestamp / 86400.0, dtype=np.float32),
        "timestamp_hour_sin": np.full(m, math.sin(2.0 * math.pi * hour / 24.0), dtype=np.float32),
        "timestamp_hour_cos": np.full(m, math.cos(2.0 * math.pi * hour / 24.0), dtype=np.float32),
        "timestamp_dow_sin": np.full(m, math.sin(2.0 * math.pi * dow / 7.0), dtype=np.float32),
        "timestamp_dow_cos": np.full(m, math.cos(2.0 * math.pi * dow / 7.0), dtype=np.float32),
        "history_len": np.full(m, h, dtype=np.float32),
        "history_unique_categories": np.full(m, len(np.unique(valid_hist_cats)), dtype=np.float32),
        "history_unique_items": np.full(m, len(np.unique(hist_items[hist_items > 0])) if h else 0, dtype=np.float32),
        "history_unique_event_types": np.full(m, n_unique_types, dtype=np.float32),
        "history_unique_event_sources": np.full(m, n_unique_sources, dtype=np.float32),
        "history_embedding_coverage": np.full(m, history_coverage, dtype=np.float32),
        "history_top_event_type_fraction": np.full(m, top_type_fraction, dtype=np.float32),
        "history_top_event_source_fraction": np.full(m, top_source_fraction, dtype=np.float32),
        "history_user_sim_mean": np.full(m, user_hist_mean, dtype=np.float32),
        "history_user_sim_max": np.full(m, user_hist_max, dtype=np.float32),
        "history_user_sim_recent_weighted": np.full(m, user_hist_recent, dtype=np.float32),
        "history_same_category_count": same_category_count,
        "history_same_category_recent_weighted": same_category_weight,
        "history_same_category_latest_age": same_category_age,
        "history_category_is_top": category_is_top,
        "history_category_is_latest": category_is_latest,
        "history_same_item_seen": history_same_item_seen,
        "history_candidate_similarity_weighted_mean": candidate_hist_weighted_cos,
        "history_candidate_similarity_recent10_max": candidate_hist_recent_max,
        "history_candidate_similarity_recent10_mean": candidate_hist_recent_mean,
        "history_candidate_similarity_recent5_max": candidate_hist_recent5_max,
        "history_candidate_similarity_latest": candidate_hist_latest,
        "category_feed_count": feed_category_count,
        "category_feed_fraction": feed_category_count / max(m, 1),
        "category_is_feed_majority": (feed_category_count == max_category_count).astype(np.float32),
        **hist_sim_features,
        "history_candidate_category_event_count": same_category_event_count,
        "history_candidate_category_event_recent_weighted": same_category_event_weight,
        "history_candidate_category_last_age": same_category_last_age,
        "history_item_seen_last_age": item_last_age,
        "history_recent10_event_type_top_fraction": np.full(m, recent10_type_fraction, dtype=np.float32),
        "history_recent30_event_type_top_fraction": np.full(m, recent30_type_fraction, dtype=np.float32),
        "history_recent10_event_source_top_fraction": np.full(m, recent10_source_fraction, dtype=np.float32),
        "history_recent30_event_source_top_fraction": np.full(m, recent30_source_fraction, dtype=np.float32),
        "position_percentile": position_percentile,
    })
    # Candidate-category event counts/fractions are category-dependent even when
    # candidate embeddings are missing.
    out["history_candidate_category_event_count"] = same_category_event_count
    out["history_candidate_category_event_recent_weighted"] = same_category_event_weight
    out["history_candidate_category_last_age"] = same_category_last_age
    out["history_same_category_top_event_type_fraction"] = same_category_type_fraction
    out["history_same_category_top_event_source_fraction"] = same_category_source_fraction

    missing = [name for name in NUMERIC_FEATURES if name not in out]
    if missing:
        raise RuntimeError(f"Feature builder missing columns: {missing}")
    for name in NUMERIC_FEATURES:
        values = np.asarray(out[name], dtype=np.float32)
        out[name] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if len(out[name]) != m:
            raise RuntimeError(f"Feature {name} has wrong length for feed_id={feed.get('feed_id')}")
    return out


def _hash_selected(feed_ids: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction >= 1.0:
        return np.ones(len(feed_ids), dtype=bool)
    if fraction <= 0.0:
        return np.zeros(len(feed_ids), dtype=bool)
    # SplitMix64: deterministic pseudo-random sampling by whole feed_id.
    x = np.asarray(feed_ids, dtype=np.uint64) ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    threshold = int(fraction * (2**64 - 1))
    return x <= np.uint64(threshold)



def _stratified_part_order(n_parts: int, seed: int) -> np.ndarray:
    """Create one deterministic, temporally interleaved part order.

    Prefixes of this order are nested: 3%, 4% and 5% experiments reuse all
    parts selected by the smaller fraction and only add new time-stratified parts.
    """
    if n_parts <= 0:
        return np.zeros(0, dtype=np.int64)
    bin_count = min(16, n_parts)
    bins = np.array_split(np.arange(n_parts, dtype=np.int64), bin_count)
    rng = np.random.default_rng(seed)
    shuffled_bins = [rng.permutation(values) for values in bins]
    # Bit-reversal visits the temporal strata in a low-discrepancy order:
    # prefixes of 3%, 4% and 5% remain nested without overloading only the
    # earliest bins when the sample grows from 3% to 4% or 5%.
    bits = max(1, int(math.ceil(math.log2(bin_count))))
    padded_size = 1 << bits
    bin_order = []
    for value in range(padded_size):
        reversed_value = int(f"{value:0{bits}b}"[::-1], 2)
        if reversed_value < bin_count:
            bin_order.append(reversed_value)
    order: list[int] = []
    max_depth = max((len(values) for values in shuffled_bins), default=0)
    for depth in range(max_depth):
        for bin_index in bin_order:
            values = shuffled_bins[bin_index]
            if depth < len(values):
                order.append(int(values[depth]))
    return np.asarray(order, dtype=np.int64)


def _choose_stratified_indices(n_parts: int, fraction: float, seed: int) -> np.ndarray:
    """Choose a nested, evenly spread set of part indices deterministically."""
    if n_parts <= 0:
        return np.zeros(0, dtype=np.int64)
    if fraction >= 1.0:
        return np.arange(n_parts, dtype=np.int64)
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must be in (0, 1]")
    count = min(n_parts, max(1, int(math.ceil(n_parts * fraction))))
    selected = _stratified_part_order(n_parts, seed)[:count]
    return np.sort(selected)


def _part_time_key(path: Path) -> float:
    """Median timestamp from the narrow scalar column; no nested history decoded."""
    parquet = pq.ParquetFile(path)
    values = []
    for batch in parquet.iter_batches(batch_size=8192, columns=["timestamp"]):
        values.append(batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False))
    if not values:
        return float("inf")
    return float(np.median(np.concatenate(values)))


def select_train_parts(source_files: list[Path], fraction: float, seed: int) -> list[Path]:
    """Select complete Parquet parts spread across the full train time interval."""
    if fraction >= 1.0:
        return list(source_files)
    timed = sorted(((_part_time_key(path), path.name, path) for path in source_files), key=lambda x: (x[0], x[1]))
    indices = _choose_stratified_indices(len(timed), fraction, seed)
    selected = [timed[int(i)][2] for i in indices]
    # Process/cache by stable filename order after temporal selection.
    selected.sort(key=lambda x: x.name)
    return selected

def _validate_source_schema(path: Path, split: str) -> tuple[list[str], bool]:
    _require_pyarrow()
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    missing = [name for name in REQUIRED_COLUMNS if name not in names]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    has_target = "target" in names and split in {"train", "val"}
    if split in {"train", "val"} and not has_target:
        raise ValueError(f"The {split} split must contain target, but {path} does not")
    if split == "test" and has_target:
        print(f"[WARN] target column found in test file {path.name}; it will NOT be used")
    return names, has_target


def _iter_feature_frames(
    source_path: Path,
    embedding_table: np.ndarray,
    split: str,
    sample_fraction: float,
    sample_seed: int,
    batch_feeds: int,
    flush_candidates: int = 50_000,
) -> Iterator[pd.DataFrame]:
    """Yield candidate features while sampling complete feeds.

    For files with multiple row groups, the compact feed_id column is inspected
    first and wide nested columns are read only for row groups containing at
    least one selected feed. For a single-row-group file, process Arrow batches
    (rather than loading the whole part) to keep peak RAM bounded.
    """
    _require_pyarrow()
    names, has_target = _validate_source_schema(source_path, split)
    columns = [c for c in REQUIRED_COLUMNS if c in names]
    if has_target:
        columns.append("target")
    if split == "train" and "pos" in names:
        columns.append("pos")
    parquet = pq.ParquetFile(source_path)
    num_row_groups = int(parquet.num_row_groups)
    if num_row_groups <= 0:
        raise ValueError(f"Parquet file has no row groups: {source_path}")

    row_buffers: dict[str, list[np.ndarray]] = {
        name: [] for name in ["feed_id", "user_id", "item_id", "category_id", *NUMERIC_FEATURES]
    }
    if has_target:
        row_buffers["target"] = []
    buffered = 0

    def flush() -> pd.DataFrame | None:
        nonlocal row_buffers, buffered
        if buffered == 0:
            return None
        data = {name: np.concatenate(chunks) for name, chunks in row_buffers.items() if chunks}
        frame = pd.DataFrame(data, copy=False)
        row_buffers = {name: [] for name in row_buffers}
        buffered = 0
        return frame

    def process_batches(record_batches: Iterable[Any]) -> Iterator[pd.DataFrame]:
        nonlocal buffered
        for record_batch in record_batches:
            for feed in record_batch.to_pylist():
                feed_id = int(feed["feed_id"])
                item_ids = _arr(feed.get("item_id"), np.int64)
                n_candidates = len(item_ids)
                if n_candidates == 0:
                    continue
                features = build_feed_features(feed, embedding_table)
                categories = _arr(feed.get("category_id"), np.int32, n_candidates, 0)
                user_id = int(feed.get("user_id") or 0)
                row_buffers["feed_id"].append(np.full(n_candidates, feed_id, dtype=np.int32))
                row_buffers["user_id"].append(np.full(n_candidates, user_id, dtype=np.int32))
                row_buffers["item_id"].append(item_ids.astype(np.int32))
                row_buffers["category_id"].append(categories)
                for feature_name in NUMERIC_FEATURES:
                    row_buffers[feature_name].append(features[feature_name])
                if has_target:
                    target = _arr(feed.get("target"), np.int8, n_candidates, -1)
                    if (target < 0).any() or (target > 1).any():
                        raise ValueError(f"Invalid/missing target in feed_id={feed_id}")
                    row_buffers["target"].append(target)
                buffered += n_candidates
                if buffered >= flush_candidates:
                    frame = flush()
                    if frame is not None:
                        yield frame

    if num_row_groups == 1:
        # Most competition parts may contain one row group. Keep the old bounded
        # batch reader in this case; reading the entire row group at once could
        # increase peak memory without enabling row-group pruning.
        for batch in parquet.iter_batches(batch_size=batch_feeds, columns=columns):
            feed_ids = batch.column(batch.schema.get_field_index("feed_id")).to_numpy(zero_copy_only=False)
            selected_mask = _hash_selected(feed_ids, sample_fraction, sample_seed)
            selected_count = int(selected_mask.sum())
            if selected_count:
                if not selected_mask.all():
                    selected_indices = np.flatnonzero(selected_mask)
                    batch = batch.take(pa.array(selected_indices, type=pa.int64()))
                yield from process_batches([batch])
    else:
        for row_group_index in range(num_row_groups):
            id_table = parquet.read_row_group(row_group_index, columns=["feed_id"])
            feed_ids = id_table.column("feed_id").to_numpy(zero_copy_only=False)
            selected_mask = _hash_selected(feed_ids, sample_fraction, sample_seed)
            selected_count = int(selected_mask.sum())
            del id_table

            if selected_count:
                table = parquet.read_row_group(row_group_index, columns=columns)
                if not selected_mask.all():
                    selected_indices = np.flatnonzero(selected_mask)
                    table = table.take(pa.array(selected_indices, type=pa.int64()))
                yield from process_batches(table.to_batches(max_chunksize=max(1, int(batch_feeds))))
                del table


    frame = flush()
    if frame is not None:
        yield frame


def prepare_sampled_split(
    data_root: Path,
    split: str,
    cache_root: Path,
    sample_fraction: float,
    sample_seed: int,
    batch_feeds: int = 128,
    force: bool = False,
    prefetch_embeddings: bool = True,
) -> None:
    _require_pyarrow()
    if split not in {"train", "val"}:
        raise ValueError("Only train and val are cached; test is predicted in streaming mode")
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError("sample_fraction must be in (0, 1]")
    source_dir = data_root / split / "impressions"
    all_source_files = sorted(source_dir.glob("part-*.parquet"))
    if not all_source_files:
        raise FileNotFoundError(f"No Parquet parts found in {source_dir}")
    if split == "train":
        source_files = select_train_parts(all_source_files, sample_fraction, sample_seed)
        # Every feed in a selected part is retained; this avoids decoding the wide
        # nested columns of all 512 files just to discard 97% of rows afterwards.
        within_part_fraction = 1.0
    else:
        source_files = all_source_files
        within_part_fraction = sample_fraction
    output_dir = cache_root / split
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "cache_config.json"
    desired_config = {
        "version": FEATURE_CACHE_VERSION,
        "split": split,
        "sample_fraction": float(sample_fraction),
        "sampling_strategy": "chronological_stratified_whole_parquet_parts" if split == "train" else "whole_feed_hash",
        "sample_seed": int(sample_seed),
        "batch_feeds": int(batch_feeds),
        "selected_parts": [p.name for p in source_files],
        "features": NUMERIC_FEATURES,
    }
    old_config = None
    if config_path.exists():
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
    if force or old_config != desired_config:
        for old_part in output_dir.glob("part-*.parquet*"):
            old_part.unlink()
        config_path.write_text(json.dumps(desired_config, indent=2), encoding="utf-8")
    elif not config_path.exists():
        config_path.write_text(json.dumps(desired_config, indent=2), encoding="utf-8")

    embedding_table = load_embedding_table(data_root / split, prefetch=prefetch_embeddings)
    total_feeds = 0
    total_candidates = 0
    skipped_parts = 0
    print(
        f"[FEATURES] {split}: selected {len(source_files)}/{len(all_source_files)} parts; "
        f"requested_fraction={sample_fraction:.3f}; strategy={desired_config['sampling_strategy']}; batch_feeds={batch_feeds}",
        flush=True,
    )
    progress_step = max(1, math.ceil(len(source_files) / 10))
    run_started = time.perf_counter()
    for i, source_path in enumerate(source_files, start=1):
        out_path = output_dir / source_path.name
        if out_path.exists() and not force:
            skipped_parts += 1
            if i % progress_step == 0 or i == len(source_files):
                print(
                    f"[PROGRESS] {split}: {i}/{len(source_files)} selected parts; cached={skipped_parts}; elapsed={time.perf_counter() - run_started:.0f}s",
                    flush=True,
                )
            continue
        temp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        writer: pq.ParquetWriter | None = None
        part_feeds = 0
        part_candidates = 0
        try:
            for frame in _iter_feature_frames(
                source_path,
                embedding_table,
                split,
                within_part_fraction,
                sample_seed,
                batch_feeds,
            ):
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temp_path, table.schema, compression="zstd", use_dictionary=["category_id"])
                writer.write_table(table, row_group_size=100_000)
                part_candidates += len(frame)
                part_feeds += int(frame["feed_id"].nunique())
            if writer is not None:
                writer.close()
                writer = None
                temp_path.replace(out_path)
            elif temp_path.exists():
                temp_path.unlink()
            total_feeds += part_feeds
            total_candidates += part_candidates
        except Exception:
            if writer is not None:
                writer.close()
            if temp_path.exists():
                temp_path.unlink()
            raise
        if i % progress_step == 0 or i == len(source_files):
            print(
                f"[PROGRESS] {split}: {i}/{len(source_files)} selected parts; "
                f"new_feeds={total_feeds:,}; new_candidates={total_candidates:,}; cached={skipped_parts}; elapsed={time.perf_counter() - run_started:.0f}s",
                flush=True,
            )
    cached_names = {p.name for p in output_dir.glob("part-*.parquet")}
    expected_names = {p.name for p in source_files}
    manifest = {
        **desired_config,
        "source_parts_total": len(all_source_files),
        "source_parts_selected": len(source_files),
        "cached_parts": len(cached_names),
        "skipped_existing_parts": skipped_parts,
        "feeds_processed_this_run": total_feeds,
        "candidates_processed_this_run": total_candidates,
        "complete": expected_names.issubset(cached_names),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not manifest["complete"]:
        missing = sorted(expected_names - cached_names)[:10]
        raise RuntimeError(f"Feature cache is incomplete for {split}; missing parts: {missing}")
    print(
        f"[DONE] {split}: cached_parts={manifest['cached_parts']}/{len(source_files)}, "
        f"selected_feeds={total_feeds:,}, selected_candidates={total_candidates:,}",
        flush=True,
    )
    del embedding_table


def iter_test_feature_frames(
    data_root: Path,
    batch_feeds: int = 32,
    flush_candidates: int = 25_000,
) -> Iterator[pd.DataFrame]:
    split_dir = data_root / "test"
    source_dir = split_dir / "impressions"
    source_files = sorted(source_dir.glob("part-*.parquet"))
    if not source_files:
        raise FileNotFoundError(f"No test Parquet parts found in {source_dir}")
    embedding_table = load_embedding_table(split_dir, prefetch=True)
    print(f"[PREDICT] test feature extraction: {len(source_files)} parts", flush=True)
    progress_step = max(1, math.ceil(len(source_files) / 10))
    started = time.perf_counter()
    for part_number, source_path in enumerate(source_files, start=1):
        yield from _iter_feature_frames(
            source_path,
            embedding_table,
            "test",
            1.0,
            0,
            batch_feeds,
            flush_candidates=flush_candidates,
        )
        if part_number % progress_step == 0 or part_number == len(source_files):
            print(
                f"[PROGRESS] test: {part_number}/{len(source_files)} parts; "
                f"elapsed={time.perf_counter() - started:.0f}s",
                flush=True,
            )
    del embedding_table
