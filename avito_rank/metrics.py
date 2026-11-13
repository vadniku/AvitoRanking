from __future__ import annotations

import numpy as np


def group_boundaries(group_ids: np.ndarray) -> np.ndarray:
    group_ids = np.asarray(group_ids)
    if group_ids.size == 0:
        return np.array([0], dtype=np.int64)
    return np.r_[0, np.flatnonzero(group_ids[1:] != group_ids[:-1]) + 1, len(group_ids)].astype(np.int64)


def assert_contiguous_groups(group_ids: np.ndarray, label: str) -> None:
    group_ids = np.asarray(group_ids)
    if group_ids.size < 2:
        return
    starts = group_boundaries(group_ids)[:-1]
    ids = group_ids[starts]
    if np.unique(ids).size != ids.size:
        raise ValueError(
            f"A feed_id occurs in more than one non-contiguous block in {label}. "
            "The extraction must keep all candidates from one feed together."
        )


def rank_percentile_by_group(scores: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Convert model outputs to comparable [0, 1] within-feed ranking scores.

    Larger values are better. Tied model scores receive the same average rank.
    The function is used both for validation blend search and test inference.
    """
    values = np.asarray(scores, dtype=np.float32)
    groups = np.asarray(group_ids)
    if len(values) != len(groups):
        raise ValueError("scores and group_ids must have equal lengths")
    if not np.isfinite(values).all():
        raise ValueError("Scores contain NaN or Inf")
    assert_contiguous_groups(groups, "rank percentile input")
    result = np.empty(len(values), dtype=np.float32)
    boundaries = group_boundaries(groups)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        chunk = values[start:end]
        n = len(chunk)
        if n <= 1:
            result[start:end] = 1.0
            continue
        order = np.argsort(chunk, kind="mergesort")
        sorted_values = chunk[order]
        run_starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
        run_ends = np.r_[run_starts[1:], n]
        average_ascending_rank = (run_starts.astype(np.float64) + run_ends.astype(np.float64) - 1.0) / 2.0
        # Highest raw score receives 1.0; lowest receives 0.0.
        sorted_percentiles = average_ascending_rank / max(n - 1, 1)
        ranked = np.repeat(sorted_percentiles.astype(np.float32), run_ends - run_starts)
        out = np.empty(n, dtype=np.float32)
        out[order] = ranked
        result[start:end] = out
    return result


def ndcg_at_30(y_true: np.ndarray, scores: np.ndarray, group_ids: np.ndarray, k: int = 30) -> float:
    """Official metric: mean NDCG@k over feeds; target=0 wins score ties."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(group_ids, dtype=np.int64)
    if not (len(y) == len(s) == len(g)):
        raise ValueError("y_true, scores and group_ids must have equal lengths")
    if len(y) == 0:
        raise ValueError("Cannot calculate NDCG on an empty set")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("NDCG labels must be binary")
    if not np.isfinite(s).all():
        raise ValueError("NDCG scores contain NaN or Inf")
    assert_contiguous_groups(g, "NDCG input")

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    boundaries = group_boundaries(g)
    values = np.empty(len(boundaries) - 1, dtype=np.float64)
    for group_index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        labels = y[start:end]
        group_scores = s[start:end]
        positive_count = int(labels.sum())
        if positive_count == 0:
            values[group_index] = 1.0
            continue
        order = np.lexsort((labels, -group_scores))[:k]
        dcg = float(np.dot(labels[order].astype(np.float64), discounts[: len(order)]))
        ideal_n = min(positive_count, k)
        idcg = float(discounts[:ideal_n].sum())
        values[group_index] = dcg / idcg if idcg > 0 else 1.0
    return float(values.mean())


def pair_fingerprint(feed_ids: np.ndarray, item_ids: np.ndarray) -> tuple[int, int, int]:
    """Order-independent 64-bit sum/XOR fingerprint for (feed_id, item_id) pairs."""
    feed = np.asarray(feed_ids, dtype=np.uint64)
    item = np.asarray(item_ids, dtype=np.uint64)
    if len(feed) != len(item):
        raise ValueError("feed_ids and item_ids must have the same length")
    x = feed * np.uint64(0x9E3779B185EBCA87) ^ item * np.uint64(0xC2B2AE3D27D4EB4F)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return int(len(x)), int(np.sum(x, dtype=np.uint64)), int(np.bitwise_xor.reduce(x, initial=np.uint64(0)))
