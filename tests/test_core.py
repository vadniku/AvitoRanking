import numpy as np

from avito_rank.features import NUMERIC_FEATURES, _hash_selected, build_feed_features
from avito_rank.metrics import ndcg_at_30, pair_fingerprint


def make_feed():
    rng = np.random.default_rng(7)
    item_ids = np.array([11, 12, 13, 14, 15, 16], dtype=np.int64)
    return {
        "feed_id": 101,
        "timestamp": 1_790_000_000,
        "user_id": 77,
        "category_id": [1, 1, 2, 2, 3, 0],
        "f1": rng.normal(size=6).tolist(),
        "f2": rng.normal(size=6).tolist(),
        "f3": rng.normal(size=6).tolist(),
        "f4": rng.normal(size=6).tolist(),
        "f5": rng.normal(size=6).tolist(),
        "item_id__embedding_idx": [0, 1, -1, 3, 4, 5],
        "item_id": item_ids.tolist(),
        "user_embedding": rng.integers(-10, 11, size=128).tolist(),
        "history__item_id": [99, 98, 97, 96],
        "history__category_id": [1, 2, 1, 3],
        "history__event_type": [1, 1, 2, 0],
        "history__event_source": [1, 2, 2, 0],
        "history__item_id__embedding_idx": [10, 11, -1, 13],
        "target": [1, 0, 0, 1, 0, 0],
    }


def test_feature_builder_shapes_finite_and_missing_embedding_safe():
    rng = np.random.default_rng(123)
    embeddings = rng.integers(-20, 21, size=(20, 128), dtype=np.int8)
    features = build_feed_features(make_feed(), embeddings)
    assert set(features) == set(NUMERIC_FEATURES)
    assert all(len(v) == 6 for v in features.values())
    assert all(np.isfinite(v).all() for v in features.values())
    # Candidate at index 2 has embedding_idx=-1 and must be treated as missing,
    # not as the last row of the memmap.
    assert features["item_embedding_present"][2] == 0.0
    assert features["user_item_dot"][2] == 0.0


def test_rank_features_respect_feed_order_and_category_values():
    rng = np.random.default_rng(4)
    embeddings = rng.integers(-5, 6, size=(20, 128), dtype=np.int8)
    features = build_feed_features(make_feed(), embeddings)
    assert np.all((features["f1_rank"] > 0) & (features["f1_rank"] <= 1))
    assert features["feed_size"][0] == 6
    assert features["category_feed_count"][0] == 2
    assert features["history_same_category_count"][0] == 2


def test_ndcg_tie_break_negative_before_positive():
    labels = np.array([1, 0], dtype=np.int8)
    groups = np.array([10, 10], dtype=np.int64)
    tied = ndcg_at_30(labels, np.array([0.5, 0.5]), groups)
    ordered = ndcg_at_30(labels, np.array([1.0, 0.0]), groups)
    assert ordered == 1.0
    assert tied < 1.0


def test_ndcg_equal_weight_per_feed():
    labels = np.array([1, 0, 0, 0, 1, 0], dtype=np.int8)
    scores = np.array([1, 0, 0, 0, 0, 1], dtype=np.float32)
    groups = np.array([1, 1, 1, 1, 2, 2], dtype=np.int64)
    value = ndcg_at_30(labels, scores, groups)
    group1 = ndcg_at_30(labels[:4], scores[:4], groups[:4])
    group2 = ndcg_at_30(labels[4:], scores[4:], groups[4:])
    assert np.isclose(value, (group1 + group2) / 2)


def test_pair_fingerprint_is_order_independent():
    feed_ids = np.array([1, 1, 2, 3], dtype=np.int32)
    item_ids = np.array([10, 11, 12, 13], dtype=np.int32)
    a = pair_fingerprint(feed_ids, item_ids)
    permutation = np.array([3, 1, 0, 2])
    b = pair_fingerprint(feed_ids[permutation], item_ids[permutation])
    assert a == b


def test_feed_hash_sampling_is_reproducible_and_roughly_uniform():
    ids = np.arange(100_000, dtype=np.int64)
    first = _hash_selected(ids, 0.1, 42)
    second = _hash_selected(ids, 0.1, 42)
    other = _hash_selected(ids, 0.1, 43)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert 0.09 < first.mean() < 0.11
