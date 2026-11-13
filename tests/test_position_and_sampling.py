from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.features import _choose_stratified_indices, build_feed_features, NUMERIC_FEATURES
from avito_rank.scoring import predict_model


class LinearPositionModel:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["x"].to_numpy(dtype=np.float32) + 2.0 * frame["position_percentile"].to_numpy(dtype=np.float32)


def test_position_marginalization_averages_uniform_position_bins():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "position_percentile": [0.5, 0.5, 0.5]})
    model = LinearPositionModel()
    predicted = predict_model(
        model, "ranker", frame, ["x", "position_percentile"],
        position_aware=True, marginalization_bins=8,
    )
    # Midpoint quadrature over [0, 1] has mean position 0.5.
    assert np.allclose(predicted, np.array([2.0, 3.0, 4.0], dtype=np.float32))


def test_part_sampling_is_deterministic_spread_and_respects_requested_count():
    a = _choose_stratified_indices(512, 0.03, 42)
    b = _choose_stratified_indices(512, 0.03, 42)
    c = _choose_stratified_indices(512, 0.03, 43)
    assert len(a) == 16
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a[0] < 40 and a[-1] > 470
    assert np.all(np.diff(a) > 0)


def test_features_include_full_history_features_and_train_position():
    rng = np.random.default_rng(7)
    embeddings = rng.integers(-10, 11, size=(20, 128), dtype=np.int8)
    feed = {
        "feed_id": 1,
        "timestamp": 1_790_000_000,
        "category_id": [1, 2, 1],
        "f1": [0.1, 0.2, 0.3], "f2": [0.2, 0.1, 0.4],
        "f3": [0.3, 0.2, 0.1], "f4": [0.4, 0.3, 0.2], "f5": [0.5, 0.4, 0.3],
        "item_id": [101, 102, 103], "item_id__embedding_idx": [0, 1, 2],
        "user_embedding": rng.integers(-10, 11, size=128).tolist(),
        "history__item_id": [201, 202, 203, 204],
        "history__category_id": [1, 2, 1, 3],
        "history__event_type": [1, 2, 1, 2],
        "history__event_source": [1, 1, 2, 2],
        "history__item_id__embedding_idx": [3, 4, 5, 6],
        "pos": [0, 4, 8],
    }
    features = build_feed_features(feed, embeddings)
    assert set(features) == set(NUMERIC_FEATURES)
    assert np.allclose(features["position_percentile"], [0.0, 0.5, 1.0])
    assert features["history_candidate_similarity_all_max"].shape == (3,)
    assert features["history_same_category_similarity_max"][0] != 0.0
    # Only history events 0 and 2 have category 1. The mean must exclude the
    # non-matching -2 sentinel values used internally for top-k selection.
    candidate = embeddings[0].astype(np.float32)
    matching_history = embeddings[[3, 5]].astype(np.float32)
    cosines = matching_history @ candidate
    cosines = cosines / (np.linalg.norm(matching_history, axis=1) * np.linalg.norm(candidate))
    assert np.isclose(
        features["history_same_category_similarity_mean"][0], cosines.mean(), atol=1e-6
    )
    assert np.isfinite(np.concatenate(list(features.values()))).all()


def test_missing_position_defaults_to_neutral_for_val_and_test():
    rng = np.random.default_rng(9)
    embeddings = rng.integers(-10, 11, size=(8, 128), dtype=np.int8)
    feed = {
        "feed_id": 3, "timestamp": 1_790_000_000, "category_id": [1, 2],
        "f1": [0.1, 0.2], "f2": [0.2, 0.1], "f3": [0.3, 0.2],
        "f4": [0.4, 0.3], "f5": [0.5, 0.4], "item_id": [1, 2],
        "item_id__embedding_idx": [0, 1], "user_embedding": rng.integers(-5, 6, 128).tolist(),
        "history__item_id": [], "history__category_id": [], "history__event_type": [],
        "history__event_source": [], "history__item_id__embedding_idx": [],
    }
    features = build_feed_features(feed, embeddings)
    assert np.array_equal(features["position_percentile"], np.array([0.5, 0.5], dtype=np.float32))


def test_part_sampling_is_nested_for_three_four_and_five_percent():
    three = set(_choose_stratified_indices(512, 0.03, 42).tolist())
    four = set(_choose_stratified_indices(512, 0.04, 42).tolist())
    five = set(_choose_stratified_indices(512, 0.05, 42).tolist())
    assert three < four < five
    assert len(three) == 16
    assert len(four) == 21
    assert len(five) == 26


def test_category_event_features_do_not_require_embedding_coverage():
    rng = np.random.default_rng(17)
    embeddings = rng.integers(-10, 11, size=(5, 128), dtype=np.int8)
    feed = {
        "feed_id": 5, "timestamp": 1_790_000_000, "category_id": [1, 2],
        "f1": [0.1, 0.2], "f2": [0.2, 0.1], "f3": [0.3, 0.2],
        "f4": [0.4, 0.3], "f5": [0.5, 0.4], "item_id": [202, 999],
        "item_id__embedding_idx": [-1, -1],
        "user_embedding": rng.integers(-5, 6, 128).tolist(),
        "history__item_id": [0, 201, 202, 203],
        "history__category_id": [0, 1, 1, 2],
        "history__event_type": [0, 3, 3, 4],
        "history__event_source": [0, 5, 6, 6],
        "history__item_id__embedding_idx": [-1, -1, -1, -1],
    }
    features = build_feed_features(feed, embeddings)
    assert features["history_candidate_category_event_count"][0] == 2
    assert features["history_same_category_top_event_type_fraction"][0] == 1.0
    assert features["history_same_category_top_event_source_fraction"][0] == 0.5
    assert features["history_item_seen_last_age"][0] == 2.0


def test_missing_train_positions_remain_neutral_instead_of_using_array_order():
    rng = np.random.default_rng(21)
    embeddings = rng.integers(-5, 6, size=(4, 128), dtype=np.int8)
    feed = {
        "feed_id": 9, "timestamp": 1_790_000_000, "category_id": [1, 2, 3],
        "f1": [0.1, 0.2, 0.3], "f2": [0.2, 0.1, 0.4],
        "f3": [0.3, 0.2, 0.1], "f4": [0.4, 0.3, 0.2], "f5": [0.5, 0.4, 0.3],
        "item_id": [1, 2, 3], "item_id__embedding_idx": [0, 1, 2],
        "user_embedding": rng.integers(-5, 6, 128).tolist(),
        "history__item_id": [], "history__category_id": [],
        "history__event_type": [], "history__event_source": [],
        "history__item_id__embedding_idx": [], "pos": [-1, -1, -1],
    }
    features = build_feed_features(feed, embeddings)
    assert np.array_equal(
        features["position_percentile"], np.full(3, 0.5, dtype=np.float32)
    )
