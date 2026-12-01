from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from avito_rank.features import BASE_NUMERIC_FEATURES
from avito_rank.metrics import ndcg_at_30
from avito_rank.v46_pipeline import (
    CATBOOST_OBJECTIVES,
    _qid_from_groups,
    _xgb_features,
    search_blend_weights_on_calibration,
    split_validation_feeds,
)


def test_all_requested_catboost_objectives_are_registered():
    names = {name for name, _ in CATBOOST_OBJECTIVES}
    assert names == {
        "cb_yetirank",
        "cb_yetirank_pairwise",
        "cb_query_cross_entropy",
        "cb_query_softmax",
        "cb_pairlogit",
    }
    assert "YetiRank:mode=Classic" in dict(CATBOOST_OBJECTIVES).values()
    assert "YetiRankPairwise:mode=Classic" in dict(CATBOOST_OBJECTIVES).values()


def test_validation_split_is_disjoint_and_keeps_whole_feeds():
    n_feeds = 500
    frame = pd.DataFrame({
        "feed_id": np.repeat(np.arange(n_feeds), 5),
        "timestamp_day": np.repeat(np.arange(n_feeds), 5),
    })
    splits = split_validation_feeds(frame)
    sets = [set(v.tolist()) for v in splits.values()]
    assert not (sets[0] & sets[1])
    assert not (sets[0] & sets[2])
    assert not (sets[1] & sets[2])
    assert set.union(*sets) == set(range(n_feeds))


def test_xgb_qid_is_contiguous_and_preserves_feed_sizes():
    groups = np.repeat(np.array([10, 20, 45, 99], dtype=np.int64), [3, 5, 2, 4])
    qid = _qid_from_groups(groups)
    assert qid.dtype == np.uint32
    assert np.array_equal(np.bincount(qid), np.array([3, 5, 2, 4]))
    assert np.all(np.diff(qid) >= 0)


def test_xgb_feature_schema_has_stable_numeric_category_id():
    n = 12
    frame = pd.DataFrame({c: np.arange(n, dtype=np.float32) for c in BASE_NUMERIC_FEATURES})
    frame["category_id"] = np.array([1, 2, 3, 1, 2, 3, 8, 9, 8, 9, 1, 2], dtype=np.int32)
    result = _xgb_features(frame)
    assert "category_id" in result
    assert pd.api.types.is_numeric_dtype(result["category_id"])
    assert len(result) == n
    assert np.isfinite(result.to_numpy(dtype=np.float32)).all()


def test_blend_weights_are_selected_on_calibration_and_normalized():
    # One perfect ranker and one reversed ranker across three whole feeds.
    groups = np.repeat(np.arange(3, dtype=np.int64), 4)
    labels = np.tile(np.array([1, 0, 0, 0], dtype=np.int8), 3)
    strong = np.tile(np.array([0.99, 0.6, 0.4, 0.2], dtype=np.float32), 3)
    weak = np.tile(np.array([0.1, 0.3, 0.7, 0.9], dtype=np.float32), 3)
    weights, individual = search_blend_weights_on_calibration(
        {"strong": strong, "weak": weak}, labels, groups
    )
    assert weights["strong"] >= 0.99
    assert abs(sum(weights.values()) - 1.0) < 1e-8
    assert individual["strong"] > individual["weak"]


def test_official_ndcg_tie_behavior_is_used_in_experiment_helpers():
    y = np.array([0, 1, 0, 1], dtype=np.int8)
    groups = np.array([1, 1, 1, 1], dtype=np.int64)
    # All ties must not put positive labels ahead: official tie-break is negative-first.
    assert ndcg_at_30(y, np.ones(4, dtype=np.float32), groups) < 1.0


def test_neural_models_return_one_score_per_candidate():
    torch = pytest.importorskip("torch")
    from avito_rank.neural_v46 import make_transformer, collate_feed_sequences

    rng = np.random.default_rng(8)
    feeds = []
    for feed_id, n, h in [(1, 4, 0), (2, 3, 5)]:
        feeds.append({
            "feed_id": feed_id,
            "item_ids": np.arange(100, 100 + n, dtype=np.int32),
            "candidate_vectors": rng.normal(size=(n, 128)).astype(np.float32),
            "candidate_numeric": rng.normal(size=(n, 5)).astype(np.float32),
            "candidate_categories": rng.integers(0, 12, size=n),
            "targets": np.array([1, 0, 0, 0][:n], dtype=np.float32),
            "user_embedding": rng.normal(size=128).astype(np.float32),
            "history_vectors": rng.normal(size=(h, 128)).astype(np.float32),
            "history_categories": rng.integers(0, 12, size=h),
            "history_event_types": rng.integers(0, 5, size=h),
            "history_event_sources": rng.integers(0, 4, size=h),
        })
    batch = collate_feed_sequences(feeds)
    for model_kind in ("feed_candidate_baseline", "candidate_history_attention"):
        model = make_transformer(model_kind).eval()
        with torch.no_grad():
            score = model(batch)
        assert tuple(score.shape) == (2, 4)
        assert torch.isfinite(score).all()


def test_pairwise_list_loss_is_finite_and_respects_padding():
    torch = pytest.importorskip("torch")
    from avito_rank.neural_v46 import pairwise_list_loss

    scores = torch.tensor([[2.0, 0.0, -1.0, -1e4]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    padding = torch.tensor([[False, False, False, True]])
    loss = pairwise_list_loss(scores, targets, padding)
    assert torch.isfinite(loss)
    assert loss.item() < 0.2


def test_neural_cache_loader_reads_multiple_parts_without_order_loss(tmp_path):
    from avito_rank.neural_v46 import load_neural_arrays

    def save_part(path, feed_id, item_start):
        np.savez_compressed(
            path,
            feed_ids=np.array([feed_id], dtype=np.int32),
            timestamps=np.array([100 + feed_id], dtype=np.int64),
            user_embeddings=np.full((1, 128), feed_id, dtype=np.float16),
            feed_offsets=np.array([0, 2], dtype=np.int64),
            candidate_item_ids=np.array([item_start, item_start + 1], dtype=np.int32),
            candidate_embedding_idx=np.array([0, 1], dtype=np.int32),
            candidate_categories=np.array([2, 3], dtype=np.int16),
            candidate_numeric=np.zeros((2, 5), dtype=np.float16),
            targets=np.array([1, 0], dtype=np.int8),
            history_offsets=np.array([0, 1], dtype=np.int64),
            history_embedding_idx=np.array([2], dtype=np.int32),
            history_categories=np.array([3], dtype=np.int16),
            history_event_types=np.array([1], dtype=np.int16),
            history_event_sources=np.array([2], dtype=np.int16),
        )

    save_part(tmp_path / "part-a.npz", 10, 100)
    save_part(tmp_path / "part-b.npz", 20, 200)
    arrays = load_neural_arrays(tmp_path)
    assert arrays.feed_ids.tolist() == [10, 20]
    assert arrays.candidate_item_ids.tolist() == [100, 101, 200, 201]
    assert arrays.feed_offsets.tolist() == [0, 2, 4]
    assert arrays.history_offsets.tolist() == [0, 1, 2]


def test_transformer_fixed_epoch_refit_saves_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from avito_rank.neural_v46 import (
        FeedSequenceDataset,
        NeuralArrays,
        fit_transformer_fixed_epochs,
    )

    rng = np.random.default_rng(9)
    arrays = NeuralArrays(
        feed_ids=np.array([77], dtype=np.int32),
        timestamps=np.array([100], dtype=np.int64),
        user_embeddings=rng.normal(size=(1, 128)).astype(np.float16),
        feed_offsets=np.array([0, 4], dtype=np.int64),
        candidate_item_ids=np.array([1, 2, 3, 4], dtype=np.int32),
        candidate_embedding_idx=np.array([0, 1, 2, 3], dtype=np.int32),
        candidate_categories=np.array([1, 2, 3, 4], dtype=np.int16),
        candidate_numeric=rng.normal(size=(4, 5)).astype(np.float16),
        targets=np.array([1, 0, 0, 1], dtype=np.int8),
        history_offsets=np.array([0, 2], dtype=np.int64),
        history_embedding_idx=np.array([4, 5], dtype=np.int32),
        history_categories=np.array([1, 2], dtype=np.int16),
        history_event_types=np.array([1, 2], dtype=np.int16),
        history_event_sources=np.array([1, 2], dtype=np.int16),
    )
    embeddings = rng.normal(size=(6, 128)).astype(np.float32)
    dataset = FeedSequenceDataset(arrays, embeddings)
    path = tmp_path / "fixed_refit.pt"
    model, info = fit_transformer_fixed_epochs(
        dataset, path, model_kind="feed_candidate_baseline", epochs=1,
        batch_size=1, learning_rate=1e-4, seed=11, device="cpu",
    )
    assert path.exists()
    assert info["epochs"] == 1
    assert model is not None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["model_kind"] == "feed_candidate_baseline"


def test_neural_cache_is_written_in_bounded_chunks_and_reused(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import avito_rank.neural_v46 as neural

    data_root = tmp_path / "data"
    source_dir = data_root / "val" / "impressions"
    source_dir.mkdir(parents=True)
    (source_dir / "part-a.parquet").write_bytes(b"placeholder")
    feature_cache = tmp_path / "features"
    neural_root = tmp_path / "neural"
    feeds = []
    for i in range(35):
        feeds.append({
            "feed_id": i + 1,
            "timestamp": 1000 + i,
            "item_id": np.array([100 + 2 * i, 101 + 2 * i], dtype=np.int32),
            "category_id": np.array([300, 5000], dtype=np.int32),
            "item_id__embedding_idx": np.array([1, 2], dtype=np.int32),
            **{f"f{k}": np.array([0.1 * k, 0.2 * k], dtype=np.float32) for k in range(1, 6)},
            "user_embedding": np.zeros(128, dtype=np.float32),
            "history__item_id__embedding_idx": np.array([3, 4], dtype=np.int32),
            "history__category_id": np.array([300, 5000], dtype=np.int32),
            "history__event_type": np.array([1, 2], dtype=np.int16),
            "history__event_source": np.array([1, 2], dtype=np.int16),
            "target": np.array([1, 0], dtype=np.int8),
        })

    calls = {"count": 0}
    def fake_iter(path, split, batch_feeds=128):
        calls["count"] += 1
        yield from feeds

    monkeypatch.setattr(neural, "pq", object())  # source reader is stubbed below
    monkeypatch.setattr(neural, "_iter_source_feeds", fake_iter)
    out = neural.build_neural_cache(data_root, feature_cache, neural_root, "val", batch_feeds=16)
    chunks = sorted(out.glob("part-*.npz"))
    assert len(chunks) == 2  # bounded chunk size is 32 feeds
    arrays = neural.load_neural_arrays(out)
    assert arrays.n_feeds == 35
    assert arrays.n_candidates == 70
    first_call_count = calls["count"]
    manifest_before = json.loads((out / "manifest.json").read_text())
    assert manifest_before["complete"] is True
    assert manifest_before["cached_chunks"] == 2

    # The completed cache should be reused without revisiting the source Parquet.
    def fail_iter(*args, **kwargs):
        raise AssertionError("complete neural cache should be reused")
    monkeypatch.setattr(neural, "_iter_source_feeds", fail_iter)
    neural.build_neural_cache(data_root, feature_cache, neural_root, "val", batch_feeds=16)
    assert calls["count"] == first_call_count


def test_candidate_categories_use_stable_large_id_hash_buckets():
    from avito_rank.neural_v46 import collate_feed_sequences
    feed = {
        "feed_id": 1,
        "item_ids": np.array([1, 2], dtype=np.int32),
        "candidate_vectors": np.zeros((2, 128), dtype=np.float32),
        "candidate_numeric": np.zeros((2, 5), dtype=np.float32),
        "candidate_categories": np.array([300, 5000], dtype=np.int64),
        "targets": np.array([1, 0], dtype=np.float32),
        "user_embedding": np.zeros(128, dtype=np.float32),
        "history_vectors": np.zeros((0, 128), dtype=np.float32),
        "history_categories": np.zeros(0, dtype=np.int64),
        "history_event_types": np.zeros(0, dtype=np.int64),
        "history_event_sources": np.zeros(0, dtype=np.int64),
    }
    batch = collate_feed_sequences([feed])
    actual = batch["candidate_categories"].numpy()[0, :2]
    assert actual.tolist() == [301, 906]


def test_validation_holdout_partition_is_deterministic_and_day_stratified():
    n_per_day = 300
    feed_ids = np.arange(1, 3 * n_per_day + 1, dtype=np.int64)
    days = np.repeat(np.array([10, 11, 12], dtype=np.int32), n_per_day)
    frame = pd.DataFrame({
        "feed_id": np.repeat(feed_ids, 2),
        "timestamp_day": np.repeat(days, 2),
    })
    first = split_validation_feeds(frame)
    second = split_validation_feeds(frame)
    for name in first:
        assert np.array_equal(np.sort(first[name]), np.sort(second[name]))
    assert sum(len(v) for v in first.values()) == len(feed_ids)
    day_by_feed = dict(zip(feed_ids.tolist(), days.tolist()))
    expected_ratio = {10: 0, 11: 0, 12: 0}
    for name, ids in first.items():
        counts = {day: sum(day_by_feed[int(fid)] == day for fid in ids) for day in expected_ratio}
        ratios = np.array(list(counts.values()), dtype=np.float64) / n_per_day
        assert np.all(ratios > 0.15)
        assert abs(len(ids) / len(feed_ids) - {"fit": 0.6, "blend": 0.2, "holdout": 0.2}[name]) < 0.03
