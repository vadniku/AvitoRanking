import numpy as np

from avito_rank.metrics import ndcg_at_30, rank_percentile_by_group
from avito_rank.train import _evaluate_weights, _search_blend


def test_rank_percentile_preserves_order_and_group_boundaries():
    scores = np.array([0.2, 0.9, 0.1, 5.0, 4.0, 6.0], dtype=np.float32)
    groups = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    ranked = rank_percentile_by_group(scores, groups)
    assert np.allclose(ranked[:3], [0.5, 1.0, 0.0])
    assert np.allclose(ranked[3:], [0.5, 0.0, 1.0])


def test_rank_percentile_ties_share_average_rank():
    scores = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    groups = np.array([4, 4, 4], dtype=np.int64)
    ranked = rank_percentile_by_group(scores, groups)
    assert np.isclose(ranked[0], ranked[1])
    assert ranked[2] < ranked[0]


def test_blend_search_chooses_best_single_when_blending_is_worse():
    groups = np.repeat(np.arange(3), 3)
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=np.int8)
    good = np.array([0.9, 0.5, 0.1, 0.1, 0.9, 0.5, 0.5, 0.1, 0.9], dtype=np.float32)
    bad = 1.0 - good
    preds = {"good": good, "bad": bad}
    weights, individual = _search_blend(preds, y, groups)
    assert individual["good"] > individual["bad"]
    assert weights == {"good": 1.0}
    assert np.isclose(_evaluate_weights(preds, weights, y, groups), individual["good"])
