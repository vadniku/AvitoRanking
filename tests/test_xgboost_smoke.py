from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

xgb = pytest.importorskip("xgboost")

from avito_rank.features import BASE_NUMERIC_FEATURES
from avito_rank.v46_pipeline import _fit_xgboost


def _make_frame(rng, start: int, n_groups: int) -> pd.DataFrame:
    group_size = 6
    n = group_size * n_groups
    data = {name: rng.normal(size=n).astype(np.float32) for name in BASE_NUMERIC_FEATURES}
    data["feed_id"] = np.repeat(np.arange(start, start + n_groups, dtype=np.int64), group_size)
    data["category_id"] = rng.integers(1, 10, size=n, dtype=np.int32)
    data["target"] = np.tile(np.array([1, 0, 0, 0, 0, 0], dtype=np.int8), n_groups)
    return pd.DataFrame(data)


def test_xgboost_lambdamart_cpu_api_smoke():
    rng = np.random.default_rng(33)
    train = _make_frame(rng, 0, 12)
    val = _make_frame(rng, 100, 4)
    model, best_trees = _fit_xgboost(
        train, val, estimators=4, seed=7, early_stopping_rounds=2, device="cpu"
    )
    pred = model.predict(pd.DataFrame({
        **{name: val[name].to_numpy() for name in BASE_NUMERIC_FEATURES},
        "category_id": val["category_id"].to_numpy(),
    }))
    assert best_trees >= 1
    assert pred.shape == (len(val),)
    assert np.isfinite(pred).all()
