"""A small CPU API smoke-test for the same querywise CatBoost objective.

The Kaggle run uses task_type=GPU; this test verifies Pool/group/category API
compatibility without pretending to validate GPU/CUDA in this environment.
"""

import numpy as np
from catboost import CatBoostRanker, Pool


def test_catboost_querywise_cpu_smoke():
    rng = np.random.default_rng(42)
    n_groups = 30
    group_size = 6
    n = n_groups * group_size
    x = rng.normal(size=(n, 8)).astype(np.float32)
    user_id = rng.integers(1, 10, size=n, dtype=np.int32)
    item_id = rng.integers(1, 100, size=n, dtype=np.int32)
    category = rng.integers(0, 5, size=n, dtype=np.int32)
    labels = (x[:, 0] + 0.25 * x[:, 1] > 0).astype(np.int8)
    group_id = np.repeat(np.arange(n_groups), group_size)
    data = {f"x{i}": x[:, i] for i in range(x.shape[1])}
    data["user_id"] = user_id
    data["item_id"] = item_id
    data["category_id"] = category
    import pandas as pd

    frame = pd.DataFrame(data)
    pool = Pool(frame, label=labels, group_id=group_id, cat_features=["user_id", "item_id", "category_id"])
    model = CatBoostRanker(
        loss_function="YetiRank:mode=Classic",
        eval_metric="NDCG:top=30",
        iterations=5,
        depth=3,
        task_type="CPU",
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(pool, verbose=False)
    prediction = model.predict(frame)
    assert prediction.shape == (n,)
    assert np.isfinite(prediction).all()
