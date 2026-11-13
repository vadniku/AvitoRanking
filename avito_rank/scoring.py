from __future__ import annotations

import numpy as np
import pandas as pd

POSITION_FEATURE = "position_percentile"


def predict_model(
    model,
    model_type: str,
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    position_aware: bool = False,
    marginalization_bins: int = 8,
) -> np.ndarray:
    """Predict raw scores; position-aware models integrate over uniform positions.

    In randomized Val/Test, the original shown position is unavailable. For each
    candidate we therefore approximate E_p[f(x, p)] using midpoint quadrature on
    [0, 1]. Every candidate is evaluated at the same set of possible positions;
    scores are averaged before ranking within the feed.
    """
    if model_type not in {"ranker", "classifier"}:
        raise ValueError(f"Unsupported model type: {model_type}")
    if position_aware:
        if POSITION_FEATURE not in feature_columns:
            raise ValueError("Position-aware model is missing position_percentile")
        if marginalization_bins < 2:
            raise ValueError("marginalization_bins must be at least 2")
        x = frame[feature_columns].copy()
        prediction = np.zeros(len(x), dtype=np.float64)
        positions = (np.arange(marginalization_bins, dtype=np.float32) + 0.5) / marginalization_bins
        for position in positions:
            x[POSITION_FEATURE] = position
            if model_type == "ranker":
                current = model.predict(x)
            else:
                current = model.predict_proba(x)[:, 1]
            prediction += np.asarray(current, dtype=np.float64).reshape(-1)
        prediction /= float(marginalization_bins)
    elif model_type == "ranker":
        prediction = np.asarray(model.predict(frame[feature_columns]), dtype=np.float64).reshape(-1)
    else:
        prediction = np.asarray(model.predict_proba(frame[feature_columns])[:, 1], dtype=np.float64)
    if prediction.shape != (len(frame),) or not np.isfinite(prediction).all():
        raise RuntimeError("Model generated invalid predictions")
    return prediction.astype(np.float32)
