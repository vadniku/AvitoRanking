from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None

from catboost import CatBoostClassifier, CatBoostRanker

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, iter_test_feature_frames
from .metrics import assert_contiguous_groups, pair_fingerprint, rank_percentile_by_group
from .scoring import predict_model


def _update_fingerprint(current: tuple[int, int, int], batch: tuple[int, int, int]) -> tuple[int, int, int]:
    mask = (1 << 64) - 1
    return current[0] + batch[0], (current[1] + batch[1]) & mask, current[2] ^ batch[2]


def _template_fingerprint(path: Path, batch_size: int = 500_000) -> tuple[int, int, int]:
    if pa is None or pq is None:
        raise ImportError("pyarrow is required for Parquet input/output.")
    if not path.exists():
        raise FileNotFoundError(f"sample_submission.parquet not found: {path}")
    parquet = pq.ParquetFile(path)
    missing = {"feed_id", "item_id"}.difference(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"sample_submission is missing columns: {sorted(missing)}")
    fingerprint = (0, 0, 0)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["feed_id", "item_id"]):
        feed_ids = batch.column(0).to_numpy(zero_copy_only=False)
        item_ids = batch.column(1).to_numpy(zero_copy_only=False)
        fingerprint = _update_fingerprint(fingerprint, pair_fingerprint(feed_ids, item_ids))
    return fingerprint


def predict_full_test(
    data_root: Path,
    work_dir: Path,
    output_path: Path,
    sample_submission: Path,
    batch_feeds: int = 128,
) -> Path:
    if pa is None or pq is None:
        raise ImportError("pyarrow is required for Parquet input/output.")
    model_dir = work_dir / "models"
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing model config: {config_path}. Run training first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    specs = config.get("model_specs", [])
    if not specs:
        raise ValueError("No models are configured in models/config.json")

    models: list[tuple[object, dict, float, str]] = []
    weight_sum = 0.0
    for spec in specs:
        weight = float(spec["weight"])
        if weight <= 0:
            continue
        model_type = str(spec["type"])
        model = CatBoostRanker() if model_type == "ranker" else CatBoostClassifier() if model_type == "classifier" else None
        if model is None:
            raise ValueError(f"Unknown model type {model_type!r} in config")
        path = model_dir / spec["file"]
        model.load_model(path)
        feature_columns = spec.get("feature_columns")
        if not feature_columns:
            feature_columns = config.get("feature_columns", [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES])
        missing = [name for name in feature_columns if name not in [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]]
        if missing:
            raise ValueError(f"Model {spec['name']} references unavailable feature columns: {missing}")
        models.append((model, {**spec, "feature_columns": feature_columns}, weight, str(spec["name"])))
        weight_sum += weight
    if not models or weight_sum <= 0:
        raise ValueError("No positive-weight model selected for prediction")
    print(f"[MODEL] loaded {len(models)} selected models; blend weight sum={weight_sum:.3f}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    output_schema = pa.schema([
        pa.field("feed_id", pa.int32()), pa.field("item_id", pa.int32()), pa.field("score", pa.float32())
    ])
    writer: pq.ParquetWriter | None = None
    output_count = 0
    output_fingerprint = (0, 0, 0)
    batch_count = 0
    try:
        for frame in iter_test_feature_frames(data_root, batch_feeds=batch_feeds):
            if frame.empty:
                continue
            n = len(frame)
            feed_ids = frame["feed_id"].to_numpy(dtype=np.int32, copy=False)
            item_ids = frame["item_id"].to_numpy(dtype=np.int32, copy=False)
            assert_contiguous_groups(feed_ids, "test prediction batch")
            combined = np.zeros(n, dtype=np.float32)
            for model, spec, weight, name in models:
                raw = predict_model(
                    model,
                    str(spec["type"]),
                    frame,
                    list(spec["feature_columns"]),
                    position_aware=bool(spec.get("position_aware", False)),
                    marginalization_bins=int(spec.get("marginalization_bins", 8)),
                )
                normalized = rank_percentile_by_group(raw, feed_ids)
                combined += normalized * np.float32(weight / weight_sum)
            scores = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            table = pa.Table.from_pydict({"feed_id": feed_ids, "item_id": item_ids, "score": scores}, schema=output_schema)
            if writer is None:
                writer = pq.ParquetWriter(temp_path, output_schema, compression="zstd")
            writer.write_table(table, row_group_size=100_000)
            output_count += n
            output_fingerprint = _update_fingerprint(output_fingerprint, pair_fingerprint(feed_ids, item_ids))
            batch_count += 1
            if batch_count % 100 == 0:
                print(f"[PREDICT] processed {output_count:,} candidates", flush=True)

        if writer is None:
            raise RuntimeError("No test candidates were processed. Check the test data path.")
        writer.close()
        writer = None
        temp_path.replace(output_path)
    except Exception:
        if writer is not None:
            writer.close()
        if temp_path.exists():
            temp_path.unlink()
        raise

    expected_fingerprint = _template_fingerprint(sample_submission)
    if output_fingerprint != expected_fingerprint:
        output_path.unlink(missing_ok=True)
        raise ValueError(
            "Prediction keys do not match sample_submission. "
            f"output={output_fingerprint}; template={expected_fingerprint}. The invalid output was removed."
        )
    output_parquet = pq.ParquetFile(output_path)
    actual_rows = output_parquet.metadata.num_rows
    if actual_rows != expected_fingerprint[0]:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"Output row count {actual_rows} differs from template {expected_fingerprint[0]}")
    print(f"[SUBMISSION] {output_path} ({actual_rows:,} rows)", flush=True)
    print("[OK] Pair fingerprint matches sample_submission; all scores are finite float32", flush=True)
    return output_path
