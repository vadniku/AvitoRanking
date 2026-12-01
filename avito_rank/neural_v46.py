from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - Kaggle installs pyarrow
    pq = None

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError:  # pragma: no cover - Kaggle image normally contains torch
    torch = None
    nn = None
    F = None
    DataLoader = Dataset = Subset = object

from .features import load_embedding_table
from .metrics import ndcg_at_30

NEURAL_COLUMNS = [
    "feed_id", "timestamp", "category_id", "f1", "f2", "f3", "f4", "f5",
    "item_id__embedding_idx", "item_id", "user_embedding",
    "history__item_id__embedding_idx", "history__category_id",
    "history__event_type", "history__event_source",
]


def _as_array(value, dtype, expected: int | None = None, fill=0) -> np.ndarray:
    arr = np.asarray(value if value is not None else [], dtype=dtype).reshape(-1)
    if expected is not None:
        if len(arr) < expected:
            padded = np.full(expected, fill, dtype=dtype)
            padded[:len(arr)] = arr
            arr = padded
        elif len(arr) > expected:
            arr = arr[:expected]
    return arr


def _iter_source_feeds(path: Path, split: str, batch_feeds: int = 128):
    if pq is None:
        raise ImportError("pyarrow is required to build Transformer sequence caches")
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    missing = [c for c in NEURAL_COLUMNS if c not in names]
    if missing:
        raise ValueError(f"{path.name} is missing Transformer columns: {missing}")
    if split in {"train", "val"} and "target" not in names:
        raise ValueError(f"{split} must contain target for Transformer training")
    cols = [c for c in NEURAL_COLUMNS if c in names]
    if "target" in names and split in {"train", "val"}:
        cols.append("target")
    for batch in parquet.iter_batches(batch_size=max(1, int(batch_feeds)), columns=cols):
        for feed in batch.to_pylist():
            yield feed


def _save_neural_part(path: Path, feeds: Sequence[dict], split: str) -> tuple[int, int]:
    feed_ids: list[int] = []
    timestamps: list[int] = []
    users: list[np.ndarray] = []
    feed_offsets = [0]
    hist_offsets = [0]

    cand_item_ids: list[np.ndarray] = []
    cand_emb_idx: list[np.ndarray] = []
    cand_cat: list[np.ndarray] = []
    cand_num: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    hist_emb_idx: list[np.ndarray] = []
    hist_cat: list[np.ndarray] = []
    hist_type: list[np.ndarray] = []
    hist_source: list[np.ndarray] = []

    n_candidates = 0
    n_history = 0
    for feed in feeds:
        item_ids = _as_array(feed.get("item_id"), np.int32)
        m = len(item_ids)
        if m == 0:
            continue
        feed_id = int(feed["feed_id"])
        categories = _as_array(feed.get("category_id"), np.int16, m, 0)
        emb_idx = _as_array(feed.get("item_id__embedding_idx"), np.int32, m, -1)
        numeric = np.column_stack([
            _as_array(feed.get(f"f{i}"), np.float32, m, 0) for i in range(1, 6)
        ]).astype(np.float16)
        if split in {"train", "val"}:
            y = _as_array(feed.get("target"), np.int8, m, -1)
            if ((y < 0) | (y > 1)).any():
                raise ValueError(f"Invalid target in feed_id={feed_id}")
        else:
            y = np.zeros(m, dtype=np.int8)
        user = _as_array(feed.get("user_embedding"), np.float32, 128, 0).astype(np.float16)

        hist_idx = _as_array(feed.get("history__item_id__embedding_idx"), np.int32)
        h = min(len(hist_idx), 256)
        hist_idx = hist_idx[:h]
        hist_categories = _as_array(feed.get("history__category_id"), np.int16, h, 0)
        hist_types = _as_array(feed.get("history__event_type"), np.int16, h, 0)
        hist_sources = _as_array(feed.get("history__event_source"), np.int16, h, 0)

        feed_ids.append(feed_id)
        timestamps.append(int(feed.get("timestamp") or 0))
        users.append(user)
        cand_item_ids.append(item_ids)
        cand_emb_idx.append(emb_idx)
        cand_cat.append(categories)
        cand_num.append(numeric)
        targets.append(y)
        hist_emb_idx.append(hist_idx)
        hist_cat.append(hist_categories)
        hist_type.append(hist_types)
        hist_source.append(hist_sources)
        n_candidates += m
        n_history += h
        feed_offsets.append(n_candidates)
        hist_offsets.append(n_history)

    if not feed_ids:
        raise ValueError(f"No non-empty feeds found in {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            feed_ids=np.asarray(feed_ids, dtype=np.int32),
            timestamps=np.asarray(timestamps, dtype=np.int64),
            user_embeddings=np.asarray(users, dtype=np.float16),
            feed_offsets=np.asarray(feed_offsets, dtype=np.int64),
            candidate_item_ids=np.concatenate(cand_item_ids).astype(np.int32),
            candidate_embedding_idx=np.concatenate(cand_emb_idx).astype(np.int32),
            candidate_categories=np.concatenate(cand_cat).astype(np.int16),
            candidate_numeric=np.concatenate(cand_num).astype(np.float16),
            targets=np.concatenate(targets).astype(np.int8),
            history_offsets=np.asarray(hist_offsets, dtype=np.int64),
            history_embedding_idx=np.concatenate(hist_emb_idx).astype(np.int32) if n_history else np.zeros(0, dtype=np.int32),
            history_categories=np.concatenate(hist_cat).astype(np.int16) if n_history else np.zeros(0, dtype=np.int16),
            history_event_types=np.concatenate(hist_type).astype(np.int16) if n_history else np.zeros(0, dtype=np.int16),
            history_event_sources=np.concatenate(hist_source).astype(np.int16) if n_history else np.zeros(0, dtype=np.int16),
        )
    os.replace(temp, path)
    return len(feed_ids), n_candidates


def build_neural_cache(
    data_root: Path,
    feature_cache: Path,
    neural_root: Path,
    split: str,
    batch_feeds: int = 128,
    force: bool = False,
) -> Path:
    """Stream compact per-feed candidate/history sidecars to bounded-size NPZ chunks.

    Embedding vectors are not duplicated: only split-local indices are stored and
    resolved lazily from the corresponding split memmap during DataLoader batching.
    Each Parquet source part is split into multiple small cache chunks to avoid
    retaining all nested feed rows from a ~0.5M-candidate Parquet part in RAM.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    if pq is None:
        raise ImportError("pyarrow is required to build Transformer sequence caches")

    source_dir = data_root / split / "impressions"
    all_files = sorted(source_dir.glob("part-*.parquet"))
    if not all_files:
        raise FileNotFoundError(f"No source parts found: {source_dir}")
    if split == "train":
        manifest_path = feature_cache / "train" / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Train feature manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected_names = manifest.get("selected_parts", [])
        if not selected_names:
            raise ValueError("Train manifest has no selected_parts; cannot align Transformer sample")
        source_files = [source_dir / name for name in selected_names]
    else:
        source_files = all_files

    output_dir = neural_root / split
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep cache chunk sizes bounded even when feature extraction uses large batches.
    chunk_feeds = max(32, min(512, int(batch_feeds) * 2))
    source_names = [p.name for p in source_files]
    config = {
        "version": 2,
        "split": split,
        "selected_parts": source_names,
        "source_parts_total": len(all_files),
        "max_history": 256,
        "candidate_numeric": [f"f{i}" for i in range(1, 6)],
        "chunk_feeds": chunk_feeds,
    }
    config_path = output_dir / "manifest.json"
    old_manifest = None
    if config_path.exists():
        try:
            old_manifest = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old_manifest = None
    same_config = bool(old_manifest) and all(old_manifest.get(k) == v for k, v in config.items())
    cache_complete = bool(old_manifest and old_manifest.get("complete", False)) and all(
        any(output_dir.glob(f"{source_path.stem}__chunk_*.npz")) for source_path in source_files
    )
    if not force and same_config and cache_complete:
        print(
            f"[TRANSFORMER DATA] {split}: reusing {old_manifest.get('cached_chunks', 0):,} cached chunks; "
            f"feeds={old_manifest.get('feeds', 0):,}; candidates={old_manifest.get('candidates', 0):,}",
            flush=True,
        )
        return output_dir
    # Reuse only a fully completed cache. Incomplete caches are rebuilt atomically.
    if force or not same_config or not cache_complete:
        for old in output_dir.glob("part-*.npz"):
            old.unlink()
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    total_feeds = total_candidates = total_chunks = 0
    progress_step = max(1, math.ceil(len(source_files) / 8))
    started = time.perf_counter()
    for i, source_path in enumerate(source_files, 1):
        chunk_buffer: list[dict] = []
        chunk_index = 0
        part_feeds = part_candidates = 0

        def flush_chunk() -> None:
            nonlocal chunk_index, part_feeds, part_candidates, total_chunks
            if not chunk_buffer:
                return
            out_path = output_dir / f"{source_path.stem}__chunk_{chunk_index:05d}.npz"
            n_feeds, n_candidates = _save_neural_part(out_path, chunk_buffer, split)
            part_feeds += n_feeds
            part_candidates += n_candidates
            total_chunks += 1
            chunk_buffer.clear()
            chunk_index += 1

        for feed in _iter_source_feeds(source_path, split, batch_feeds=batch_feeds):
            chunk_buffer.append(feed)
            if len(chunk_buffer) >= chunk_feeds:
                flush_chunk()
        flush_chunk()
        if part_feeds == 0:
            raise ValueError(f"No feeds were converted from {source_path}")
        total_feeds += part_feeds
        total_candidates += part_candidates
        if i % progress_step == 0 or i == len(source_files):
            print(
                f"[TRANSFORMER DATA] {split}: source {i}/{len(source_files)}; "
                f"feeds={total_feeds:,}; candidates={total_candidates:,}; "
                f"chunks={total_chunks:,}; elapsed={time.perf_counter() - started:.0f}s",
                flush=True,
            )

    chunk_files = sorted(output_dir.glob("part-*.npz"))
    # Confirm that every selected source part produced at least one cache chunk.
    complete_sources = all(any(output_dir.glob(f"{p.stem}__chunk_*.npz")) for p in source_files)
    final_manifest = {
        **config,
        "cached_chunks": len(chunk_files),
        "feeds": total_feeds,
        "candidates": total_candidates,
        "complete": bool(complete_sources),
    }
    config_path.write_text(json.dumps(final_manifest, indent=2), encoding="utf-8")
    if not final_manifest["complete"]:
        raise RuntimeError(f"Transformer sidecar cache incomplete for split={split}")
    print(
        f"[TRANSFORMER DATA] {split} complete: {total_feeds:,} feeds / "
        f"{total_candidates:,} candidates / {len(chunk_files):,} chunks",
        flush=True,
    )
    return output_dir


@dataclass
class NeuralArrays:
    feed_ids: np.ndarray
    timestamps: np.ndarray
    user_embeddings: np.ndarray
    feed_offsets: np.ndarray
    candidate_item_ids: np.ndarray
    candidate_embedding_idx: np.ndarray
    candidate_categories: np.ndarray
    candidate_numeric: np.ndarray
    targets: np.ndarray
    history_offsets: np.ndarray
    history_embedding_idx: np.ndarray
    history_categories: np.ndarray
    history_event_types: np.ndarray
    history_event_sources: np.ndarray

    @property
    def n_feeds(self) -> int:
        return int(len(self.feed_ids))

    @property
    def n_candidates(self) -> int:
        return int(len(self.candidate_item_ids))


def load_neural_arrays(cache_dir: Path) -> NeuralArrays:
    """Load per-part NPZ caches in two passes without retaining all parts in RAM."""
    files = sorted(cache_dir.glob("part-*.npz"))
    if not files:
        raise FileNotFoundError(f"No Transformer part caches in {cache_dir}")

    # Pass 1: inspect array lengths one part at a time; no large arrays are retained.
    totals = {"feeds": 0, "candidates": 0, "history": 0}
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            totals["feeds"] += int(len(z["feed_ids"]))
            totals["candidates"] += int(len(z["candidate_item_ids"]))
            totals["history"] += int(len(z["history_embedding_idx"]))

    nf, nc, nh = totals["feeds"], totals["candidates"], totals["history"]
    feed_ids = np.empty(nf, dtype=np.int32)
    timestamps = np.empty(nf, dtype=np.int64)
    user_embeddings = np.empty((nf, 128), dtype=np.float16)
    feed_offsets = np.empty(nf + 1, dtype=np.int64)
    feed_offsets[0] = 0
    candidate_item_ids = np.empty(nc, dtype=np.int32)
    candidate_embedding_idx = np.empty(nc, dtype=np.int32)
    candidate_categories = np.empty(nc, dtype=np.int16)
    candidate_numeric = np.empty((nc, 5), dtype=np.float16)
    targets = np.empty(nc, dtype=np.int8)
    history_offsets = np.empty(nf + 1, dtype=np.int64)
    history_offsets[0] = 0
    history_embedding_idx = np.empty(nh, dtype=np.int32)
    history_categories = np.empty(nh, dtype=np.int16)
    history_event_types = np.empty(nh, dtype=np.int16)
    history_event_sources = np.empty(nh, dtype=np.int16)

    # Pass 2: read one compressed part, copy it into the final preallocated arrays,
    # then release it before opening the next part.
    fbase = cbase = hbase = 0
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            nfp = int(len(z["feed_ids"]))
            ncp = int(len(z["candidate_item_ids"]))
            nhp = int(len(z["history_embedding_idx"]))
            feed_ids[fbase:fbase+nfp] = z["feed_ids"]
            timestamps[fbase:fbase+nfp] = z["timestamps"]
            user_embeddings[fbase:fbase+nfp] = z["user_embeddings"]
            candidate_item_ids[cbase:cbase+ncp] = z["candidate_item_ids"]
            candidate_embedding_idx[cbase:cbase+ncp] = z["candidate_embedding_idx"]
            candidate_categories[cbase:cbase+ncp] = z["candidate_categories"]
            candidate_numeric[cbase:cbase+ncp] = z["candidate_numeric"]
            targets[cbase:cbase+ncp] = z["targets"]
            history_embedding_idx[hbase:hbase+nhp] = z["history_embedding_idx"]
            history_categories[hbase:hbase+nhp] = z["history_categories"]
            history_event_types[hbase:hbase+nhp] = z["history_event_types"]
            history_event_sources[hbase:hbase+nhp] = z["history_event_sources"]
            feed_offsets[fbase+1:fbase+nfp+1] = z["feed_offsets"][1:] + cbase
            history_offsets[fbase+1:fbase+nfp+1] = z["history_offsets"][1:] + hbase
            fbase += nfp
            cbase += ncp
            hbase += nhp

    if (fbase, cbase, hbase) != (nf, nc, nh):
        raise RuntimeError("Transformer sidecar allocation/copy mismatch")
    return NeuralArrays(
        feed_ids, timestamps, user_embeddings, feed_offsets,
        candidate_item_ids, candidate_embedding_idx, candidate_categories,
        candidate_numeric, targets, history_offsets, history_embedding_idx,
        history_categories, history_event_types, history_event_sources,
    )


class FeedSequenceDataset(Dataset):
    def __init__(self, arrays: NeuralArrays, embedding_table: np.ndarray, indices: np.ndarray | None = None):
        if torch is None:
            raise ImportError("PyTorch is required for Transformer models")
        self.arrays = arrays
        self.embedding_table = embedding_table
        self.indices = np.arange(arrays.n_feeds, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def _embedding_rows(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        valid = (idx >= 0) & (idx < self.embedding_table.shape[0])
        result = np.zeros((len(idx), 128), dtype=np.float32)
        if valid.any():
            result[valid] = np.asarray(self.embedding_table[idx[valid]], dtype=np.float32)
        return result

    def __getitem__(self, item: int) -> dict:
        feed_idx = int(self.indices[item])
        a = self.arrays
        c0, c1 = int(a.feed_offsets[feed_idx]), int(a.feed_offsets[feed_idx + 1])
        h0, h1 = int(a.history_offsets[feed_idx]), int(a.history_offsets[feed_idx + 1])
        candidate_idx = a.candidate_embedding_idx[c0:c1]
        history_idx = a.history_embedding_idx[h0:h1]
        return {
            "feed_id": int(a.feed_ids[feed_idx]),
            "timestamp": int(a.timestamps[feed_idx]),
            "item_ids": a.candidate_item_ids[c0:c1].astype(np.int32, copy=False),
            "candidate_vectors": self._embedding_rows(candidate_idx),
            "candidate_numeric": a.candidate_numeric[c0:c1].astype(np.float32),
            "candidate_categories": a.candidate_categories[c0:c1].astype(np.int64),
            "targets": a.targets[c0:c1].astype(np.float32),
            "user_embedding": a.user_embeddings[feed_idx].astype(np.float32),
            "history_vectors": self._embedding_rows(history_idx),
            "history_categories": a.history_categories[h0:h1].astype(np.int64),
            "history_event_types": a.history_event_types[h0:h1].astype(np.int64),
            "history_event_sources": a.history_event_sources[h0:h1].astype(np.int64),
        }


def collate_feed_sequences(batch: Sequence[dict]) -> dict:
    if torch is None:
        raise ImportError("PyTorch is required")
    batch_size = len(batch)
    max_candidates = max(len(x["item_ids"]) for x in batch)
    max_history = max(1, max(len(x["history_categories"]) for x in batch))
    candidate_vectors = np.zeros((batch_size, max_candidates, 128), dtype=np.float32)
    candidate_numeric = np.zeros((batch_size, max_candidates, 5), dtype=np.float32)
    candidate_categories = np.zeros((batch_size, max_candidates), dtype=np.int64)
    targets = np.zeros((batch_size, max_candidates), dtype=np.float32)
    candidate_padding_mask = np.ones((batch_size, max_candidates), dtype=bool)
    history_vectors = np.zeros((batch_size, max_history, 128), dtype=np.float32)
    history_categories = np.zeros((batch_size, max_history), dtype=np.int64)
    history_types = np.zeros((batch_size, max_history), dtype=np.int64)
    history_sources = np.zeros((batch_size, max_history), dtype=np.int64)
    history_padding_mask = np.ones((batch_size, max_history), dtype=bool)
    user_embeddings = np.zeros((batch_size, 128), dtype=np.float32)
    feed_ids, item_ids, candidate_lengths = [], [], []

    for i, feed in enumerate(batch):
        m = len(feed["item_ids"])
        h = len(feed["history_categories"])
        candidate_vectors[i, :m] = feed["candidate_vectors"]
        candidate_numeric[i, :m] = feed["candidate_numeric"]
        candidate_categories[i, :m] = (np.maximum(feed["candidate_categories"].astype(np.int64), 0) % 4095 + 1)
        targets[i, :m] = feed["targets"]
        candidate_padding_mask[i, :m] = False
        user_embeddings[i] = feed["user_embedding"]
        if h:
            history_vectors[i, :h] = feed["history_vectors"]
            history_categories[i, :h] = (np.maximum(feed["history_categories"].astype(np.int64), 0) % 4095 + 1)
            history_types[i, :h] = (np.maximum(feed["history_event_types"].astype(np.int64), 0) % 255 + 1)
            history_sources[i, :h] = (np.maximum(feed["history_event_sources"].astype(np.int64), 0) % 255 + 1)
            history_padding_mask[i, :h] = False
        else:
            # Keep one valid all-zero sentinel to avoid all-masked attention rows.
            history_padding_mask[i, 0] = False
        feed_ids.append(feed["feed_id"])
        item_ids.append(feed["item_ids"])
        candidate_lengths.append(m)

    return {
        "candidate_vectors": torch.from_numpy(candidate_vectors),
        "candidate_numeric": torch.from_numpy(candidate_numeric),
        "candidate_categories": torch.from_numpy(candidate_categories),
        "targets": torch.from_numpy(targets),
        "candidate_padding_mask": torch.from_numpy(candidate_padding_mask),
        "history_vectors": torch.from_numpy(history_vectors),
        "history_categories": torch.from_numpy(history_categories),
        "history_types": torch.from_numpy(history_types),
        "history_sources": torch.from_numpy(history_sources),
        "history_padding_mask": torch.from_numpy(history_padding_mask),
        "user_embeddings": torch.from_numpy(user_embeddings),
        "feed_ids": np.asarray(feed_ids, dtype=np.int32),
        "item_ids": item_ids,
        "candidate_lengths": np.asarray(candidate_lengths, dtype=np.int32),
    }


if nn is not None:
    class CandidateHistoryTransformer(nn.Module):
        """Cross-attention ranker: each candidate queries the user's event history."""

        def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.10):
            super().__init__()
            self.item_projection = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model))
            self.user_projection = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model))
            self.numeric_projection = nn.Sequential(
                nn.Linear(5, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
            )
            self.category_embedding = nn.Embedding(4096, 24, padding_idx=0)
            self.category_projection = nn.Linear(24, d_model, bias=False)
            self.event_type_embedding = nn.Embedding(256, 16, padding_idx=0)
            self.event_source_embedding = nn.Embedding(256, 16, padding_idx=0)
            self.age_embedding = nn.Embedding(256, d_model)
            self.history_type_projection = nn.Linear(56, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
                dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
            )
            self.history_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.cross_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.query_norm = nn.LayerNorm(d_model)
            self.history_norm = nn.LayerNorm(d_model)
            self.scorer = nn.Sequential(
                nn.Linear(5*d_model, 2*d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(2*d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
            )

        def forward(self, batch: dict) -> torch.Tensor:
            cand_vec = F.normalize(batch["candidate_vectors"].float(), dim=-1, eps=1e-6)
            hist_vec = F.normalize(batch["history_vectors"].float(), dim=-1, eps=1e-6)
            user_vec = F.normalize(batch["user_embeddings"].float(), dim=-1, eps=1e-6)

            user_token = self.user_projection(user_vec).unsqueeze(1)
            candidate = (
                self.item_projection(cand_vec)
                + self.numeric_projection(batch["candidate_numeric"].float())
                + self.category_projection(self.category_embedding(batch["candidate_categories"]))
                + user_token
            )
            age_ids = torch.arange(hist_vec.shape[1], device=hist_vec.device).clamp_max(255)
            age_tokens = self.age_embedding(age_ids).unsqueeze(0).expand(hist_vec.shape[0], -1, -1)
            hist_features = torch.cat([
                self.category_embedding(batch["history_categories"]),
                self.event_type_embedding(batch["history_types"]),
                self.event_source_embedding(batch["history_sources"]),
            ], dim=-1)
            history = self.item_projection(hist_vec) + self.history_type_projection(hist_features) + age_tokens
            history = self.history_encoder(history, src_key_padding_mask=batch["history_padding_mask"])
            attended, _ = self.cross_attention(
                query=self.query_norm(candidate), key=self.history_norm(history), value=history,
                key_padding_mask=batch["history_padding_mask"], need_weights=False,
            )
            attended = attended + candidate
            combined = torch.cat([
                candidate, attended, candidate * attended, candidate - attended, user_token.expand_as(candidate)
            ], dim=-1)
            scores = self.scorer(combined).squeeze(-1)
            return scores.masked_fill(batch["candidate_padding_mask"], -1e4)
else:  # pragma: no cover
    CandidateHistoryTransformer = None


if nn is not None:
    class FeedCandidateTransformer(nn.Module):
        """Transformer baseline-style ranker over the candidate set + user context.

        It uses the user embedding and candidate item embeddings/numeric/category
        features, and self-attention across the candidates in a feed. It deliberately
        does not use the user's event sequence; that signal is evaluated by the
        candidate-history attention architecture separately.
        """

        def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.10):
            super().__init__()
            self.item_projection = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model))
            self.user_projection = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model))
            self.numeric_projection = nn.Sequential(
                nn.Linear(5, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
            )
            self.category_embedding = nn.Embedding(4096, 24, padding_idx=0)
            self.category_projection = nn.Linear(24, d_model, bias=False)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
                dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
            )
            self.candidate_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.scorer = nn.Sequential(
                nn.Linear(3*d_model, 2*d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(2*d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
            )

        def forward(self, batch: dict) -> torch.Tensor:
            item_vec = F.normalize(batch["candidate_vectors"].float(), dim=-1, eps=1e-6)
            user_vec = F.normalize(batch["user_embeddings"].float(), dim=-1, eps=1e-6)
            user_token = self.user_projection(user_vec).unsqueeze(1)
            candidates = (
                self.item_projection(item_vec)
                + self.numeric_projection(batch["candidate_numeric"].float())
                + self.category_projection(self.category_embedding(batch["candidate_categories"]))
                + user_token
            )
            encoded = self.candidate_encoder(
                candidates, src_key_padding_mask=batch["candidate_padding_mask"]
            )
            user_context = user_token.expand_as(encoded)
            features = torch.cat([encoded, user_context, encoded * user_context], dim=-1)
            scores = self.scorer(features).squeeze(-1)
            return scores.masked_fill(batch["candidate_padding_mask"], -1e4)
else:  # pragma: no cover
    FeedCandidateTransformer = None


def make_transformer(model_kind: str):
    if torch is None:
        raise ImportError("PyTorch is required for Transformer models")
    if model_kind in {"feed_candidate_baseline", "official_style_baseline"}:
        return FeedCandidateTransformer()
    if model_kind in {"candidate_history_attention", "history_attention"}:
        return CandidateHistoryTransformer()
    raise ValueError(f"Unknown Transformer model_kind={model_kind!r}")


def pairwise_list_loss(scores: torch.Tensor, targets: torch.Tensor, padding_mask: torch.Tensor, max_pairs: int = 4096) -> torch.Tensor:
    """Equal-weight mean pairwise logistic loss across feeds in a batch."""
    losses = []
    for row in range(scores.shape[0]):
        valid = ~padding_mask[row]
        y = targets[row][valid] > 0.5
        s = scores[row][valid]
        positive = s[y]
        negative = s[~y]
        if positive.numel() == 0 or negative.numel() == 0:
            continue
        n_pairs = positive.numel() * negative.numel()
        if n_pairs > max_pairs:
            pos_idx = torch.randint(positive.numel(), (max_pairs,), device=scores.device)
            neg_idx = torch.randint(negative.numel(), (max_pairs,), device=scores.device)
            diff = positive[pos_idx] - negative[neg_idx]
        else:
            diff = positive[:, None] - negative[None, :]
        losses.append(F.softplus(-diff).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _predict_neural_loader(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    feed_out, item_out, score_out, target_out = [], [], [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            moved = _move_batch(batch, device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(moved)
            else:
                logits = model(moved)
            scores = logits.detach().float().cpu().numpy()
            targets = batch["targets"].numpy()
            for i, n in enumerate(batch["candidate_lengths"]):
                n = int(n)
                feed_out.append(np.full(n, int(batch["feed_ids"][i]), dtype=np.int32))
                item_out.append(np.asarray(batch["item_ids"][i], dtype=np.int32))
                score_out.append(scores[i, :n].astype(np.float32))
                target_out.append(targets[i, :n].astype(np.int8))
    return (
        np.concatenate(feed_out), np.concatenate(item_out),
        np.concatenate(score_out), np.concatenate(target_out),
    )


def predict_neural(model, dataset: Dataset, batch_size: int = 16, device: str | None = None):
    if torch is None:
        raise ImportError("PyTorch is required")
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_feed_sequences)
    return _predict_neural_loader(model, loader, target_device)


def train_transformer(
    train_dataset: Dataset,
    val_dataset: Dataset,
    val_fit_indices: np.ndarray,
    output_path: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 1.5e-4,
    patience: int = 1,
    seed: int = 2027,
    device: str | None = None,
    model_kind: str = "candidate_history_attention",
) -> tuple[nn.Module, dict]:
    if torch is None:
        raise ImportError("PyTorch is required for Transformer models")
    torch.manual_seed(seed)
    np.random.seed(seed)
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True
    model = make_transformer(model_kind).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_feed_sequences, drop_last=False,
    )
    val_fit_loader = DataLoader(
        Subset(val_dataset, np.asarray(val_fit_indices, dtype=np.int64).tolist()),
        batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_feed_sequences,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=target_device.type == "cuda")
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    history = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, int(epochs) + 1):
        model.train()
        epoch_losses = []
        started = time.perf_counter()
        for step, batch in enumerate(train_loader, 1):
            moved = _move_batch(batch, target_device)
            optimizer.zero_grad(set_to_none=True)
            if target_device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(moved)
                    loss = pairwise_list_loss(logits, moved["targets"], moved["candidate_padding_mask"])
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(moved)
                loss = pairwise_list_loss(logits, moved["targets"], moved["candidate_padding_mask"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            if step % 500 == 0:
                print(f"[TRANSFORMER] epoch={epoch}/{epochs}; step={step}/{len(train_loader)}; loss={np.mean(epoch_losses[-100:]):.5f}", flush=True)
        pred = _predict_neural_loader(model, val_fit_loader, target_device)
        val_score = ndcg_at_30(pred[3], pred[2], pred[0])
        epoch_info = {
            "epoch": epoch,
            "train_pairwise_loss": float(np.mean(epoch_losses)) if epoch_losses else None,
            "val_fit_ndcg_at_30": float(val_score),
            "model_kind": model_kind,
            "seconds": float(time.perf_counter() - started),
        }
        history.append(epoch_info)
        print(f"[TRANSFORMER] epoch={epoch}; loss={epoch_info['train_pairwise_loss']:.5f}; val_fit_NDCG@30={val_score:.6f}; seconds={epoch_info['seconds']:.0f}", flush=True)
        if val_score > best_score + 1e-6:
            best_score = float(val_score)
            best_epoch = epoch
            stale = 0
            torch.save({"state_dict": model.state_dict(), "best_epoch": best_epoch}, output_path)
        else:
            stale += 1
            if stale >= patience:
                break
    checkpoint = torch.load(output_path, map_location=target_device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model, {"best_epoch": best_epoch, "best_val_fit_ndcg_at_30": best_score, "history": history}


def fit_transformer_fixed_epochs(
    train_dataset: Dataset,
    output_path: Path,
    *,
    model_kind: str,
    epochs: int,
    batch_size: int = 16,
    learning_rate: float = 1.5e-4,
    seed: int = 2027,
    device: str | None = None,
) -> tuple[nn.Module, dict]:
    """Refit on all supplied feeds for a fixed epoch count; no fake/empty eval set."""
    if torch is None:
        raise ImportError("PyTorch is required for Transformer refit")
    torch.manual_seed(seed)
    np.random.seed(seed)
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True
    model = make_transformer(model_kind).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_feed_sequences, drop_last=False,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=target_device.type == "cuda")
    history = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, max(1, int(epochs)) + 1):
        model.train()
        losses = []
        started = time.perf_counter()
        for step, batch in enumerate(loader, 1):
            moved = _move_batch(batch, target_device)
            optimizer.zero_grad(set_to_none=True)
            if target_device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(moved)
                    loss = pairwise_list_loss(logits, moved["targets"], moved["candidate_padding_mask"])
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(moved)
                loss = pairwise_list_loss(logits, moved["targets"], moved["candidate_padding_mask"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_loss = float(np.mean(losses)) if losses else float("nan")
        history.append({"epoch": epoch, "train_pairwise_loss": epoch_loss,
                        "seconds": float(time.perf_counter() - started)})
        print(f"[TRANSFORMER REFIT] kind={model_kind}; epoch={epoch}/{epochs}; loss={epoch_loss:.5f}; seconds={history[-1]['seconds']:.0f}", flush=True)
    torch.save({"state_dict": model.state_dict(), "best_epoch": int(epochs), "model_kind": model_kind}, output_path)
    return model, {"epochs": int(epochs), "history": history, "model_kind": model_kind}


def save_neural_predictions(path: Path, predictions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> Path:
    if pq is None:
        raise ImportError("pyarrow is required for Transformer prediction output")
    import pyarrow as pa
    feed_ids, item_ids, scores, targets = predictions
    table = pa.Table.from_pydict({
        "feed_id": feed_ids.astype(np.int32),
        "item_id": item_ids.astype(np.int32),
        "score": scores.astype(np.float32),
        "target": targets.astype(np.int8),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path
