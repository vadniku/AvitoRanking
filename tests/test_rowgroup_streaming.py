"""Test row-group and single-row-group Arrow streaming using tiny Arrow-like stubs."""

from pathlib import Path

import numpy as np

import avito_rank.features as features


def _make_feed(feed_id: int, offset: int) -> dict:
    rng = np.random.default_rng(feed_id)
    n = 5
    return {
        "feed_id": feed_id,
        "timestamp": 1_790_000_000,
        "user_id": 77,
        "category_id": [1, 1, 2, 2, 3],
        **{f"f{i}": rng.normal(size=n).tolist() for i in range(1, 6)},
        "item_id__embedding_idx": list(range(offset, offset + n)),
        "item_id": list(range(1000 + feed_id * 10, 1000 + feed_id * 10 + n)),
        "user_embedding": rng.integers(-10, 11, size=128).tolist(),
        "history__item_id": [9001, 9002],
        "history__category_id": [1, 2],
        "history__event_type": [1, 1],
        "history__event_source": [1, 2],
        "history__item_id__embedding_idx": [0, 1],
        "target": [1, 0, 0, 0, 0],
    }


class _FakeColumn:
    def __init__(self, values):
        self.values = values

    def to_numpy(self, zero_copy_only=False):
        return np.asarray(self.values)


class _FakeRecordBatch:
    def __init__(self, rows, column_names):
        self.rows = rows
        self.column_names = column_names
        self.schema = type("Schema", (), {
            "get_field_index": lambda _self, name: column_names.index(name)
        })()

    def column(self, index):
        name = self.column_names[index]
        return _FakeColumn([row[name] for row in self.rows])

    def take(self, indices):
        return _FakeRecordBatch([self.rows[int(i)] for i in indices], self.column_names)

    def to_pylist(self):
        return self.rows


class _FakeTable:
    def __init__(self, rows, column_names):
        self.rows = rows
        self.column_names = column_names

    def column(self, name):
        return _FakeColumn([row[name] for row in self.rows])

    def take(self, indices):
        return _FakeTable([self.rows[int(i)] for i in indices], self.column_names)

    def to_batches(self, max_chunksize=None):
        size = max_chunksize or max(1, len(self.rows))
        return [
            _FakeRecordBatch(self.rows[i : i + size], self.column_names)
            for i in range(0, len(self.rows), size)
        ]


class _FakePA:
    @staticmethod
    def array(values, type=None):
        return np.asarray(values)


class _FakeParquetFile:
    def __init__(self, row_groups, column_names):
        self.row_groups = row_groups
        self.column_names = column_names
        self.num_row_groups = len(row_groups)
        self.schema_arrow = type("Schema", (), {"names": column_names})()
        self.metadata = type("Metadata", (), {
            "num_rows": sum(len(group) for group in row_groups)
        })()

    def read_row_group(self, index, columns=None):
        names = columns or self.column_names
        rows = [{name: row[name] for name in names} for row in self.row_groups[index]]
        return _FakeTable(rows, names)

    def iter_batches(self, batch_size, columns=None):
        names = columns or self.column_names
        rows = [
            {name: row[name] for name in names}
            for group in self.row_groups
            for row in group
        ]
        for i in range(0, len(rows), batch_size):
            yield _FakeRecordBatch(rows[i : i + batch_size], names)


def _run(monkeypatch, row_groups):
    column_names = [*features.REQUIRED_COLUMNS, "target"]
    parquet_file = _FakeParquetFile(row_groups, column_names)

    class _FakePQ:
        @staticmethod
        def ParquetFile(path):
            return parquet_file

    monkeypatch.setattr(features, "pq", _FakePQ)
    monkeypatch.setattr(features, "pa", _FakePA)
    embeddings = np.random.default_rng(123).integers(
        -10, 11, size=(20, 128), dtype=np.int8
    )
    frames = list(
        features._iter_feature_frames(
            Path("tiny.parquet"), embeddings, "train", 1.0, 42, batch_feeds=2
        )
    )
    return frames


def test_multi_row_group_reader_preserves_all_feed_candidates(monkeypatch):
    rows = [
        [_make_feed(101, 0), _make_feed(102, 5)],
        [_make_feed(103, 10)],
    ]
    frames = _run(monkeypatch, rows)
    assert sum(len(frame) for frame in frames) == 15
    assert set(np.concatenate([frame["feed_id"].to_numpy() for frame in frames])) == {101, 102, 103}


def test_single_row_group_reader_keeps_bounded_arrow_batches(monkeypatch):
    rows = [[_make_feed(201, 0), _make_feed(202, 5)]]
    frames = _run(monkeypatch, rows)
    assert sum(len(frame) for frame in frames) == 10
    assert set(np.concatenate([frame["feed_id"].to_numpy() for frame in frames])) == {201, 202}
