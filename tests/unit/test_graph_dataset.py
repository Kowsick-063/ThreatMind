
import json

import numpy as np
import pytest

from graph_experiment import dataset as graph_dataset
from graph_experiment.dataset import (
    GraphDataset,
    prepare_graph_dataset,
    GRAPH_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    SEQUENCE_LENGTH,
    WINDOW_SECONDS,
)


def make_snapshot(timestamp):
    return {
        "timestamp": timestamp,
        "nodes": [
            {
                "ip": "192.0.2.1",
                **{
                    name: 0
                    for name in NODE_FEATURE_NAMES
                },
            }
        ],
        "edges": [],
        "graph_features": {
            name: 0
            for name in GRAPH_FEATURE_NAMES
        },
        "attack_label": "BENIGN",
        "is_attack": 0,
    }


def write_snapshots(path, timestamps):
    with path.open("w", encoding="utf-8") as file:
        for timestamp in timestamps:
            snapshot = make_snapshot(timestamp)
            file.write(json.dumps(snapshot) + "\n")


def build_dataset(tmp_path, timestamps):
    snapshot_file = tmp_path / "snapshots.jsonl"
    output_file = tmp_path / "dataset.npz"
    metadata_file = tmp_path / "metadata.json"

    write_snapshots(snapshot_file, timestamps)

    metadata = prepare_graph_dataset(
        sequence_file=tmp_path / "unused_sequences.jsonl",
        snapshot_file=snapshot_file,
        output_file=output_file,
        metadata_file=metadata_file,
    )

    return GraphDataset(output_file), metadata


@pytest.fixture
def contiguous_dataset(tmp_path):
    timestamps = np.arange(1000) * WINDOW_SECONDS
    return build_dataset(tmp_path, timestamps.tolist())


def test_contiguous_dataset_expected_counts(
    contiguous_dataset,
):
    dataset, metadata = contiguous_dataset

    assert len(dataset) == 820

    assert len(
        dataset.split("train")["sequence_indices"]
    ) == 640

    assert len(
        dataset.split("validation")["sequence_indices"]
    ) == 90

    assert len(
        dataset.split("test")["sequence_indices"]
    ) == 90


def test_sequence_accounting(contiguous_dataset):
    _, metadata = contiguous_dataset

    stats = metadata["sequence_validation"]

    assert stats["total_candidates"] == 940
    assert stats["accepted_sequences"] == 820
    assert stats["discarded_temporal_gaps"] == 0
    assert stats["discarded_cross_boundary"] == 120
    assert stats["sequence_accounting_verified"] is True


def test_source_provenance(contiguous_dataset):
    _, metadata = contiguous_dataset

    assert metadata["source_sequence_file_used"] is False
    assert metadata["source_snapshot_file_used"] is True


def test_global_paths_remain_unchanged(tmp_path):
    original_snapshot = graph_dataset.SNAPSHOT_FILE
    original_sequence = graph_dataset.SEQUENCE_FILE

    build_dataset(
        tmp_path,
        (np.arange(1000) * 5).tolist(),
    )

    assert graph_dataset.SNAPSHOT_FILE == original_snapshot
    assert graph_dataset.SEQUENCE_FILE == original_sequence


@pytest.mark.parametrize(
    "split,lower,upper",
    [
        ("train", 0, 700),
        ("validation", 700, 850),
        ("test", 850, 1000),
    ],
)
def test_partition_isolation(
    contiguous_dataset,
    split,
    lower,
    upper,
):
    dataset, _ = contiguous_dataset
    rows = dataset.split(split)["sequence_indices"]

    for indices in rows:
        assert indices[0] >= lower
        assert indices[-1] + 1 < upper
        assert len(indices) == SEQUENCE_LENGTH
        assert np.all(np.diff(indices) == 1)


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"],
)
def test_loader_history_target_alignment(
    contiguous_dataset,
    split,
):
    dataset, _ = contiguous_dataset

    history = dataset.sequence(split, 0)
    target = dataset.target(split, 0)

    assert len(history) == SEQUENCE_LENGTH

    timestamps = [
        snapshot["timestamp"]
        for snapshot in history
    ]

    timestamps.append(target["timestamp"])

    assert np.all(
        np.diff(timestamps) == WINDOW_SECONDS
    )


@pytest.mark.parametrize(
    "gap_size",
    [5, 10],
)
def test_generator_rejects_gap_crossing(
    tmp_path,
    gap_size,
):
    timestamps = np.arange(1000) * 5
    timestamps[300:] += gap_size

    dataset, metadata = build_dataset(
        tmp_path,
        timestamps.tolist(),
    )

    stats = metadata["sequence_validation"]

    assert stats["temporal_discontinuities"] == 1
    assert stats["discarded_temporal_gaps"] == 60
    assert stats["accepted_sequences"] == 760

    for split in ("train", "validation", "test"):
        rows = dataset.split(split)["sequence_indices"]

        for indices in rows:
            complete = np.append(
                indices,
                indices[-1] + 1,
            )

            assert np.all(
                np.diff(timestamps[complete]) == 5
            )


@pytest.mark.parametrize(
    "invalid_timestamp",
    [float("nan"), float("inf"), float("-inf")],
)
def test_generator_rejects_nonfinite_timestamps(
    tmp_path,
    invalid_timestamp,
):
    timestamps = (np.arange(1000) * 5).tolist()
    timestamps[100] = invalid_timestamp

    with pytest.raises(ValueError, match="finite"):
        build_dataset(tmp_path, timestamps)

    assert not (tmp_path / "dataset.npz").exists()


@pytest.mark.parametrize(
    "invalid_timestamp",
    [495, 490],
)
def test_generator_rejects_nonchronological_timestamps(
    tmp_path,
    invalid_timestamp,
):
    timestamps = (np.arange(1000) * 5).tolist()
    timestamps[100] = invalid_timestamp

    with pytest.raises(
        ValueError,
        match="strictly chronological",
    ):
        build_dataset(tmp_path, timestamps)


def test_generator_rejects_empty_dataset(tmp_path):
    with pytest.raises(
        ValueError,
        match="No graph snapshots",
    ):
        build_dataset(tmp_path, [])


def test_generator_rejects_insufficient_partition(
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="Insufficient graph snapshots",
    ):
        build_dataset(tmp_path, [0, 5])


@pytest.mark.parametrize(
    "start",
    [-1, 640, 700, 941],
)
def test_loader_rejects_invalid_training_indices(
    contiguous_dataset,
    start,
):
    dataset, _ = contiguous_dataset

    dataset.arrays["train__sequence_indices"][0] = (
        np.arange(start, start + SEQUENCE_LENGTH)
    )

    with pytest.raises(ValueError):
        dataset.sequence("train", 0)


def test_loader_rejects_duplicate_indices(
    contiguous_dataset,
):
    dataset, _ = contiguous_dataset

    rows = dataset.arrays["train__sequence_indices"]
    rows[0, 10] = rows[0, 9]

    with pytest.raises(
        ValueError,
        match="consecutive",
    ):
        dataset.sequence("train", 0)


def test_loader_rejects_missing_target(
    contiguous_dataset,
):
    dataset, _ = contiguous_dataset

    dataset.arrays["test__sequence_indices"][0] = (
        np.arange(940, 1000)
    )

    with pytest.raises(
        ValueError,
        match="no available target",
    ):
        dataset.target("test", 0)


def test_loader_rejects_target_timestamp_gap(
    contiguous_dataset,
):
    dataset, _ = contiguous_dataset

    dataset.arrays["snapshot__timestamps"][60] += 5

    with pytest.raises(
        ValueError,
        match="next contiguous window",
    ):
        dataset.target("train", 0)


def test_loader_rejects_unknown_split(
    contiguous_dataset,
):
    dataset, _ = contiguous_dataset

    with pytest.raises(
        ValueError,
        match="Unknown graph dataset split",
    ):
        dataset.sequence("invalid", 0)


@pytest.mark.parametrize("index", [-1, 10000])
def test_loader_rejects_invalid_sequence_index(
    contiguous_dataset,
    index,
):
    dataset, _ = contiguous_dataset

    with pytest.raises(IndexError):
        dataset.sequence("train", index)
