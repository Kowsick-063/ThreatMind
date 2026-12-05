from __future__ import annotations

from dbm import error
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from backend.artifacts import get_artifact_path, require_artifact

SNAPSHOT_FILE = Path("data/processed/graphs/friday_graph_snapshots.jsonl")
SEQUENCE_FILE = Path("data/processed/graphs/friday_graph_sequences.jsonl")
DATASET_FILE = get_artifact_path("data/processed/graphs/graph_sequence_dataset.npz")
METADATA_FILE = get_artifact_path("data/processed/graphs/graph_sequence_dataset_metadata.json")

NODE_FEATURE_NAMES = [
    "packets_sent",
    "packets_received",
    "bytes_sent",
    "bytes_received",
    "flows_in",
    "flows_out",
    "degree",
    "in_degree",
    "out_degree",
    "syn_count",
    "ack_count",
    "rst_count",
    "fin_count",
    "psh_count",
    "unique_destinations",
    "unique_sources",
    "unique_ports",
]
EDGE_FEATURE_NAMES = [
    "protocol",
    "source_port",
    "destination_port",
    "packets",
    "bytes",
    "flow_count",
    "syn_count",
    "ack_count",
    "rst_count",
    "fin_count",
    "psh_count",
]
GRAPH_FEATURE_NAMES = [
    "node_count",
    "edge_count",
    "unique_sources",
    "unique_destinations",
    "total_packets",
    "total_bytes",
    "average_degree",
    "max_degree",
    "average_in_degree",
    "average_out_degree",
]
LABEL_NAMES = ["BENIGN", "Bot", "PortScan", "DDoS"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABEL_NAMES)}
SEQUENCE_LENGTH = 60
WINDOW_SECONDS = 5


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}."
                ) from error


def _numeric(
    value: Any,
    *,
    feature_name: str,
    empty_list_as_zero: bool = False,
) -> float:
    if value is None:
        raise ValueError(f"Graph feature {feature_name!r} cannot be null.")
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            if empty_list_as_zero:
                return 0.0
            raise ValueError(f"Graph feature {feature_name!r} cannot be an empty list.")
        try:
            values = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Graph feature {feature_name!r} must be numeric.") from error
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(
                f"Graph feature {feature_name!r} must contain finite scalar values."
            )
        return float(np.mean(np.sort(values)))
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Graph feature {feature_name!r} must be numeric.") from error
    if not np.isfinite(numeric_value):
        raise ValueError(f"Graph feature {feature_name!r} must be finite.")
    return numeric_value


def _snapshot_arrays(snapshot: dict[str, Any]):
    nodes = sorted(snapshot["nodes"], key=lambda node: str(node["ip"]))
    node_ids = [str(node["ip"]) for node in nodes]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("Graph snapshot contains duplicate node identifiers.")
    node_index = {ip: index for index, ip in enumerate(node_ids)}
    node_values = np.asarray(
        [
            [
                _numeric(node[name], feature_name=f"node.{name}")
                for name in NODE_FEATURE_NAMES
            ]
            for node in nodes
        ],
        dtype=np.float32,
    ).reshape(-1, len(NODE_FEATURE_NAMES))

    edges = sorted(
        snapshot["edges"],
        key=lambda edge: (str(edge["source_ip"]), str(edge["destination_ip"])),
    )
    edge_index = []
    edge_values = []
    for edge in edges:
        source = str(edge["source_ip"])
        destination = str(edge["destination_ip"])
        if source not in node_index or destination not in node_index:
            raise ValueError("Edge endpoint is absent from the snapshot node list.")
        edge_index.append([node_index[source], node_index[destination]])
        edge_values.append([
            _numeric(
                edge[name],
                feature_name=f"edge.{name}",
                empty_list_as_zero=name in {"source_port", "destination_port"},
            )
            for name in EDGE_FEATURE_NAMES
        ])

    return (
        node_ids,
        node_values,
        np.asarray(edge_index, dtype=np.int64).reshape(-1, 2),
        np.asarray(edge_values, dtype=np.float32).reshape(-1, len(EDGE_FEATURE_NAMES)),
    )


def validate_graph_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Validate the graph model's fixed node/edge/graph feature dimensions."""
    try:
        node_features = np.asarray(snapshot["node_features"], dtype=np.float32)
        edge_index_numeric = np.asarray(snapshot["edge_index"], dtype=np.float64)
        if not np.isfinite(edge_index_numeric).all() or np.any(
            edge_index_numeric != np.floor(edge_index_numeric)
        ):
            raise ValueError("Graph edge_index must contain finite integer indices.")
        edge_index = edge_index_numeric.astype(np.int64)
        edge_features = np.asarray(snapshot["edge_features"], dtype=np.float32)
        graph_features = np.asarray(snapshot["graph_features"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Graph model snapshot has missing or non-numeric arrays.") from error

    if node_features.ndim != 2 or node_features.shape[1] != len(NODE_FEATURE_NAMES):
        raise ValueError(
            f"Graph node features must have shape (N, {len(NODE_FEATURE_NAMES)}); "
            f"got {node_features.shape}."
        )
    if edge_features.ndim != 2 or edge_features.shape[1] != len(EDGE_FEATURE_NAMES):
        raise ValueError(
            f"Graph edge features must have shape (E, {len(EDGE_FEATURE_NAMES)}); "
            f"got {edge_features.shape}."
        )
    if edge_index.shape != (len(edge_features), 2):
        raise ValueError(
            f"Graph edge_index must have shape ({len(edge_features)}, 2); "
            f"got {edge_index.shape}."
        )
    if graph_features.shape != (len(GRAPH_FEATURE_NAMES),):
        raise ValueError(
            f"Graph features must have shape ({len(GRAPH_FEATURE_NAMES)},); "
            f"got {graph_features.shape}."
        )
    if not (
        np.isfinite(node_features).all()
        and np.isfinite(edge_features).all()
        and np.isfinite(graph_features).all()
    ):
        raise ValueError("Graph model snapshot contains non-finite features.")
    if (
        np.any(node_features < 0)
        or np.any(edge_features < 0)
        or np.any(graph_features < 0)
    ):
        raise ValueError("Graph model snapshot contains values below its non-negative domains.")
    if edge_index.size and (
        np.any(edge_index < 0) or np.any(edge_index >= len(node_features))
    ):
        raise ValueError("Graph edge_index contains an out-of-range node index.")
    if "timestamp" in snapshot:
        try:
            timestamp = float(snapshot["timestamp"])
        except (TypeError, ValueError) as error:
            raise ValueError("Graph snapshot timestamp must be finite.") from error
        if not np.isfinite(timestamp):
            raise ValueError("Graph snapshot timestamp must be finite.")
    return {
        **snapshot,
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "graph_features": graph_features,
    }


def validate_graph_sequence(sequence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(sequence) != SEQUENCE_LENGTH:
        raise ValueError(
            f"Graph sequence must contain exactly {SEQUENCE_LENGTH} snapshots; "
            f"got {len(sequence)}."
        )
    validated = [validate_graph_snapshot(snapshot) for snapshot in sequence]
    timestamps = np.asarray(
        [float(snapshot["timestamp"]) for snapshot in validated],
        dtype=np.float64,
    )
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) != WINDOW_SECONDS):
        raise ValueError(
            f"Graph sequence timestamps must be contiguous {WINDOW_SECONDS}-second windows."
        )
    return validated


def _snapshot_boundaries() -> tuple[float, float, list[float]]:
    timestamps = [
        float(snapshot["timestamp"])
        for snapshot in _iter_jsonl(SNAPSHOT_FILE)
    ]
    if not timestamps:
        raise ValueError("No graph snapshots were found.")
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Graph snapshots are not strictly chronological.")
    train_index = int(round(len(timestamps) * 0.70))
    validation_index = int(round(len(timestamps) * 0.85))
    return timestamps[train_index], timestamps[validation_index], timestamps


def _split_for_sequence(
    start_timestamp: float,
    end_timestamp: float,
    train_boundary: float,
    validation_boundary: float,
) -> str | None:
    if end_timestamp < train_boundary:
        return "train"
    if start_timestamp >= train_boundary and end_timestamp < validation_boundary:
        return "validation"
    if start_timestamp >= validation_boundary:
        return "test"
    return None


def _empty_split() -> dict[str, list[Any]]:
    return {
        "node_features": [],
        "node_ids": [],
        "node_offsets": [],
        "edge_index": [],
        "edge_features": [],
        "edge_offsets": [],
        "graph_features": [],
        "labels": [],
        "is_attack": [],
        "timestamps": [],
        "start_timestamps": [],
        "end_timestamps": [],
    }


def _append_sequence(target: dict[str, list[Any]], sequence: dict[str, Any]) -> None:
    node_offset = [0]
    edge_offset = [0]
    nodes = []
    node_ids = []
    edges = []
    edge_features = []
    graph_features = []
    labels = []
    is_attack = []
    timestamps = []

    for snapshot in sequence["snapshots"]:
        ids, node_values, edge_index, edge_values = _snapshot_arrays(snapshot)
        nodes.append(node_values)
        node_ids.extend(ids)
        edges.append(edge_index)
        edge_features.append(edge_values)
        node_offset.append(node_offset[-1] + len(ids))
        edge_offset.append(edge_offset[-1] + len(edge_index))
        graph_features.append(
            [
                _numeric(
                    snapshot["graph_features"][name],
                    feature_name=f"graph.{name}",
                )
                for name in GRAPH_FEATURE_NAMES
            ]
        )
        label = snapshot.get("attack_label")
        if label not in LABEL_TO_ID:
            raise ValueError(f"Unknown graph label: {label!r}")
        labels.append(LABEL_TO_ID[label])
        is_attack.append(int(snapshot.get("is_attack", label != "BENIGN")))
        timestamps.append(float(snapshot["timestamp"]))

    target["node_features"].append(np.concatenate(nodes, axis=0))
    target["node_ids"].append(node_ids)
    target["node_offsets"].append(node_offset)
    target["edge_index"].append(
        np.concatenate(edges, axis=0) if edges else np.empty((0, 2), dtype=np.int64)
    )
    target["edge_features"].append(np.concatenate(edge_features, axis=0))
    target["edge_offsets"].append(edge_offset)
    target["graph_features"].append(np.asarray(graph_features, dtype=np.float32))
    target["labels"].append(labels)
    target["is_attack"].append(is_attack)
    target["timestamps"].append(timestamps)
    target["start_timestamps"].append(float(sequence["start_timestamp"]))
    target["end_timestamps"].append(float(sequence["end_timestamp"]))


def _finalize_split(split: dict[str, list[Any]]) -> dict[str, np.ndarray]:
    sequence_count = len(split["labels"])
    return {
        "node_features": np.concatenate(split["node_features"], axis=0).astype(np.float32),
        "node_ids": np.asarray([ip for ids in split["node_ids"] for ip in ids]),
        "node_offsets": np.asarray(split["node_offsets"], dtype=np.int64),
        "edge_index": np.concatenate(split["edge_index"], axis=0).astype(np.int64),
        "edge_features": np.concatenate(split["edge_features"], axis=0).astype(np.float32),
        "edge_offsets": np.asarray(split["edge_offsets"], dtype=np.int64),
        "graph_features": np.concatenate(split["graph_features"], axis=0).astype(np.float32),
        "labels": np.asarray(split["labels"], dtype=np.int64).reshape(sequence_count, SEQUENCE_LENGTH),
        "is_attack": np.asarray(split["is_attack"], dtype=np.int64).reshape(sequence_count, SEQUENCE_LENGTH),
        "timestamps": np.asarray(split["timestamps"], dtype=np.float64).reshape(sequence_count, SEQUENCE_LENGTH),
        "start_timestamps": np.asarray(split["start_timestamps"], dtype=np.float64),
        "end_timestamps": np.asarray(split["end_timestamps"], dtype=np.float64),
    }


class GraphDataset:
    def __init__(self, dataset_file: str | Path = DATASET_FILE):
        self.dataset_file = Path(dataset_file)
        if self.dataset_file.resolve() == DATASET_FILE.resolve():
            require_artifact("graph_sequence_dataset")
        self.archive = np.load(self.dataset_file, allow_pickle=False)
        self.arrays = {key: self.archive[key] for key in self.archive.files}

    def split(self, name: str) -> dict[str, np.ndarray]:
        return {
            key[len(name) + 2:]: self.arrays[key]
            for key in self.arrays
            if key.startswith(f"{name}__")
        }

    def __len__(self) -> int:
        return int(self.arrays["sequence_count"].item())

    def snapshot(self, index: int) -> dict[str, np.ndarray | float | int]:
        node_start, node_end = self.arrays["snapshot__node_offsets"][index:index + 2]
        edge_start, edge_end = self.arrays["snapshot__edge_offsets"][index:index + 2]
        result = {
            "node_features": self.arrays["snapshot__node_features"][node_start:node_end],
            "edge_index": self.arrays["snapshot__edge_index"][edge_start:edge_end],
            "edge_features": self.arrays["snapshot__edge_features"][edge_start:edge_end],
            "graph_features": self.arrays["snapshot__graph_features"][index],
            "label": int(self.arrays["snapshot__labels"][index]),
            "is_attack": int(self.arrays["snapshot__is_attack"][index]),
            "timestamp": float(self.arrays["snapshot__timestamps"][index]),
        }
        return validate_graph_snapshot(result)

    def _validated_sequence_indices(
        self,
        split: str,
        index: int,
    ) -> np.ndarray:
        if split not in {"train", "validation", "test"}:
            raise ValueError(
                f"Unknown graph dataset split: {split!r}."
            )

        rows = self.arrays[f"{split}__sequence_indices"]

        if not isinstance(index, (int, np.integer)):
            raise ValueError(
                "Graph sequence index must be an integer."
            )

        if index < 0 or index >= len(rows):
            raise IndexError(
                f"Graph sequence index {index} is out of range "
                f"for split {split!r}."
            )

        indices = np.asarray(rows[index])

        if indices.shape != (SEQUENCE_LENGTH,):
            raise ValueError(
                f"Graph sequence must contain exactly "
                f"{SEQUENCE_LENGTH} snapshot indices."
            )

        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(
                "Graph snapshot indices must be integers."
            )

        snapshot_count = len(
            self.arrays["snapshot__timestamps"]
        )

        if np.any(indices < 0) or np.any(
            indices >= snapshot_count
        ):
            raise ValueError(
                "Graph sequence contains out-of-range "
                "snapshot indices."
            )

        indices = indices.astype(np.int64)

        if np.any(np.diff(indices) != 1):
            raise ValueError(
                "Graph sequence indices must be consecutive."
            )

        train_boundary = int(
            round(snapshot_count * 0.70)
        )

        validation_boundary = int(
            round(snapshot_count * 0.85)
        )

        if not (
            0 < train_boundary
            < validation_boundary
            < snapshot_count
        ):
            raise ValueError(
                "Invalid chronological partition boundaries."
            )

        partition_bounds = {
            "train": (0, train_boundary),
            "validation": (
                train_boundary,
                validation_boundary,
            ),
            "test": (
                validation_boundary,
                snapshot_count,
            ),
        }

        lower_bound, upper_bound = partition_bounds[split]

        start_index = int(indices[0])
        target_index = int(indices[-1]) + 1

        if target_index >= snapshot_count:
            raise ValueError(
                "Graph sequence has no available target snapshot."
            )

        if (
            start_index < lower_bound
            or target_index >= upper_bound
        ):
            raise ValueError(
                f"Graph sequence or target crosses "
                f"the chronological boundary of split {split!r}."
            )

        return indices

    def sequence(
        self,
        split: str,
        index: int,
    ) -> list[dict[str, np.ndarray | float | int]]:
        indices = self._validated_sequence_indices(
            split, index
        )

        return validate_graph_sequence(
            [
                self.snapshot(int(snapshot_index))
                for snapshot_index in indices
            ]
        )

    def target(
        self,
        split: str,
        index: int,
    ) -> dict[str, np.ndarray | float | int]:
        indices = self._validated_sequence_indices(
            split, index
        )

        target_index = int(indices[-1]) + 1

        snapshot_count = len(
            self.arrays["snapshot__timestamps"]
        )

        if target_index >= snapshot_count:
            raise ValueError(
                "Graph sequence has no available target snapshot."
            )

        sequence = self.sequence(split, index)
        target = self.snapshot(target_index)

        if (
            float(target["timestamp"])
            - float(sequence[-1]["timestamp"])
            != WINDOW_SECONDS
        ):
            raise ValueError(
                "Graph sequence target is not "
                "the next contiguous window."
            )

        return target



def prepare_graph_dataset(
    sequence_file: str | Path = SEQUENCE_FILE,
    snapshot_file: str | Path = SNAPSHOT_FILE,
    output_file: str | Path = DATASET_FILE,
    metadata_file: str | Path = METADATA_FILE,
) -> dict[str, Any]:

    sequence_path = Path(sequence_file)
    snapshot_path = Path(snapshot_file)
    output_path = Path(output_file)
    metadata_path = Path(metadata_file)

    # -------------------------------------------------
    # 1. Stream and validate graph snapshots
    # -------------------------------------------------

    timestamp_values = []

    node_values = []
    node_ids = []
    node_offsets = [0]

    edge_indices = []
    edge_values = []
    edge_offsets = [0]

    graph_values = []
    labels = []
    is_attack = []

    for snapshot_index, snapshot in enumerate(
        _iter_jsonl(snapshot_path)
    ):

        try:
            timestamp = float(snapshot["timestamp"])

        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ) as error:
            raise ValueError(
                "Graph snapshot timestamps must be "
                "numeric and present."
            ) from error

        if not np.isfinite(timestamp):
            raise ValueError(
                "Graph snapshot timestamps must be finite."
            )

        if (
            timestamp_values
            and timestamp <= timestamp_values[-1]
        ):
            raise ValueError(
                "Graph snapshots are not strictly chronological."
            )

        try:
            ids, values, edge_index, values_edge = (
                _snapshot_arrays(snapshot)
            )

            label = snapshot.get("attack_label")

            if label not in LABEL_TO_ID:
                raise ValueError(
                    f"Unknown graph label: {label!r}"
                )

            graph_vector = np.asarray(
                [
                    _numeric(
                        snapshot["graph_features"][name],
                        feature_name=f"graph.{name}",
                    )
                    for name in GRAPH_FEATURE_NAMES
                ],
                dtype=np.float32,
            )

            validate_graph_snapshot({
                "timestamp": timestamp,
                "node_features": values,
                "edge_index": edge_index,
                "edge_features": values_edge,
                "graph_features": graph_vector,
            })

            attack_flag = int(
                snapshot.get(
                    "is_attack",
                    label != "BENIGN",
                )
            )

            if attack_flag != int(label != "BENIGN"):
                raise ValueError(
                    "Graph attack flag does not match its label."
                )

            timestamp_values.append(timestamp)

            node_values.append(values)
            node_ids.extend(ids)

            node_offsets.append(
                node_offsets[-1] + len(ids)
            )

            edge_indices.append(edge_index)
            edge_values.append(values_edge)

            edge_offsets.append(
                edge_offsets[-1] + len(edge_index)
            )

            graph_values.append(graph_vector)
            labels.append(LABEL_TO_ID[label])
            is_attack.append(attack_flag)

        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ) as error:
            raise ValueError(
                f"Invalid graph snapshot at index "
                f"{snapshot_index}: {error}"
            ) from error

    snapshot_count = len(timestamp_values)

    if snapshot_count == 0:
        raise ValueError(
            "No graph snapshots were found."
        )

    timestamps = np.asarray(
        timestamp_values,
        dtype=np.float64,
    )

    # -------------------------------------------------
    # 2. Chronological partition boundaries
    # -------------------------------------------------

    train_boundary_index = int(
        round(snapshot_count * 0.70)
    )

    validation_boundary_index = int(
        round(snapshot_count * 0.85)
    )

    if not (
        0 < train_boundary_index
        < validation_boundary_index
        < snapshot_count
    ):
        raise ValueError(
            "Insufficient graph snapshots for "
            "chronological partitioning."
        )

    # -------------------------------------------------
    # 3. Identify contiguous temporal blocks
    # -------------------------------------------------

    timestamp_differences = np.diff(timestamps)

    boundaries = [
        int(index)
        for index in (
            np.flatnonzero(
                timestamp_differences != WINDOW_SECONDS
            ) + 1
        )
    ]

    block_ends = boundaries + [snapshot_count]

    total_candidate_sequences = max(
        0,
        snapshot_count - SEQUENCE_LENGTH,
    )

    contiguous_candidate_sequences = sum(
        max(
            0,
            end - start - SEQUENCE_LENGTH,
        )
        for start, end in zip(
            [0] + boundaries,
            block_ends,
        )
    )

    discarded_temporal_gaps = (
        total_candidate_sequences
        - contiguous_candidate_sequences
    )

    # -------------------------------------------------
    # 4. Generate history-target pairs
    # -------------------------------------------------

    sequence_indices = {
        "train": [],
        "validation": [],
        "test": [],
    }

    discarded_cross_boundary = 0
    block_start = 0

    for block_end in block_ends:

        for start in range(
            block_start,
            block_end - SEQUENCE_LENGTH,
        ):

            end = start + SEQUENCE_LENGTH

            if end < train_boundary_index:
                split = "train"

            elif (
                start >= train_boundary_index
                and end < validation_boundary_index
            ):
                split = "validation"

            elif (
                start >= validation_boundary_index
                and end < snapshot_count
            ):
                split = "test"

            else:
                discarded_cross_boundary += 1
                continue

            sequence_indices[split].append(
                np.arange(
                    start,
                    end,
                    dtype=np.int64,
                )
            )

        block_start = block_end

    finalized = {
        name: np.asarray(
            values,
            dtype=np.int64,
        ).reshape(-1, SEQUENCE_LENGTH)
        for name, values in sequence_indices.items()
    }

    accepted_sequences = sum(
        len(values)
        for values in finalized.values()
    )

    # -------------------------------------------------
    # 5. Verify sequence accounting
    # -------------------------------------------------

    if total_candidate_sequences != (
        accepted_sequences
        + discarded_temporal_gaps
        + discarded_cross_boundary
    ):
        raise ValueError(
            "Graph sequence accounting mismatch."
        )

    partition_bounds = {
        "train": (
            0,
            train_boundary_index,
        ),
        "validation": (
            train_boundary_index,
            validation_boundary_index,
        ),
        "test": (
            validation_boundary_index,
            snapshot_count,
        ),
    }

    for split_name, rows in finalized.items():

        lower_bound, upper_bound = (
            partition_bounds[split_name]
        )

        for indices in rows:

            target_index = int(indices[-1]) + 1

            if (
                indices[0] < lower_bound
                or target_index >= upper_bound
            ):
                raise ValueError(
                    f"Generated sequence crosses "
                    f"partition {split_name!r}."
                )

            complete_indices = np.append(
                indices,
                target_index,
            )

            complete_timestamps = timestamps[
                complete_indices
            ]

            if np.any(
                np.diff(complete_timestamps)
                != WINDOW_SECONDS
            ):
                raise ValueError(
                    f"Invalid generated sequence in "
                    f"split {split_name!r}."
                )

    # -------------------------------------------------
    # 6. Construct compact archive arrays
    # -------------------------------------------------

    arrays = {
        "sequence_count": np.asarray(
            accepted_sequences,
            dtype=np.int64,
        ),

        "snapshot__node_features": np.concatenate(
            node_values,
            axis=0,
        ).astype(np.float32, copy=False),

        "snapshot__node_ids": np.asarray(
            node_ids,
            dtype=str,
        ),

        "snapshot__node_offsets": np.asarray(
            node_offsets,
            dtype=np.int64,
        ),

        "snapshot__edge_index": np.concatenate(
            edge_indices,
            axis=0,
        ).astype(np.int64, copy=False),

        "snapshot__edge_features": np.concatenate(
            edge_values,
            axis=0,
        ).astype(np.float32, copy=False),

        "snapshot__edge_offsets": np.asarray(
            edge_offsets,
            dtype=np.int64,
        ),

        "snapshot__graph_features": np.asarray(
            graph_values,
            dtype=np.float32,
        ),

        "snapshot__labels": np.asarray(
            labels,
            dtype=np.int64,
        ),

        "snapshot__is_attack": np.asarray(
            is_attack,
            dtype=np.int64,
        ),

        "snapshot__timestamps": timestamps,
    }

    for name, values in finalized.items():
        arrays[f"{name}__sequence_indices"] = values

    # Release intermediate collections.
    del node_values
    del node_ids
    del edge_indices
    del edge_values
    del graph_values
    del timestamp_values
    del sequence_indices

    # -------------------------------------------------
    # 7. Construct metadata
    # -------------------------------------------------

    metadata = {
        "source_sequence_file": str(sequence_path),
        "source_sequence_file_used": False,

        "source_snapshot_file": str(snapshot_path),
        "source_snapshot_file_used": True,

        "output_file": str(output_path),

        "sequence_length": SEQUENCE_LENGTH,
        "window_seconds": WINDOW_SECONDS,

        "node_feature_names": NODE_FEATURE_NAMES,
        "edge_feature_names": EDGE_FEATURE_NAMES,
        "graph_feature_names": GRAPH_FEATURE_NAMES,

        "label_names": LABEL_NAMES,
        "label_encoding": LABEL_TO_ID,

        "representation": {
            "snapshots": (
                "each graph snapshot stored once "
                "in chronological order"
            ),

            "sequence_indices": (
                "fixed [sequence, 60] indices "
                "into snapshot arrays"
            ),

            "node_features": (
                "flattened snapshot arrays "
                "with node_offsets[snapshot+1]"
            ),

            "node_ids": (
                "flattened in the same order "
                "as snapshot node_features"
            ),

            "edge_index": (
                "directed (E, 2) rows; each row is "
                "[source_node_index, destination_node_index] "
                "and aligns with the edge_features row "
                "at the same index"
            ),

            "edge_features": (
                "flattened snapshot arrays "
                "with edge_offsets[snapshot+1]"
            ),

            "variable_graph_sizes": (
                "ragged flattened snapshot arrays; "
                "no padding"
            ),

            "multi_value_edge_attributes": (
                "numeric mean of sorted values; "
                "empty source/destination port lists "
                "encode a non-applicable port as 0; "
                "missing and null features are rejected"
            ),
        },

        "preprocessing": {
            "normalization": "none",
            "scaler_fit": "none",
            "feature_order_preserved": True,
            "snapshot_loading": "streaming_jsonl",
        },

        "chronological_split": {
            "method": (
                "Chronological 70/15/15 snapshot partitions "
                "with overlapping sliding histories within "
                "each partition and no cross-partition "
                "history or target."
            ),

            "train_boundary_timestamp": float(
                timestamps[train_boundary_index]
            ),

            "validation_boundary_timestamp": float(
                timestamps[validation_boundary_index]
            ),

            "train_sequences": len(
                finalized["train"]
            ),

            "validation_sequences": len(
                finalized["validation"]
            ),

            "test_sequences": len(
                finalized["test"]
            ),

            "discarded_cross_boundary": (
                discarded_cross_boundary
            ),
        },

        "source_snapshot_count": snapshot_count,

        "sequence_validation": {
            "total_candidates": (
                total_candidate_sequences
            ),

            "accepted_sequences": accepted_sequences,

            "discarded_temporal_gaps": (
                discarded_temporal_gaps
            ),

            "discarded_cross_boundary": (
                discarded_cross_boundary
            ),

            "temporal_discontinuities": len(
                boundaries
            ),

            "contiguous_blocks": len(block_ends),

            "history_and_target_validated": True,
            "sequence_accounting_verified": True,
        },

        "invalid_sequences": 0,
    }

    # -------------------------------------------------
    # 8. Write dataset and metadata
    # -------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        **arrays,
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    return metadata
