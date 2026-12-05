import numpy as np
import pandas as pd

from backend.artifacts import get_artifact_path
from models.world_model.feature_schema import (
    FEATURE_NAMES,
    SEQUENCE_LENGTH,
    WINDOW_SECONDS,
    validate_state_values,
    validate_timestamps,
)

INPUT_FILE = get_artifact_path("data/processed/threatmind_friday_labeled_states.csv")
SEQUENCE_FILE = get_artifact_path("data/processed/lstm_world_model_sequences.npz")
FEATURES = list(FEATURE_NAMES)


def load_states() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)
    required_columns = ["timestamp", *FEATURES]
    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    timestamps = validate_timestamps(
        pd.to_numeric(data["timestamp"], errors="raise").to_numpy(dtype=np.float64),
        context="historical state timestamps",
    )
    data = data.reset_index(drop=True)
    data["timestamp"] = timestamps
    data[FEATURES] = data[FEATURES].apply(
        pd.to_numeric,
        errors="raise",
    )

    if data[FEATURES].isna().any().any():
        raise ValueError("State features contain missing values.")
    validate_state_values(
        data[FEATURES].to_numpy(dtype=np.float64),
        context="historical network states",
    )

    return data


def build_sequences(
    data: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build X(t-59:t), Y(t+1) only inside contiguous five-second runs."""

    values = validate_state_values(
        data[FEATURES].to_numpy(dtype=np.float32),
        context="sequence-builder network states",
    ).astype(np.float32)
    timestamps = validate_timestamps(
        data["timestamp"].to_numpy(dtype=np.float64),
        context="sequence-builder timestamps",
    )
    transitions = np.diff(timestamps)

    sequence_values = []
    target_values = []
    current_timestamps = []
    target_timestamps = []
    excluded_transitions = int(
        np.count_nonzero(transitions != WINDOW_SECONDS)
    )

    block_start = 0
    block_boundaries = np.flatnonzero(
        transitions != WINDOW_SECONDS
    ) + 1
    block_ends = np.append(block_boundaries, len(data))

    for block_end in block_ends:
        block_length = block_end - block_start
        minimum_length = SEQUENCE_LENGTH + 1

        if block_length >= minimum_length:
            last_start = block_end - minimum_length + 1
            for start in range(block_start, last_start):
                current_index = start + SEQUENCE_LENGTH - 1
                target_index = current_index + 1
                sequence_values.append(
                    values[start:current_index + 1]
                )
                target_values.append(values[target_index])
                current_timestamps.append(
                    timestamps[current_index]
                )
                target_timestamps.append(
                    timestamps[target_index]
                )

        block_start = block_end

    if not sequence_values:
        raise ValueError("No valid sequences were created.")

    return (
        np.asarray(sequence_values, dtype=np.float32),
        np.asarray(target_values, dtype=np.float32),
        np.asarray(current_timestamps, dtype=np.float64),
        np.asarray(target_timestamps, dtype=np.float64),
        excluded_transitions,
    )


def main() -> None:
    data = load_states()
    sequences = build_sequences(data)
    X, y, current_timestamps, target_timestamps, excluded = sequences

    SEQUENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SEQUENCE_FILE,
        X=X,
        y=y,
        current_timestamps=current_timestamps,
        target_timestamps=target_timestamps,
    )

    print("ThreatMind LSTM Sequence Dataset")
    print("=================================")
    print(f"Original states: {len(data):,}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Number of input features: {len(FEATURES)}")
    print(f"Valid sequences: {len(X):,}")
    print(f"Excluded temporal transitions: {excluded:,}")
    print(f"Saved to: {SEQUENCE_FILE}")


if __name__ == "__main__":
    main()
