import joblib
import numpy as np
import torch

from backend.artifacts import (
    ArtifactCompatibilityError,
    get_artifact_path,
    require_artifact,
    require_feature_count,
)
from models.world_model.create_sequences import FEATURES, SEQUENCE_LENGTH
from models.world_model.delta_lstm import DeltaLSTMWorldModel
from models.world_model.feature_schema import (
    project_forecast_state,
    validate_state_values,
)


MODEL_FILE = get_artifact_path("models/world_model/delta_lstm_world_model.pt")
STATE_SCALER_FILE = get_artifact_path("models/world_model/world_model_scaler.joblib")
DELTA_SCALER_FILE = get_artifact_path("models/world_model/delta_world_model_scaler.joblib")
HORIZON = 12


def load_model():
    require_artifact("delta_lstm_world_model")
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=True,
    )
    expected = {
        "input_size": len(FEATURES),
        "hidden_size": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "sequence_length": SEQUENCE_LENGTH,
        "target": "delta_state",
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ArtifactCompatibilityError(
                f"Artifact 'delta_lstm_world_model' has incompatible {key}: "
                f"expected {value!r}, found {checkpoint.get(key)!r}."
            )
    if checkpoint.get("feature_names") != FEATURES:
        raise ArtifactCompatibilityError(
            "Artifact 'delta_lstm_world_model' feature order does not match "
            "the canonical state schema."
        )
    require_feature_count(
        "delta_lstm_world_model",
        checkpoint.get("input_size"),
        len(FEATURES),
    )
    model = DeltaLSTMWorldModel(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def recursive_delta_rollout(
    initial_sequences: np.ndarray,
    horizon: int = HORIZON,
    model=None,
    state_scaler=None,
    delta_scaler=None,
    return_adjustments: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[tuple[str, ...]]]:
    if horizon < 1 or horizon > HORIZON:
        raise ValueError(f"horizon must be between 1 and {HORIZON}.")

    sequence = np.asarray(initial_sequences, dtype=np.float32)
    if sequence.ndim == 2:
        sequence = sequence[None, ...]
    expected = (sequence.shape[0], SEQUENCE_LENGTH, len(FEATURES))
    if sequence.shape != expected:
        raise ValueError(
            f"Expected sequences with shape (N, {SEQUENCE_LENGTH}, "
            f"{len(FEATURES)}), got {sequence.shape}."
        )
    sequence = validate_state_values(
        sequence,
        context="delta rollout input history",
    ).astype(np.float32)

    if model is None:
        model = load_model()
    if state_scaler is None:
        require_artifact("world_model_scaler")
        state_scaler = joblib.load(STATE_SCALER_FILE)
    if delta_scaler is None:
        require_artifact("delta_world_model_scaler")
        delta_scaler = joblib.load(DELTA_SCALER_FILE)
    require_feature_count(
        "world_model_scaler",
        getattr(state_scaler, "n_features_in_", None),
        len(FEATURES),
    )
    require_feature_count(
        "delta_world_model_scaler",
        getattr(delta_scaler, "n_features_in_", None),
        len(FEATURES),
    )

    current_sequence = sequence.copy()
    predictions = []
    adjustments_by_horizon: list[tuple[str, ...]] = []

    with torch.no_grad():
        for _ in range(horizon):
            shape = current_sequence.shape
            scaled_history = state_scaler.transform(
                current_sequence.reshape(-1, shape[-1])
            ).reshape(shape).astype(np.float32)
            scaled_delta = model(torch.from_numpy(scaled_history)).numpy()
            if scaled_delta.shape != (shape[0], len(FEATURES)) or not np.isfinite(scaled_delta).all():
                raise ValueError("Delta model produced an invalid scaled state delta.")
            delta = delta_scaler.inverse_transform(scaled_delta).astype(np.float32)
            if delta.shape != (shape[0], len(FEATURES)) or not np.isfinite(delta).all():
                raise ValueError("Delta scaler produced an invalid raw state delta.")
            next_state, adjustments = project_forecast_state(
                current_sequence[:, -1, :] + delta
            )
            next_state = next_state.astype(np.float32)
            predictions.append(next_state)
            adjustments_by_horizon.append(adjustments)
            current_sequence = np.concatenate(
                [current_sequence[:, 1:, :], next_state[:, None, :]],
                axis=1,
            )

    result = np.stack(predictions, axis=1)
    if not np.isfinite(result).all():
        raise FloatingPointError("Delta rollout produced non-finite states.")
    if return_adjustments:
        return result, adjustments_by_horizon
    return result


__all__ = ["HORIZON", "load_model", "recursive_delta_rollout"]