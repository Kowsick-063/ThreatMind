from __future__ import annotations

import math
from typing import Any
from models.world_model.probability_utils import (
    safe_logit,
    validate_probabilities,
    validate_probability_distribution,
)

import joblib
import numpy as np
import pandas as pd
import torch

from backend.artifacts import (
    get_artifact_path,
    require_artifact,
    require_feature_count,
)
from counterfactual.interventions import InterventionSpec, build_intervention
from counterfactual.scoring import score_risk
from counterfactual.state_transformer import apply_intervention
from models.world_model.attack_category_estimation import AttackCategoryEstimator
from models.world_model.attack_probability_model import AttackProbabilityModel
from models.world_model.create_sequences import (
    FEATURES,
    INPUT_FILE,
    SEQUENCE_LENGTH,
)
from models.world_model.feature_schema import (
    feature_vector_from_mapping,
    project_forecast_state,
    validate_state_sequence,
    validate_state_values,
)
from models.world_model.rollout import load_model


_CALIBRATOR_DIR = get_artifact_path("models/world_model/calibrators")
_APM_PATH = get_artifact_path("models/world_model/attack_probability_model.joblib")
_ACE_PATH = get_artifact_path("models/world_model/attack_category_estimation.joblib")
_SCALER_PATH = get_artifact_path("models/world_model/world_model_scaler.joblib")
_HISTORICAL_STATES_PATH = INPUT_FILE

# ---------------------------------------------------------------------------
# Module-level artifact cache — loaded once per process, reused across calls.
# ---------------------------------------------------------------------------
_probability_model: AttackProbabilityModel | None = None
_category_estimator: AttackCategoryEstimator | None = None
_calibrators: dict[int, Any] | None = None


def _load_annotation_models() -> tuple[AttackProbabilityModel, AttackCategoryEstimator, dict]:
    """Load and cache AttackProbabilityModel, AttackCategoryEstimator, and all
    12 horizon-specific Platt calibrators.

    Both the probability model and the category estimator were trained on
    StandardScaler-normalized features.  Pass the raw LSTM output (scaled
    space) directly — do NOT inverse-transform before calling these models.

    Raises FileNotFoundError with a clear message if any artifact is missing.
    """
    global _probability_model, _category_estimator, _calibrators
    if (
        _probability_model is not None
        and _category_estimator is not None
        and _calibrators is not None
    ):
        return _probability_model, _category_estimator, _calibrators

    require_artifact("attack_probability_model")
    require_artifact("attack_category_estimator")
    probability_model = AttackProbabilityModel.load(_APM_PATH)
    category_estimator = AttackCategoryEstimator.load(_ACE_PATH)

    calibrators = {}
    for horizon in range(1, 13):
        path = _CALIBRATOR_DIR / f"horizon_{horizon:02d}.joblib"
        require_artifact(f"attack_probability_calibrator_h{horizon:02d}")
        calibrators[horizon] = joblib.load(path)

    require_feature_count(
        "attack_probability_model",
        getattr(getattr(probability_model, "model", None), "n_features_in_", None),
        len(FEATURES),
    )
    centroids = getattr(category_estimator, "centroids_", None)
    category_feature_count = (
        centroids.shape[1]
        if isinstance(centroids, np.ndarray) and centroids.ndim == 2
        else None
    )
    require_feature_count(
        "attack_category_estimator",
        category_feature_count,
        len(FEATURES),
    )
    for horizon, calibrator in calibrators.items():
        require_feature_count(
            f"attack_probability_calibrator_h{horizon:02d}",
            getattr(calibrator, "n_features_in_", None),
            1,
        )

    _probability_model = probability_model
    _category_estimator = category_estimator
    _calibrators = calibrators
    return _probability_model, _category_estimator, _calibrators


# ---------------------------------------------------------------------------
# State coercion helpers
# ---------------------------------------------------------------------------

def _coerce_state_dict(state: dict[str, Any] | np.ndarray | list[Any]) -> dict[str, float]:
    if isinstance(state, dict):
        values = feature_vector_from_mapping(state, context="counterfactual state")
        return {feature: float(values[index]) for index, feature in enumerate(FEATURES)}
    if isinstance(state, np.ndarray):
        values = validate_state_values(state, context="counterfactual state")
        if values.shape != (len(FEATURES),):
            raise ValueError(
                f"Counterfactual state array must have shape ({len(FEATURES)},); "
                f"got {values.shape}."
            )
        return {feature: float(values[index]) for index, feature in enumerate(FEATURES)}
    if isinstance(state, list) and state and isinstance(state[0], dict):
        return _coerce_state_dict(state[-1])
    raise TypeError(f"Unsupported state format: {type(state)!r}")


def _coerce_sequence(sequence: np.ndarray | list[Any] | Any) -> np.ndarray:
    if isinstance(sequence, np.ndarray):
        array = sequence.astype(np.float32)
    elif isinstance(sequence, list):
        if not sequence:
            raise ValueError("Sequence cannot be empty.")
        if isinstance(sequence[0], dict):
            arr = [
                feature_vector_from_mapping(
                    item,
                    context=f"counterfactual history row {index}",
                )
                for index, item in enumerate(sequence)
            ]
            array = np.asarray(arr, dtype=np.float32)
        else:
            array = np.asarray(sequence, dtype=np.float32)
    else:
        raise TypeError(f"Unsupported sequence type: {type(sequence)!r}")
    return validate_state_sequence(
        array,
        context="counterfactual history",
    ).astype(np.float32)


def _state_to_array(state: dict[str, Any]) -> np.ndarray:
    return feature_vector_from_mapping(
        state,
        context="counterfactual state",
    ).astype(np.float32)


def _get_sequence_from_db(
    requested_timestamp: float,
    sequence_length: int,
) -> np.ndarray | None:
    """Query PostgreSQL network_states for a contiguous sequence ending at requested_timestamp."""
    from datetime import datetime, timezone

    from backend.database import SessionLocal
    from backend.models import NetworkState

    target_dt = datetime.fromtimestamp(requested_timestamp, tz=timezone.utc).replace(tzinfo=None)
    db = SessionLocal()
    try:
        rows = (
            db.query(NetworkState)
            .filter(NetworkState.timestamp <= target_dt)
            .order_by(NetworkState.timestamp.desc(), NetworkState.id.desc())
            .limit(sequence_length)
            .all()
        )
    finally:
        db.close()

    if len(rows) < sequence_length:
        return None
    ordered = list(reversed(rows))
    last_ts = ordered[-1].timestamp.replace(tzinfo=timezone.utc).timestamp()
    if abs(last_ts - requested_timestamp) > 1.0:
        return None

    ts_arr = np.asarray(
        [row.timestamp.replace(tzinfo=timezone.utc).timestamp() for row in ordered],
        dtype=np.float64,
    )
    values = np.asarray(
        [
            feature_vector_from_mapping(
                row.state_features or {},
                context=f"database network state at {row.timestamp}",
            )
            for row in ordered
        ],
        dtype=np.float32,
    )
    return validate_state_sequence(
        values,
        context="database network state history",
        expected_length=sequence_length,
        timestamps=ts_arr,
    ).astype(np.float32)


def get_historical_sequence(
    current_timestamp: float | int | str | None,
    sequence_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Return contiguous raw feature history ending at ``current_timestamp``.

    Checks the live ingestion buffer first, then the historical CSV dataset,
    and finally PostgreSQL ``network_states`` for persisted live windows.
    A missing timestamp or any non-five-second interval in the requested history
    raises an explicit error instead of bridging a gap.
    """
    if current_timestamp is None:
        raise ValueError(
            "current_timestamp is required to retrieve historical state history."
        )
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")

    try:
        requested_timestamp = float(current_timestamp)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid current_timestamp: {current_timestamp!r}."
        ) from error

    # 1. Live ingestion buffer (O(1) lookup for real-time windows)
    from preprocessing.ingestion.live_stream import live_stream_manager

    live_seq = live_stream_manager.get_sequence(
        requested_timestamp,
        sequence_length=sequence_length,
    )
    if live_seq is not None:
        return live_seq

    # 2. Historical CSV dataset (CIC-IDS2017)
    if not _HISTORICAL_STATES_PATH.exists():
        db_seq = _get_sequence_from_db(requested_timestamp, sequence_length)
        if db_seq is not None:
            return db_seq
        raise FileNotFoundError(
            f"Historical state dataset not found: {_HISTORICAL_STATES_PATH}."
        )

    require_artifact("historical_labeled_states")
    data = pd.read_csv(_HISTORICAL_STATES_PATH)
    required_columns = ["timestamp", *FEATURES]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Historical state dataset is missing columns: {missing_columns}"
        )

    timestamps = pd.to_numeric(data["timestamp"], errors="raise").to_numpy(
        dtype=np.float64
    )
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Historical state timestamps contain non-finite values.")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Historical state timestamps must be strictly increasing.")

    matching_indices = np.flatnonzero(timestamps == requested_timestamp)
    if len(matching_indices) == 0:
        db_seq = _get_sequence_from_db(requested_timestamp, sequence_length)
        if db_seq is not None:
            return db_seq
        raise ValueError(
            f"No historical state exists at current_timestamp={requested_timestamp}."
        )

    end_index = int(matching_indices[0])
    start_index = end_index - sequence_length + 1
    if start_index < 0:
        raise ValueError(
            "Contiguous historical sequence unavailable: "
            f"current_timestamp={requested_timestamp} has only "
            f"{end_index + 1} available states, requires {sequence_length}."
        )

    selected_timestamps = timestamps[start_index:end_index + 1]
    gaps = np.diff(selected_timestamps)
    invalid_gap = np.flatnonzero(gaps != 5.0)
    if len(invalid_gap) > 0:
        gap_index = int(invalid_gap[0])
        raise ValueError(
            "Contiguous historical sequence unavailable: temporal gap "
            f"between {selected_timestamps[gap_index]} and "
            f"{selected_timestamps[gap_index + 1]} is "
            f"{gaps[gap_index]} seconds; expected 5.0 seconds."
        )

    values = data.loc[start_index:end_index, FEATURES].apply(
        pd.to_numeric,
        errors="raise",
    ).to_numpy(dtype=np.float32)
    return validate_state_sequence(
        values,
        context="historical state history",
        expected_length=sequence_length,
        timestamps=selected_timestamps,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# LSTM step — returns raw scaled-space output (26-dim)
# ---------------------------------------------------------------------------

def _predict_next(model, sequence: np.ndarray, scaler) -> np.ndarray:
    """Scale *sequence*, feed to LSTM, return raw scaled output (26-dim).

    The returned array is in StandardScaler-normalized space.  It is passed
    directly to AttackProbabilityModel and AttackCategoryEstimator, which
    were both trained on scaled features.
    """
    sequence = validate_state_sequence(
        sequence,
        context="world-model input history",
    ).astype(np.float32)
    transformed = (
        scaler.transform(sequence.reshape(-1, sequence.shape[-1]))
        .reshape(sequence.shape)
        .astype(np.float32)
    )
    tensor = torch.from_numpy(
        transformed.reshape(1, -1, len(FEATURES)).astype(np.float32)
    )
    with torch.no_grad():
        prediction = model(tensor)
    output = np.asarray(prediction.numpy()[0], dtype=np.float32)
    if output.shape != (len(FEATURES),) or not np.isfinite(output).all():
        raise ValueError("World model produced an invalid scaled state.")
    return output


# ---------------------------------------------------------------------------
# ML annotation — replaces the old heuristic _derive_attack_probability
# ---------------------------------------------------------------------------

def _annotate_point(
    point: dict[str, Any],
    scaled_state: np.ndarray,
    horizon: int,
    probability_model: AttackProbabilityModel,
    calibrators: dict,
    category_estimator: AttackCategoryEstimator,
) -> dict[str, Any]:
    """Annotate one trajectory point using the full trained ML pipeline.

    Parameters
    ----------
    point:
        Mutable trajectory dict.  Must already contain ``state`` and
        ``horizon``.  This function populates ``attack_probability``,
        ``attack_category``, ``category_confidence``, and ``risk``.
    scaled_state:
        26-dim float32 array in StandardScaler-normalized space (raw LSTM
        output).  Passed directly to AttackProbabilityModel and
        AttackCategoryEstimator — both were trained on scaled features.
    horizon:
        1-indexed rollout step (1..12).  Selects the correct Platt calibrator.
    """
    scaled_values = validate_state_values(
        scaled_state,
        context="counterfactual classifier input",
        enforce_domains=False,
    )
    if scaled_values.shape != (len(FEATURES),):
        raise ValueError(
            f"Counterfactual classifier input must have shape ({len(FEATURES)},); "
            f"got {scaled_values.shape}."
        )
    row = scaled_values.reshape(1, -1)

        # 1. Validate raw binary attack probability.
    raw_output = validate_probabilities(
        probability_model.predict_probability(row),
        context="Raw attack probability",
    )

    if raw_output.shape != (1,):
        raise ValueError(
            "Raw attack probability must have shape (1,)."
        )

    raw_prob = float(raw_output[0])

    # 2. Horizon-specific Platt calibration.
    if horizon not in calibrators:
        raise ValueError(
            f"Missing calibrator for horizon {horizon}."
        )

    logit_val = float(safe_logit(raw_prob))

    calibrated_output = (
        validate_probability_distribution(
            calibrators[horizon].predict_proba(
                np.array([[logit_val]])
            ),
            expected_shape=(1, 2),
            context="Calibrated attack probability",
        )
    )

    calibrated_prob = float(
        calibrated_output[0, 1]
    )

    # 3. Validate attack category.
    category_output = np.asarray(
        category_estimator.predict(row)
    )

    if category_output.shape != (1,):
        raise ValueError(
            "Attack category must have shape (1,)."
        )

    category = str(category_output[0])

    if category not in {"BENIGN", "Bot", "PortScan"}:
        raise ValueError(
            f"Unsupported attack category: {category!r}."
        )

    # 4. Validate category probability distribution.
    class_proba = validate_probability_distribution(
        category_estimator.predict_proba(row),
        expected_shape=(1, 3),
        context="Attack category probabilities",
    )

    confidence = float(np.max(class_proba[0]))

    # 5. Risk score using calibrated probability
    # and category confidence.
    state = (
        point.get("state")
        if isinstance(point.get("state"), dict)
        else {}
    )

    risk = score_risk(
        state=state,
        attack_probability=calibrated_prob,
        category_confidence=confidence,
    )

    point["attack_probability"] = round(
        calibrated_prob, 6
    )
    point["attack_category"] = category
    point["category_confidence"] = round(
        confidence, 6
    )
    point["risk"] = risk

    return point

    point["attack_probability"] = round(calibrated_prob, 6)
    point["attack_category"] = category
    point["category_confidence"] = round(confidence, 6)
    point["risk"] = risk
    return point


# ---------------------------------------------------------------------------
# Public trajectory generators
# ---------------------------------------------------------------------------

def generate_baseline_trajectory(
    initial_sequence,
    horizon: int = 12,
    forecasting_model=None,
    scaler=None,
):
    """Generate a deterministic baseline trajectory using the existing world model."""
    if horizon < 1 or horizon > 12:
        raise ValueError("horizon must be between 1 and 12.")
    if forecasting_model is None:
        forecasting_model = load_model()
    if scaler is None:
        require_artifact("world_model_scaler")
        scaler = joblib.load(str(_SCALER_PATH))
    require_feature_count(
        "world_model_scaler",
        getattr(scaler, "n_features_in_", None),
        len(FEATURES),
    )

    probability_model, category_estimator, calibrators = _load_annotation_models()

    sequence = _coerce_sequence(initial_sequence)
    trajectory = []
    current_sequence = sequence.copy()

    for step in range(1, horizon + 1):
        next_state_scaled = _predict_next(forecasting_model, current_sequence, scaler)
        next_state_raw = scaler.inverse_transform(next_state_scaled.reshape(1, -1))[0]
        next_state_raw, domain_adjustments = project_forecast_state(next_state_raw)
        next_state_raw = next_state_raw.astype(np.float32)
        feedback_scaled = scaler.transform(next_state_raw.reshape(1, -1))[0].astype(np.float32)
        state = {
            feature: float(next_state_raw[index])
            for index, feature in enumerate(FEATURES)
        }
        point = {
            "horizon": step,
            "state": state,
            "domain_adjustments": list(domain_adjustments),
            "attack_probability": None,
            "attack_category": None,
            "category_confidence": None,
        }
        trajectory.append(
            _annotate_point(
                point,
                scaled_state=feedback_scaled,
                horizon=step,
                probability_model=probability_model,
                calibrators=calibrators,
                category_estimator=category_estimator,
            )
        )
        current_sequence = np.vstack(
            [current_sequence[1:], next_state_raw.reshape(1, -1)]
        )

    return trajectory


def simulate_counterfactual(
    initial_state,
    intervention,
    forecasting_model=None,
    scaler=None,
    horizon: int = 12,
    current_timestamp: float | int | str | None = None,
):
    """Simulate a counterfactual trajectory by transforming the recent state and
    rolling out forward.

    Both baseline and counterfactual legs are annotated with the same trained ML
    pipeline so comparator.py receives equivalent ML-generated predictions.
    """
    if horizon < 1 or horizon > 12:
        raise ValueError("horizon must be between 1 and 12.")
    if not isinstance(intervention, InterventionSpec):
        if isinstance(intervention, dict):
            intervention = build_intervention(
                intervention["type"], intervention.get("target", 0)
            )
        else:
            intervention = build_intervention(intervention)

    if current_timestamp is None:
        sequence = _coerce_sequence(initial_state)
        state_dict = {
            feature: float(sequence[-1, index])
            for index, feature in enumerate(FEATURES)
        }
    else:
        sequence = get_historical_sequence(current_timestamp)
        state_dict = (
            {
                feature: float(sequence[-1, index])
                for index, feature in enumerate(FEATURES)
            }
            if initial_state is None
            else _coerce_state_dict(initial_state)
        )

    modified = apply_intervention(state_dict, intervention)
    feature_vector_from_mapping(modified, context="transformed counterfactual state")

    sequence[-1] = _state_to_array(modified)

    if forecasting_model is None:
        forecasting_model = load_model()
    if scaler is None:
        require_artifact("world_model_scaler")
        scaler = joblib.load(str(_SCALER_PATH))
    require_feature_count(
        "world_model_scaler",
        getattr(scaler, "n_features_in_", None),
        len(FEATURES),
    )

    probability_model, category_estimator, calibrators = _load_annotation_models()

    # Baseline: no per-step intervention during rollout.
    baseline = generate_baseline_trajectory(
        sequence, horizon, forecasting_model, scaler
    )

    # Counterfactual: intervention re-applied at every rollout step.
    counterfactual = []
    current_sequence = sequence.copy()

    for step in range(1, horizon + 1):
        transformed_last = apply_intervention(
            {
                feature: float(current_sequence[-1, index])
                for index, feature in enumerate(FEATURES)
            },
            intervention,
        )
        model_sequence = current_sequence.copy()
        model_sequence[-1] = _state_to_array(transformed_last)
        next_state_scaled = _predict_next(forecasting_model, model_sequence, scaler)
        next_state_raw = scaler.inverse_transform(next_state_scaled.reshape(1, -1))[0]
        next_state_raw, domain_adjustments = project_forecast_state(next_state_raw)
        next_state_raw = next_state_raw.astype(np.float32)
        feedback_scaled = scaler.transform(next_state_raw.reshape(1, -1))[0].astype(np.float32)
        current_sequence = np.vstack(
            [current_sequence[1:], next_state_raw.reshape(1, -1)]
        )

        point = {
            "horizon": step,
            "state": {
                feature: float(next_state_raw[index])
                for index, feature in enumerate(FEATURES)
            },
            "domain_adjustments": list(domain_adjustments),
            "attack_probability": None,
            "attack_category": None,
            "category_confidence": None,
        }
        counterfactual.append(
            _annotate_point(
                point,
                scaled_state=feedback_scaled,
                horizon=step,
                probability_model=probability_model,
                calibrators=calibrators,
                category_estimator=category_estimator,
            )
        )

    return {
        "baseline": baseline,
        "counterfactual": counterfactual,
        "intervention": {
            "type": intervention.type,
            "target": intervention.target,
            "operational_cost": intervention.operational_cost,
            "service_disruption_cost": intervention.service_disruption_cost,
        },
    }


__all__ = [
    "generate_baseline_trajectory",
    "simulate_counterfactual",
]
