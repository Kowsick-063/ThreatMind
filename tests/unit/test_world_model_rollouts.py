import numpy as np
import torch

from counterfactual.rollout import generate_baseline_trajectory
from models.world_model.create_sequences import FEATURES
from models.world_model.delta_rollout import recursive_delta_rollout
from models.world_model.feature_schema import project_forecast_state


class _AffineScaler:
    def __init__(self, mean: float, scale: float):
        self.n_features_in_ = len(FEATURES)
        self.mean_ = np.full(self.n_features_in_, mean, dtype=np.float64)
        self.scale_ = np.full(self.n_features_in_, scale, dtype=np.float64)

    def transform(self, values):
        return (np.asarray(values, dtype=np.float64) - self.mean_) / self.scale_

    def inverse_transform(self, values):
        return np.asarray(values, dtype=np.float64) * self.scale_ + self.mean_


class _ConstantScaledModel(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self.inputs = []

    def forward(self, values):
        self.inputs.append(values.detach().clone())
        return torch.full(
            (values.shape[0], len(FEATURES)),
            self.value,
            dtype=values.dtype,
        )


class _ConstantScaledDeltaModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, values):
        self.inputs.append(values.detach().clone())
        return torch.zeros((values.shape[0], len(FEATURES)), dtype=values.dtype)


class _ProbabilityModel:
    def predict_probability(self, _row):
        return np.asarray([0.2])


class _CategoryModel:
    def predict(self, _row):
        return np.asarray(["BENIGN"])

    def predict_proba(self, _row):
        return np.asarray([[1.0, 0.0, 0.0]])


class _Calibrator:
    def predict_proba(self, _row):
        return np.asarray([[0.1, 0.9]])


def _raw_history():
    history = np.full((60, len(FEATURES)), 10.0, dtype=np.float32)
    history[:, FEATURES.index("mean_flow_duration")] = 0.1
    history[:, FEATURES.index("mean_ttl")] = 64.0
    return history


def test_absolute_counterfactual_rollout_keeps_raw_history_and_scaled_model_inputs(monkeypatch):
    history = _raw_history()
    scaler = _AffineScaler(mean=10.0, scale=2.0)
    model = _ConstantScaledModel(value=0.25)
    annotations = (
        _ProbabilityModel(),
        _CategoryModel(),
        {horizon: _Calibrator() for horizon in range(1, 13)},
    )
    monkeypatch.setattr("counterfactual.rollout._load_annotation_models", lambda: annotations)

    trajectory = generate_baseline_trajectory(
        history,
        horizon=2,
        forecasting_model=model,
        scaler=scaler,
    )

    raw_prediction, adjustments = project_forecast_state(
        scaler.inverse_transform(np.full((1, len(FEATURES)), 0.25))[0]
    )
    np.testing.assert_allclose(
        model.inputs[0].numpy()[0],
        scaler.transform(history),
    )
    np.testing.assert_allclose(
        model.inputs[1].numpy()[0, -1],
        scaler.transform(raw_prediction.reshape(1, -1))[0],
    )
    assert trajectory[0]["state"]["packet_count"] == raw_prediction[
        FEATURES.index("packet_count")
    ]
    assert trajectory[0]["domain_adjustments"] == list(adjustments)
    assert trajectory[0]["state"]["mean_flow_duration"] == 5.0


def test_delta_rollout_projects_raw_states_before_recursive_feedback():
    history = _raw_history()
    state_scaler = _AffineScaler(mean=10.0, scale=2.0)
    delta_scaler = _AffineScaler(mean=-100.0, scale=1.0)
    model = _ConstantScaledDeltaModel()

    predictions, adjustments = recursive_delta_rollout(
        history,
        horizon=2,
        model=model,
        state_scaler=state_scaler,
        delta_scaler=delta_scaler,
        return_adjustments=True,
    )

    assert predictions.shape == (1, 2, len(FEATURES))
    np.testing.assert_array_equal(predictions, 0.0)
    np.testing.assert_allclose(
        model.inputs[1].numpy()[0, -1],
        state_scaler.transform(np.zeros((1, len(FEATURES))))[0],
    )
    assert set(adjustments[0]) == set(FEATURES)

def test_scaler_round_trip():
    history = _raw_history()
    scaler = _AffineScaler(mean=7.0, scale=3.0)

    normalized = scaler.transform(history)
    reconstructed = scaler.inverse_transform(normalized)

    np.testing.assert_allclose(
        reconstructed,
        history,
        rtol=1e-7,
        atol=1e-7,
    )


def test_absolute_rollout_does_not_mutate_history(monkeypatch):
    history = _raw_history()
    original = history.copy()

    scaler = _AffineScaler(mean=10.0, scale=2.0)
    model = _ConstantScaledModel(value=0.5)

    annotations = (
        _ProbabilityModel(),
        _CategoryModel(),
        {h: _Calibrator() for h in range(1, 13)},
    )

    monkeypatch.setattr(
        "counterfactual.rollout._load_annotation_models",
        lambda: annotations,
    )

    trajectory = generate_baseline_trajectory(
        history,
        horizon=3,
        forecasting_model=model,
        scaler=scaler,
    )

    np.testing.assert_array_equal(history, original)

    assert len(trajectory) == 3

    for step, point in enumerate(trajectory, start=1):
        assert point["horizon"] == step
        assert point["state"]["packet_count"] == 11.0

    packet_index = FEATURES.index("packet_count")

    for model_input in model.inputs[1:]:
        assert model_input[0, -1, packet_index].item() == 0.5


def test_delta_rollout_accumulates_nonzero_deltas():
    history = _raw_history()
    original = history.copy()

    state_scaler = _AffineScaler(mean=10.0, scale=2.0)
    delta_scaler = _AffineScaler(mean=1.0, scale=4.0)

    model = _ConstantScaledModel(value=0.5)

    predictions, adjustments = recursive_delta_rollout(
        history,
        horizon=3,
        model=model,
        state_scaler=state_scaler,
        delta_scaler=delta_scaler,
        return_adjustments=True,
    )

    packet_index = FEATURES.index("packet_count")

    assert predictions.shape == (1, 3, 26)

    np.testing.assert_allclose(
        predictions[0, :, packet_index],
        [13.0, 16.0, 19.0],
    )

    expected_model_inputs = [0.0, 1.5, 3.0]

    for step, expected in enumerate(expected_model_inputs):
        actual = model.inputs[step][
            0, -1, packet_index
        ].item()

        np.testing.assert_allclose(actual, expected)

    np.testing.assert_array_equal(history, original)


def test_absolute_evaluation_rollout_recursive_feedback(monkeypatch):
    import models.world_model.rollout as absolute_rollout

    monkeypatch.setattr(absolute_rollout, "HORIZON", 3)

    history = _raw_history()
    original = history.copy()

    scaler = _AffineScaler(mean=10.0, scale=2.0)
    model = _ConstantScaledModel(value=0.5)

    test_data = (history[None, ...],)

    predictions = absolute_rollout.recursive_rollout(
        test_data,
        [0],
        model,
        scaler,
    )

    assert predictions.shape == (1, 3, 26)

    packet_index = FEATURES.index("packet_count")

    np.testing.assert_allclose(
        predictions[0, :, packet_index],
        [0.5, 0.5, 0.5],
    )

    np.testing.assert_allclose(
        model.inputs[0].numpy()[0],
        scaler.transform(history),
    )

    for model_input in model.inputs[1:]:
        np.testing.assert_allclose(
            model_input[0, -1, packet_index].item(),
            0.5,
        )

    np.testing.assert_array_equal(history, original)