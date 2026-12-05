from __future__ import annotations

import joblib
import numpy as np
import torch

from backend.artifacts import get_artifact_path, require_artifact
from graph_experiment.dataset import (
    EDGE_FEATURE_NAMES,
    GRAPH_FEATURE_NAMES,
    LABEL_NAMES,
    NODE_FEATURE_NAMES,
    validate_graph_sequence,
)
from graph_experiment.temporal_gnn import TemporalGNNWorldModel


CHECKPOINT_FILE = get_artifact_path(
    "graph_experiment/artifacts/temporal_gnn_world_model.pt"
)
SCALER_FILE = get_artifact_path("data/processed/graphs/temporal_gnn_scaler.joblib")


def load_model():
    require_artifact("temporal_gnn_checkpoint")
    checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    expected_dimensions = {
        "node_dim": len(NODE_FEATURE_NAMES),
        "edge_dim": len(EDGE_FEATURE_NAMES),
        "graph_dim": len(GRAPH_FEATURE_NAMES),
    }
    for name, expected in expected_dimensions.items():
        if checkpoint.get(name) != expected:
            raise ValueError(
                f"Temporal GNN checkpoint {name} must be {expected}; "
                f"found {checkpoint.get(name)!r}."
            )
    model = TemporalGNNWorldModel(
        node_dim=checkpoint["node_dim"],
        edge_dim=checkpoint["edge_dim"],
        graph_dim=checkpoint["graph_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        graph_embedding_dim=checkpoint["graph_embedding_dim"],
        temporal_hidden_dim=checkpoint["temporal_hidden_dim"],
        category_count=checkpoint["category_count"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _prepare_sequence(sequence, scalers):
    sequence = validate_graph_sequence(sequence)
    for name, expected in (
        ("node", len(NODE_FEATURE_NAMES)),
        ("edge", len(EDGE_FEATURE_NAMES)),
        ("graph", len(GRAPH_FEATURE_NAMES)),
    ):
        scaler = scalers.get(name)
        if getattr(scaler, "n_features_in_", None) != expected:
            raise ValueError(
                f"Temporal GNN {name} scaler must accept {expected} features."
            )
    return [
        {
            **snapshot,
            "node_features": torch.from_numpy(
                scalers["node"].transform(snapshot["node_features"]).astype(np.float32)
            ),
            "edge_features": torch.from_numpy(
                scalers["edge"].transform(snapshot["edge_features"]).astype(np.float32)
            ),
            "edge_index": torch.from_numpy(snapshot["edge_index"]).long(),
        }
        for snapshot in sequence
    ]


def predict_next_graph(sequence, model=None, scalers=None):
    if model is None:
        model = load_model()
    if scalers is None:
        require_artifact("temporal_gnn_scaler")
        scalers = joblib.load(SCALER_FILE)
    with torch.no_grad():
        outputs = model(_prepare_sequence(sequence, scalers))
    graph_features = scalers["graph"].inverse_transform(
        outputs["graph_features"].numpy().reshape(1, -1)
    )[0]
    if (
        graph_features.shape != (len(GRAPH_FEATURE_NAMES),)
        or not np.isfinite(graph_features).all()
        or np.any(graph_features < 0)
    ):
        raise ValueError("Temporal GNN produced invalid graph feature values.")
    attack_probability = float(torch.sigmoid(outputs["attack_logit"]).item())
    category_probabilities = torch.softmax(outputs["category_logits"], dim=0).numpy()
    category_index = int(category_probabilities.argmax())
    return {
        "graph_features": {
            name: float(graph_features[index])
            for index, name in enumerate(GRAPH_FEATURE_NAMES)
        },
        "attack_probability": attack_probability,
        "category_probabilities": {
            label: float(category_probabilities[index])
            for index, label in enumerate(LABEL_NAMES)
        },
        "predicted_category": LABEL_NAMES[category_index],
        "topology_prediction": "not produced",
    }


def forecast(sequence, horizons=12, model=None, scalers=None):
    if horizons < 1:
        raise ValueError("horizons must be positive.")
    point = predict_next_graph(sequence, model=model, scalers=scalers)
    return [
        {"horizon": horizon, **point}
        for horizon in range(1, horizons + 1)
    ]