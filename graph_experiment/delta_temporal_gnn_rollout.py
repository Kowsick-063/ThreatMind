import joblib
import numpy as np
import torch

from backend.artifacts import get_artifact_path, require_artifact
from graph_experiment.dataset import (
    EDGE_FEATURE_NAMES,
    GRAPH_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    validate_graph_sequence,
)
from graph_experiment.delta_temporal_gnn import DeltaTemporalGNNWorldModel


CHECKPOINT_FILE = get_artifact_path(
    "graph_experiment/artifacts/delta_temporal_gnn_world_model.pt"
)
STATE_SCALER_FILE = get_artifact_path("data/processed/graphs/temporal_gnn_scaler.joblib")
DELTA_SCALER_FILE = get_artifact_path(
    "data/processed/graphs/delta_temporal_gnn_scaler.joblib"
)


def load_model():
    require_artifact("delta_temporal_gnn_checkpoint")
    checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    expected_dimensions = {
        "node_dim": len(NODE_FEATURE_NAMES),
        "edge_dim": len(EDGE_FEATURE_NAMES),
        "graph_dim": len(GRAPH_FEATURE_NAMES),
    }
    for name, expected in expected_dimensions.items():
        if checkpoint.get(name) != expected:
            raise ValueError(
                f"Delta temporal GNN checkpoint {name} must be {expected}; "
                f"found {checkpoint.get(name)!r}."
            )
    model = DeltaTemporalGNNWorldModel(
        node_dim=checkpoint["node_dim"],
        edge_dim=checkpoint["edge_dim"],
        graph_dim=checkpoint["graph_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        graph_embedding_dim=checkpoint["graph_embedding_dim"],
        temporal_hidden_dim=checkpoint["temporal_hidden_dim"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_next_delta(sequence, model=None, state_scalers=None, delta_scaler=None):
    if model is None:
        model = load_model()
    if state_scalers is None:
        require_artifact("temporal_gnn_scaler")
        state_scalers = joblib.load(STATE_SCALER_FILE)
    if delta_scaler is None:
        require_artifact("delta_temporal_gnn_scaler")
        delta_scaler = joblib.load(DELTA_SCALER_FILE)
    sequence = validate_graph_sequence(sequence)
    for name, expected in (
        ("node", len(NODE_FEATURE_NAMES)),
        ("edge", len(EDGE_FEATURE_NAMES)),
    ):
        if getattr(state_scalers.get(name), "n_features_in_", None) != expected:
            raise ValueError(
                f"Delta temporal GNN {name} scaler must accept {expected} features."
            )
    if getattr(delta_scaler, "n_features_in_", None) != len(GRAPH_FEATURE_NAMES):
        raise ValueError(
            f"Delta temporal GNN graph scaler must accept {len(GRAPH_FEATURE_NAMES)} features."
        )
    prepared = [
        {
            **snapshot,
            "node_features": torch.from_numpy(
                state_scalers["node"].transform(snapshot["node_features"]).astype(np.float32)
            ),
            "edge_features": torch.from_numpy(
                state_scalers["edge"].transform(snapshot["edge_features"]).astype(np.float32)
            ),
            "edge_index": torch.from_numpy(snapshot["edge_index"]).long(),
        }
        for snapshot in sequence
    ]
    with torch.no_grad():
        embeddings = torch.stack(
            [
                model.graph_encoder(
                    snapshot["node_features"],
                    snapshot["edge_index"],
                    snapshot["edge_features"],
                )
                for snapshot in prepared
            ]
        ).unsqueeze(0)
        scaled_delta = model.forward_embeddings(embeddings).numpy()[0]
    delta = delta_scaler.inverse_transform(scaled_delta.reshape(1, -1))[0]
    if delta.shape != (len(GRAPH_FEATURE_NAMES),) or not np.isfinite(delta).all():
        raise ValueError("Delta temporal GNN produced invalid graph deltas.")
    return delta


def predict_next_graph(sequence, model=None, state_scalers=None, delta_scaler=None):
    delta = predict_next_delta(sequence, model, state_scalers, delta_scaler)
    current = np.asarray(sequence[-1]["graph_features"], dtype=np.float64)
    prediction = current + delta
    if not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("Delta temporal GNN produced invalid graph features.")
    return prediction