"""Network telemetry, state, event, and graph topology endpoints for ThreatMind."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.artifacts import get_artifact_path, require_artifact
from backend.database import SessionLocal, get_db
from backend.models import NetworkEvent, NetworkSession, NetworkState
from counterfactual import rollout as rollout_module
from counterfactual.graph_counterfactual import calculate_graph_impact, compute_attack_surface
from counterfactual.graph_interventions import apply_graph_intervention
from counterfactual.graph_simulator import get_graph_snapshot_by_timestamp
from counterfactual.interventions import build_intervention
from graph_experiment.dataset import EDGE_FEATURE_NAMES, LABEL_NAMES, NODE_FEATURE_NAMES
from models.world_model.create_sequences import FEATURES

router = APIRouter(prefix="/api/network", tags=["Network"])

GRAPH_PATH = get_artifact_path("data/processed/graphs/friday_graph_snapshots.jsonl")

class NetworkEventCreate(BaseModel):
    """Input payload for recording a network event."""

    event_type: str = Field(..., min_length=1, max_length=100, examples=["PORT_SCAN_ALERT"])
    timestamp: datetime
    source_ip: str | None = Field(default=None, max_length=45, examples=["203.0.113.10"])
    destination_ip: str | None = Field(default=None, max_length=45, examples=["192.168.10.5"])
    session_id: int | None = Field(default=None, examples=[None])
    features: dict[str, Any] | None = Field(default=None, examples=[None])


def _serialize_session(session: NetworkSession) -> dict[str, Any]:
    return {
        "id": session.id,
        "source_ip": session.source_ip,
        "destination_ip": session.destination_ip,
        "source_port": session.source_port,
        "destination_port": session.destination_port,
        "protocol": session.protocol,
        "start_time": session.start_time,
        "end_time": session.end_time,
        "duration": session.duration,
        "packets": session.packets,
        "bytes_transferred": session.bytes_transferred,
        "tcp_flags": session.tcp_flags,
    }


def _serialize_event(event: NetworkEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "session_id": event.session_id,
        "event_type": event.event_type,
        "timestamp": event.timestamp,
        "source_ip": event.source_ip,
        "destination_ip": event.destination_ip,
        "features": event.features,
        "created_at": event.created_at,
    }


@router.get("/sessions")
def get_sessions(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    protocol: str | None = Query(default=None),
    source_ip: str | None = Query(default=None),
    destination_ip: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(NetworkSession)
    if protocol:
        query = query.filter(NetworkSession.protocol == protocol)
    if source_ip:
        query = query.filter(NetworkSession.source_ip == source_ip)
    if destination_ip:
        query = query.filter(NetworkSession.destination_ip == destination_ip)

    total = query.count()
    sessions = (
        query.order_by(NetworkSession.start_time.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "total": total,
        "count": len(sessions),
        "limit": limit,
        "offset": offset,
        "sessions": [_serialize_session(session) for session in sessions],
    }


@router.get("/events")
def get_events(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    event_type: str | None = Query(default=None),
    source_ip: str | None = Query(default=None),
    destination_ip: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(NetworkEvent)
    if event_type:
        query = query.filter(NetworkEvent.event_type == event_type)
    if source_ip:
        query = query.filter(NetworkEvent.source_ip == source_ip)
    if destination_ip:
        query = query.filter(NetworkEvent.destination_ip == destination_ip)

    total = query.count()
    events = (
        query.order_by(NetworkEvent.timestamp.desc(), NetworkEvent.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "total": total,
        "count": len(events),
        "limit": limit,
        "offset": offset,
        "events": [_serialize_event(event) for event in events],
    }


@router.post("/events")
def create_event(
    payload: NetworkEventCreate,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if payload.session_id is not None:
        session_exists = (
            db.query(NetworkSession.id)
            .filter(NetworkSession.id == payload.session_id)
            .first()
        )
        if session_exists is None:
            raise HTTPException(
                status_code=404,
                detail={"error": f"NetworkSession '{payload.session_id}' not found."},
            )

    event = NetworkEvent(
        event_type=payload.event_type,
        timestamp=payload.timestamp,
        source_ip=payload.source_ip,
        destination_ip=payload.destination_ip,
        session_id=payload.session_id,
        features=payload.features,
    )

    try:
        db.add(event)
        db.commit()
        db.refresh(event)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=422,
            detail={"error": "Invalid network event reference or constraint violation."},
        ) from exc

    return {
        "message": "Network event created successfully",
        "event_id": event.id,
        "event": _serialize_event(event),
    }


def _load_csv_state(timestamp: float | None) -> dict[str, Any]:
    states_path = rollout_module._HISTORICAL_STATES_PATH
    if not states_path.exists():
        raise FileNotFoundError(f"Historical state dataset not found: {states_path}.")

    require_artifact("historical_labeled_states")
    df = pd.read_csv(states_path)
    if "timestamp" not in df.columns:
        raise ValueError("Historical state dataset is missing 'timestamp' column.")

    df = df.sort_values("timestamp").reset_index(drop=True)
    timestamps = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=np.float64)
    if len(timestamps) == 0:
        raise ValueError("Historical state dataset is empty.")

    if timestamp is None:
        idx = len(df) - 1
    else:
        diffs = np.abs(timestamps - float(timestamp))
        idx = int(np.argmin(diffs))
        if diffs[idx] > 5.0:
            raise ValueError(f"No network state found within 5 seconds of timestamp={timestamp}.")

    row = df.iloc[idx]
    ts_val = float(row["timestamp"])
    features = {
        feature: float(row[feature])
        for feature in FEATURES
        if feature in df.columns and pd.notna(row[feature])
    }

    return {
        "available": True,
        "source": "historical_dataset",
        "timestamp": ts_val,
        "iso_time": datetime.fromtimestamp(ts_val, tz=timezone.utc).isoformat(),
        "attack_label": str(row["attack_label"]) if "attack_label" in df.columns else None,
        "is_attack": int(row["is_attack"]) if "is_attack" in df.columns else None,
        "features": features,
    }


@router.get("/state")
def get_network_state(
    timestamp: float | None = Query(
        default=None,
        description="Optional Unix timestamp (seconds). When omitted, returns latest DB state or latest historical dataset state.",
    ),
) -> dict[str, Any]:
    """Retrieve observed network state features for a timestamp or the latest available state."""
    if timestamp is not None:
        try:
            return _load_csv_state(timestamp)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": str(exc), "available": False},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": str(exc), "available": False, "timestamp": timestamp},
            ) from exc

    # When timestamp is omitted, check persisted NetworkState first.
    db = SessionLocal()
    try:
        latest = (
            db.query(NetworkState)
            .order_by(NetworkState.timestamp.desc(), NetworkState.id.desc())
            .first()
        )
        if latest is not None:
            return {
                "available": True,
                "source": "database",
                "timestamp": latest.timestamp.replace(tzinfo=timezone.utc).timestamp(),
                "iso_time": latest.timestamp.isoformat(),
                "window_size_seconds": latest.window_size_seconds,
                "node_count": latest.node_count,
                "edge_count": latest.edge_count,
                "anomaly_score": latest.anomaly_score,
                "features": latest.state_features or {},
            }
    finally:
        db.close()

    try:
        return _load_csv_state(None)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "available": False,
            "error": str(exc),
            "features": {},
        }


@router.get("/graph")
def get_network_graph(
    timestamp: float | None = Query(
        default=None,
        description="Unix timestamp (seconds) to retrieve nearest graph snapshot (within 30s). Defaults to latest snapshot.",
    ),
    intervention_type: str | None = Query(
        default=None,
        description="Optional counterfactual intervention type to preview removed edges.",
    ),
    target: str = Query(
        default="0",
        description="Optional intervention target when intervention_type is provided.",
    ),
) -> dict[str, Any]:
    """Return full graph topology (nodes and edges) for network visualization."""
    try:
        snapshot = get_graph_snapshot_by_timestamp(timestamp)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": str(exc), "available": False},
        ) from exc

    if snapshot is None:
        return {
            "available": False,
            "timestamp": timestamp,
            "nodes": [],
            "edges": [],
            "summary": {},
        }

    try:
        snapshot.validate()
    except ValueError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": f"Invalid graph snapshot: {exc}", "available": False},
        ) from exc

    removed_set: set[int] = set()
    graph_impact: dict[str, Any] | None = None
    applied_intervention: dict[str, Any] | None = None

    if intervention_type:
        try:
            spec = build_intervention(intervention_type, target)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error": str(exc), "available": True},
            ) from exc

        cf_snapshot, removed_indices = apply_graph_intervention(snapshot, spec)
        removed_set = set(removed_indices)
        graph_impact = calculate_graph_impact(snapshot, cf_snapshot, removed_indices)
        applied_intervention = {
            "type": spec.type,
            "target": spec.target,
            "operational_cost": spec.operational_cost,
            "service_disruption_cost": spec.service_disruption_cost,
        }

    nodes: list[dict[str, Any]] = []
    for idx, ip in enumerate(snapshot.node_ids):
        raw_feats = (
            snapshot.node_features[idx].tolist()
            if idx < len(snapshot.node_features)
            else []
        )
        feat_dict = {
            name: float(raw_feats[col])
            for col, name in enumerate(NODE_FEATURE_NAMES)
            if col < len(raw_feats)
        }
        nodes.append({
            "id": ip,
            "is_internal": ip.startswith("192.168.10."),
            "features": feat_dict,
        })

    edges: list[dict[str, Any]] = []
    for idx, (src_idx, dst_idx) in enumerate(snapshot.edge_index.tolist()):
        raw_edge_feats = (
            snapshot.edge_features[idx].tolist()
            if idx < len(snapshot.edge_features)
            else []
        )
        edge_feat_dict = {
            name: float(raw_edge_feats[col])
            for col, name in enumerate(EDGE_FEATURE_NAMES)
            if col < len(raw_edge_feats)
        }
        edges.append({
            "id": idx,
            "source": snapshot.node_ids[src_idx],
            "target": snapshot.node_ids[dst_idx],
            "protocol": int(edge_feat_dict.get("protocol", 0)),
            "source_port": int(edge_feat_dict.get("source_port", 0)),
            "destination_port": int(edge_feat_dict.get("destination_port", 0)),
            "packets": int(edge_feat_dict.get("packets", 0)),
            "bytes": int(edge_feat_dict.get("bytes", 0)),
            "flow_count": int(edge_feat_dict.get("flow_count", 0)),
            "removed": idx in removed_set,
            "features": edge_feat_dict,
        })

    attack_surface = compute_attack_surface(snapshot)
    label_name = (
        LABEL_NAMES[snapshot.label]
        if 0 <= snapshot.label < len(LABEL_NAMES)
        else str(snapshot.label)
    )

    payload: dict[str, Any] = {
        "available": True,
        "timestamp": snapshot.timestamp,
        "iso_time": datetime.fromtimestamp(snapshot.timestamp, tz=timezone.utc).isoformat(),
        "is_attack": snapshot.is_attack,
        "label": label_name,
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "nodes": len(nodes),
            "edges": len(edges),
            "attack_surface": attack_surface,
        },
    }
    if applied_intervention is not None:
        payload["intervention"] = applied_intervention
        payload["graph_impact"] = graph_impact

    return payload

def load_graph_snapshot(timestamp: float) -> dict[str, Any]:
    if not GRAPH_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Graph snapshot file not found",
                "path": str(GRAPH_PATH),
            },
        )

    require_artifact("graph_snapshots_jsonl")
    best_snapshot: dict[str, Any] | None = None
    best_distance = float("inf")

    with GRAPH_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                snapshot = json.loads(line)
            except json.JSONDecodeError:
                continue

            snapshot_timestamp = float(snapshot.get("timestamp", 0))
            distance = abs(snapshot_timestamp - timestamp)

            if distance < best_distance:
                best_distance = distance
                best_snapshot = snapshot

    if best_snapshot is None:
        raise HTTPException(
            status_code=404,
            detail="No graph snapshots available.",
        )

    return best_snapshot


def normalize_node(node: Any, index: int) -> dict[str, Any]:
    if isinstance(node, dict):
        node_id = str(
            node.get("id")
            or node.get("node_id")
            or node.get("label")
            or f"node-{index}"
        )

        return {
            "id": node_id,
            "type": str(node.get("type", "host")),
            "risk": float(node.get("risk", 0.0)),
            "label": str(
                node.get("label")
                or node.get("ip")
                or node_id
            ),
        }

    node_id = str(node)

    return {
        "id": node_id,
        "type": "host",
        "risk": 0.0,
        "label": node_id,
    }


def normalize_edge(edge: Any, index: int) -> dict[str, Any]:
    if isinstance(edge, dict):
        source = str(
            edge.get("source")
            or edge.get("src")
            or edge.get("source_id")
            or ""
        )

        target = str(
            edge.get("target")
            or edge.get("dst")
            or edge.get("destination")
            or edge.get("destination_id")
            or ""
        )

        return {
            "id": str(edge.get("id") or f"edge-{index}"),
            "source": source,
            "target": target,
            "protocol": str(edge.get("protocol", "TCP")),
            "traffic": float(
                edge.get("traffic")
                or edge.get("bytes")
                or edge.get("packet_count")
                or 0
            ),
            "risk": float(edge.get("risk", 0.0)),
        }

    if isinstance(edge, (list, tuple)) and len(edge) >= 2:
        return {
            "id": f"edge-{index}",
            "source": str(edge[0]),
            "target": str(edge[1]),
            "protocol": "TCP",
            "traffic": 0.0,
            "risk": 0.0,
        }

    return {
        "id": f"edge-{index}",
        "source": "",
        "target": "",
        "protocol": "TCP",
        "traffic": 0.0,
        "risk": 0.0,
    }


@router.get("/topology")
def topology(timestamp: float) -> dict[str, Any]:
    snapshot = load_graph_snapshot(timestamp)

    raw_nodes = snapshot.get("nodes", [])
    raw_edges = snapshot.get("edges", [])

    nodes = [
        normalize_node(node, index)
        for index, node in enumerate(raw_nodes)
    ]

    edges = [
        normalize_edge(edge, index)
        for index, edge in enumerate(raw_edges)
    ]

    valid_node_ids = {node["id"] for node in nodes}

    edges = [
        edge
        for edge in edges
        if edge["source"] in valid_node_ids
        and edge["target"] in valid_node_ids
        and edge["source"] != edge["target"]
    ]

    return {
        "timestamp": float(snapshot.get("timestamp", timestamp)),
        "requested_timestamp": timestamp,
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "available": True,
    }


__all__ = ["router"]