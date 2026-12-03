from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/network", tags=["Network"])

GRAPH_PATH = Path("data/processed/graphs/friday_graph_snapshots.jsonl")


def load_graph_snapshot(timestamp: float) -> dict[str, Any]:
    if not GRAPH_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Graph snapshot file not found",
                "path": str(GRAPH_PATH),
            },
        )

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