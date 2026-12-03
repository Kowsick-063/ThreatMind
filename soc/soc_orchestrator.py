"""ThreatMind SOC Orchestrator.

Complete SOC pipeline:

timestamp
→ historical network state
→ real graph snapshot
→ H1-H12 trajectory forecast
→ risk analysis
→ MITRE ATT&CK evidence
→ counterfactual simulation
→ defense decision
→ structured SOC response

The existing SOC API contract is preserved:

    graph["nodes"] -> integer node count
    graph["edges"] -> integer edge count

Additional real topology is exposed through:

    graph["node_data"] -> list of real nodes
    graph["edge_data"] -> list of real edges

This allows the existing backend tests and older frontend code to
continue working while the new React Flow frontend can consume the
actual topology.
"""

from __future__ import annotations

from typing import Any

from counterfactual.graph_counterfactual import compute_attack_surface
from counterfactual.graph_simulator import get_graph_snapshot_by_timestamp
from counterfactual.rollout import get_historical_sequence
from decision.defense_decision import generate_defense_decision
from decision.risk_analyzer import analyze_trajectory_risk
from forecasting.trajectory import generate_attack_trajectory
from soc.soc_explanation import generate_soc_explanation
from soc.soc_response import build_soc_response


def _safe_int(value: Any, default: int = 0) -> int:
    """Safely convert a value to int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert a value to float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_python(value: Any) -> Any:
    """Convert numpy-like values to normal Python values."""
    if value is None:
        return None

    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass

    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except (ValueError, TypeError):
            pass

    return value


def _get_node_ids(snapshot: Any) -> list[Any]:
    """Extract real node IDs from a graph snapshot."""
    raw_node_ids = getattr(snapshot, "node_ids", [])

    try:
        node_ids = raw_node_ids.tolist()
    except AttributeError:
        node_ids = list(raw_node_ids)

    return [_to_python(node_id) for node_id in node_ids]


def _get_edge_pairs(snapshot: Any) -> list[tuple[int, int]]:
    """Extract source/destination node-index pairs."""
    edge_index = getattr(snapshot, "edge_index", None)

    if edge_index is None:
        return []

    try:
        sources = edge_index[0].tolist()
        destinations = edge_index[1].tolist()
    except (AttributeError, IndexError, TypeError):
        return []

    pairs: list[tuple[int, int]] = []

    for source, destination in zip(
        sources,
        destinations,
    ):
        source_index = _safe_int(source, -1)
        destination_index = _safe_int(destination, -1)

        if source_index < 0 or destination_index < 0:
            continue

        pairs.append(
            (
                source_index,
                destination_index,
            )
        )

    return pairs


def _extract_edge_metadata(
    snapshot: Any,
    edge_index: int,
) -> dict[str, Any]:
    """Extract available real edge metadata.

    No fake protocol, traffic, or risk values are generated.
    """

    possible_names = (
        "edge_attr",
        "edge_attributes",
        "edge_features",
        "edge_data",
    )

    raw_attributes = None

    for name in possible_names:
        candidate = getattr(
            snapshot,
            name,
            None,
        )

        if candidate is not None:
            raw_attributes = candidate
            break

    if raw_attributes is None:
        return {}

    try:
        if hasattr(raw_attributes, "shape"):
            if len(raw_attributes.shape) == 0:
                return {}

            if edge_index >= raw_attributes.shape[0]:
                return {}

            value = _to_python(
                raw_attributes[edge_index]
            )

        elif isinstance(
            raw_attributes,
            (list, tuple),
        ):
            if edge_index >= len(raw_attributes):
                return {}

            value = _to_python(
                raw_attributes[edge_index]
            )

        else:
            return {}

    except (
        IndexError,
        TypeError,
        AttributeError,
    ):
        return {}

    if isinstance(value, dict):
        return {
            str(key): _to_python(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return {
            "features": value,
        }

    return {
        "value": value,
    }


def _build_graph_topology(
    snapshot: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build real frontend topology from the graph snapshot."""

    node_ids = _get_node_ids(snapshot)
    edge_pairs = _get_edge_pairs(snapshot)

    connected_indices: set[int] = set()

    for source_index, destination_index in edge_pairs:
        connected_indices.add(source_index)
        connected_indices.add(destination_index)

    # ---------------------------------------------------------
    # REAL NODES
    # ---------------------------------------------------------

    node_data: list[dict[str, Any]] = []

    for index, raw_node_id in enumerate(node_ids):
        node_id = str(raw_node_id)

        node_data.append(
            {
                "id": node_id,
                "label": node_id,
                "type": "host",
                "risk": 0.0,
                "connected": index in connected_indices,
            }
        )

    # ---------------------------------------------------------
    # REAL EDGES
    # ---------------------------------------------------------

    edge_data: list[dict[str, Any]] = []

    for position, (
        source_index,
        destination_index,
    ) in enumerate(edge_pairs):

        if source_index >= len(node_ids):
            continue

        if destination_index >= len(node_ids):
            continue

        source = str(
            node_ids[source_index]
        )

        target = str(
            node_ids[destination_index]
        )

        metadata = _extract_edge_metadata(
            snapshot,
            position,
        )

        edge: dict[str, Any] = {
            "id": f"edge-{position}-{source}-{target}",
            "source": source,
            "target": target,
            "risk": 0.0,
            "traffic": None,
            "protocol": None,
        }

        if metadata:
            edge["metadata"] = metadata

        edge_data.append(edge)

    return node_data, edge_data


def _build_graph_data(
    timestamp: float,
) -> dict[str, Any]:
    """Build graph information while preserving the old API contract."""

    snapshot = get_graph_snapshot_by_timestamp(
        timestamp
    )

    if snapshot is None:
        return {
            "available": False,
            "timestamp": timestamp,

            # Existing API contract.
            "nodes": 0,
            "edges": 0,

            # New topology fields.
            "node_data": [],
            "edge_data": [],

            "node_count": 0,
            "edge_count": 0,
            "attack_surface_score": 0.0,
            "unique_sources": 0,
            "unique_destinations": 0,
            "unique_services": 0,
        }

    node_ids = _get_node_ids(snapshot)
    edge_pairs = _get_edge_pairs(snapshot)

    node_data, edge_data = _build_graph_topology(
        snapshot
    )

    if not edge_pairs:
        return {
            "available": False,
            "timestamp": _safe_float(
                getattr(
                    snapshot,
                    "timestamp",
                    timestamp,
                )
            ),

            "nodes": len(node_ids),
            "edges": 0,

            "node_data": node_data,
            "edge_data": [],

            "node_count": len(node_ids),
            "edge_count": 0,
            "attack_surface_score": 0.0,
            "unique_sources": 0,
            "unique_destinations": 0,
            "unique_services": 0,
        }

    attack_surface = compute_attack_surface(
        snapshot
    )

    node_count = len(node_data)
    edge_count = len(edge_data)

    graph_data: dict[str, Any] = {
        "available": True,
        "timestamp": _safe_float(
            getattr(
                snapshot,
                "timestamp",
                timestamp,
            )
        ),

        # =====================================================
        # EXISTING CONTRACT — DO NOT CHANGE
        # =====================================================

        "nodes": node_count,
        "edges": edge_count,

        # =====================================================
        # NEW REAL TOPOLOGY
        # =====================================================

        "node_data": node_data,
        "edge_data": edge_data,

        # Explicit aliases for future frontend/API use.
        "node_count": node_count,
        "edge_count": edge_count,

        # =====================================================
        # GRAPH METRICS
        # =====================================================

        "attack_surface_score": _safe_float(
            attack_surface.get(
                "attack_surface_score",
                0.0,
            )
        ),

        "unique_sources": _safe_int(
            attack_surface.get(
                "unique_sources",
                0,
            )
        ),

        "unique_destinations": _safe_int(
            attack_surface.get(
                "unique_destinations",
                0,
            )
        ),

        "unique_services": _safe_int(
            attack_surface.get(
                "unique_services",
                0,
            )
        ),
    }

    return graph_data


def run_soc_analysis(
    timestamp: float | int,
) -> dict[str, Any]:
    """Execute the complete ThreatMind SOC pipeline."""

    numeric_ts = float(timestamp)

    # =========================================================
    # 1. Validate historical context
    # =========================================================

    get_historical_sequence(
        numeric_ts
    )

    # =========================================================
    # 2. Real graph
    # =========================================================

    graph_data = _build_graph_data(
        numeric_ts
    )

    # =========================================================
    # 3. H1-H12 trajectory
    # =========================================================

    trajectory_result = generate_attack_trajectory(
        current_timestamp=numeric_ts
    )

    current_state = trajectory_result.get(
        "current_state",
        {},
    )

    trajectory = trajectory_result.get(
        "trajectory",
        [],
    )

    mitre_evidence = trajectory_result.get(
        "mitre_evidence",
        [],
    )

    # =========================================================
    # 4. Risk
    # =========================================================

    risk_analysis = analyze_trajectory_risk(
        trajectory
    )

    # =========================================================
    # 5. Counterfactual + decision
    # =========================================================

    decision_result = generate_defense_decision(
        timestamp=numeric_ts,
        trajectory_result=trajectory_result,
    )

    evaluated_interventions = decision_result.get(
        "interventions",
        [],
    )

    decision = decision_result.get(
        "decision",
        {},
    )

    # =========================================================
    # 6. Explanation
    # =========================================================

    soc_explanation = generate_soc_explanation(
        current_state=current_state,
        risk=risk_analysis,
        trajectory=trajectory,
        decision=decision,
        graph=(
            graph_data
            if graph_data.get("available")
            else None
        ),
        mitre=mitre_evidence,
    )

    # =========================================================
    # 7. Final response
    # =========================================================

    response = build_soc_response(
        timestamp=numeric_ts,
        current_state=current_state,
        graph=graph_data,
        trajectory=trajectory,
        risk=risk_analysis,
        decision=decision,
        mitre=mitre_evidence,
        counterfactuals=evaluated_interventions,
        explanation=soc_explanation,
        uncertainties=soc_explanation.get(
            "uncertainties",
            [],
        ),
    )

    # =========================================================
    # 8. Preserve graph fields after response construction
    #
    # build_soc_response() may normalize/select fields.
    # Explicitly restore the complete graph contract here.
    # =========================================================

    response["graph"] = graph_data

    return response


__all__ = [
    "run_soc_analysis",
]