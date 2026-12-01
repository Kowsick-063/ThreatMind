from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AttackTrajectory, Intervention, SimulationResult
from backend.services.persistence import persist_compare_results, persist_simulation_result
from counterfactual.comparator import compare_interventions
from counterfactual.defense_planner import rank_interventions
from counterfactual.graph_simulator import simulate_graph_counterfactual
from counterfactual.interventions import SUPPORTED_INTERVENTIONS, build_intervention
from counterfactual.rollout import simulate_counterfactual
from counterfactual.schemas import CounterfactualRequest
from counterfactual.scoring import compare_risk, compute_trajectory_risk
from explainability.counterfactual_explanation import explain_counterfactual

router = APIRouter(prefix="/api/counterfactual", tags=["Counterfactual"])

_DEFAULT_STATE: dict[str, float] = {
    "flow_count": 120,
    "packet_count": 520,
    "total_packet_count": 520,
    "total_byte_count": 12000,
    "mean_flow_packets_per_sec": 2.1,
    "mean_flow_bytes_per_sec": 120.0,
    "syn_rate": 0.2,
    "ack_rate": 0.4,
    "rst_rate": 0.1,
}


@router.get("/interventions")
def get_interventions():
    return {
        "interventions": [
            {
                "type": key,
                "target": value.target,
                "operational_cost": value.operational_cost,
                "service_disruption_cost": value.service_disruption_cost,
                "description": value.description,
            }
            for key, value in SUPPORTED_INTERVENTIONS.items()
        ]
    }


@router.post("/simulate")
def simulate(request: CounterfactualRequest):
    try:
        intervention = build_intervention(
            request.intervention.type,
            request.intervention.target,
        )
        state = request.state or dict(_DEFAULT_STATE)

        simulation = simulate_counterfactual(
            initial_state=state,
            intervention=intervention,
            horizon=request.horizon,
            current_timestamp=request.current_timestamp,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": str(exc), "available": False},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": str(exc), "available": False},
        ) from exc

    baseline_summary = compute_trajectory_risk(simulation["baseline"])
    counterfactual_summary = compute_trajectory_risk(simulation["counterfactual"])
    delta = compare_risk(
        baseline_summary["cumulative_risk"],
        counterfactual_summary["cumulative_risk"],
    )

    comparison = {
        "baseline_risk": baseline_summary["cumulative_risk"],
        "counterfactual_risk": counterfactual_summary["cumulative_risk"],
        "risk_reduction": delta["risk_reduction"],
        "risk_reduction_percentage": delta["risk_reduction_percentage"],
        "peak_risk": counterfactual_summary["peak_risk"],
        "final_risk": counterfactual_summary["final_risk"],
    }
    explanation = explain_counterfactual(
        simulation["baseline"],
        simulation["counterfactual"],
        simulation["intervention"],
    )

    response_payload: dict[str, Any] = {
        "baseline": baseline_summary,
        "counterfactual": counterfactual_summary,
        "baseline_trajectory": simulation["baseline"],
        "counterfactual_trajectory": simulation["counterfactual"],
        "comparison": comparison,
        "explanation": explanation,
    }

    try:
        graph_simulation = simulate_graph_counterfactual(
            intervention=intervention,
            timestamp=request.current_timestamp,
        )
        if graph_simulation.get("graph_available"):
            response_payload["baseline_graph"] = graph_simulation.get("baseline_graph_summary")
            response_payload["counterfactual_graph"] = graph_simulation.get("counterfactual_graph_summary")
            response_payload["graph_impact"] = graph_simulation.get("graph_impact")
    except FileNotFoundError:
        pass

    persisted = persist_simulation_result(
        intervention_id_name=intervention.intervention_id,
        intervention_type=intervention.type,
        target=intervention.target,
        operational_cost=intervention.operational_cost,
        service_disruption=intervention.service_disruption_cost,
        description=intervention.description,
        baseline_risk=comparison["baseline_risk"],
        simulated_risk=comparison["counterfactual_risk"],
        risk_reduction=comparison["risk_reduction"],
        simulated_state={
            "timestamp": request.current_timestamp,
            "horizon": request.horizon,
            "risk_reduction_percentage": comparison["risk_reduction_percentage"],
            "peak_risk": comparison["peak_risk"],
            "final_risk": comparison["final_risk"],
            "graph_impact": response_payload.get("graph_impact"),
        },
    )
    if persisted is not None:
        response_payload["simulation_id"] = persisted["simulation_id"]
        response_payload["intervention_id"] = persisted["intervention_id"]

    return response_payload


@router.post("/graph-simulate")
def graph_simulate(request: CounterfactualRequest):
    try:
        intervention = build_intervention(
            request.intervention.type,
            request.intervention.target,
        )
        return simulate_graph_counterfactual(
            intervention=intervention,
            timestamp=request.current_timestamp,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": str(exc), "available": False},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": str(exc), "available": False},
        ) from exc


@router.post("/compare")
def compare_all(request: CounterfactualRequest):
    state = request.state or dict(_DEFAULT_STATE)
    try:
        results = compare_interventions(
            initial_state=state,
            intervention_types=list(SUPPORTED_INTERVENTIONS),
            horizon=request.horizon,
            current_timestamp=request.current_timestamp,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": str(exc), "available": False},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": str(exc), "available": False},
        ) from exc

    ranked = rank_interventions(results)
    payload: dict[str, Any] = {
        "interventions": results,
        "ranked": ranked,
    }
    sim_ids = persist_compare_results(results, timestamp=request.current_timestamp)
    if sim_ids:
        payload["simulation_ids"] = sim_ids
    return payload


@router.get("/trajectories")
def list_trajectories(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List persisted attack trajectory records, newest first."""
    total = db.query(AttackTrajectory).count()
    rows = (
        db.query(AttackTrajectory)
        .order_by(AttackTrajectory.created_at.desc(), AttackTrajectory.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "total": total,
        "count": len(rows),
        "trajectories": [
            {
                "trajectory_id": row.id,
                "prediction_id": row.prediction_id,
                "trajectory_index": row.trajectory_index,
                "probability": row.probability,
                "attack_stage": row.attack_stage,
                "created_at": row.created_at,
            }
            for row in rows
        ],
    }


@router.get("/simulations")
def list_simulations(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List persisted counterfactual simulation results, newest first."""
    rows = (
        db.query(SimulationResult, Intervention)
        .join(Intervention, SimulationResult.intervention_id == Intervention.id)
        .order_by(SimulationResult.created_at.desc(), SimulationResult.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "count": len(rows),
        "simulations": [
            {
                "id": sim.id,
                "intervention": {
                    "id": interv.id,
                    "name": interv.name,
                    "type": interv.intervention_type,
                    "target": interv.target,
                    "operational_cost": interv.operational_cost,
                    "service_disruption": interv.service_disruption,
                },
                "baseline_risk": sim.baseline_risk,
                "simulated_risk": sim.simulated_risk,
                "risk_reduction": sim.risk_reduction,
                "defense_score": sim.defense_score,
                "simulated_state": sim.simulated_state,
                "created_at": sim.created_at,
            }
            for sim, interv in rows
        ],
    }


@router.get("/trajectory/{trajectory_id}")
def get_trajectory(
    trajectory_id: int,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retrieve a persisted attack trajectory record by ID."""
    record = (
        db.query(AttackTrajectory)
        .filter(AttackTrajectory.id == trajectory_id)
        .first()
    )
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Attack trajectory '{trajectory_id}' not found."},
        )
    return {
        "trajectory_id": record.id,
        "prediction_id": record.prediction_id,
        "trajectory_index": record.trajectory_index,
        "probability": record.probability,
        "attack_stage": record.attack_stage,
        "trajectory": record.trajectory,
        "created_at": record.created_at,
    }


__all__ = ["router"]
