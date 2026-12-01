"""PostgreSQL persistence helpers for predictions, trajectories, interventions, and simulations."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any

from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.models import (
    AttackTrajectory,
    Intervention,
    NetworkState,
    Prediction,
    SimulationResult,
)

logger = logging.getLogger(__name__)


def _to_naive_utc(timestamp: float | int | None) -> datetime:
    if timestamp is None:
        return datetime.now(timezone.utc).replace(tzinfo=None)
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).replace(tzinfo=None)


def _find_matching_state_id(db: Session, pred_dt: datetime) -> int | None:
    row = (
        db.query(NetworkState.id)
        .filter(NetworkState.timestamp == pred_dt)
        .order_by(NetworkState.id.desc())
        .first()
    )
    return int(row[0]) if row is not None else None


def _get_or_create_intervention(
    db: Session,
    *,
    name: str,
    intervention_type: str,
    target: str,
    operational_cost: float,
    service_disruption: float,
    description: str | None = None,
) -> Intervention:
    existing = (
        db.query(Intervention)
        .filter(
            Intervention.intervention_type == intervention_type,
            Intervention.target == target,
        )
        .order_by(Intervention.id.desc())
        .first()
    )
    if existing is not None:
        return existing

    record = Intervention(
        name=name[:100],
        intervention_type=intervention_type[:100],
        target=target[:255],
        operational_cost=float(operational_cost),
        service_disruption=float(service_disruption),
        description=description,
    )
    db.add(record)
    db.flush()
    return record


def persist_forecast_trajectory(result: dict[str, Any]) -> dict[str, int] | None:
    """Persist a generated H1-H12 forecast into predictions and attack_trajectories.

    Returns ``{"prediction_id": ..., "trajectory_id": ...}`` on success, or
    ``None`` if database persistence is unavailable.
    """
    db = SessionLocal()
    try:
        raw_ts = result.get("current_timestamp")
        pred_dt = _to_naive_utc(float(raw_ts) if isinstance(raw_ts, (int, float)) else None)
        trajectory = result.get("trajectory", [])
        summary = result.get("trajectory_summary", {})
        peak_prob = float(summary.get("peak_attack_probability", 0.0) or 0.0)
        peak_horizon = int(summary.get("peak_horizon") or (len(trajectory) if trajectory else 1))

        predicted_class = "BENIGN"
        if trajectory and 1 <= peak_horizon <= len(trajectory):
            predicted_class = str(trajectory[peak_horizon - 1].get("attack_category", "BENIGN"))
        elif summary.get("category_transition"):
            predicted_class = str(summary["category_transition"][-1])

        transitions = summary.get("category_transition", [])
        attack_stage = " -> ".join(str(item) for item in transitions) if transitions else predicted_class

        prediction = Prediction(
            state_id=_find_matching_state_id(db, pred_dt),
            prediction_time=pred_dt,
            horizon=len(trajectory) or 12,
            predicted_class=predicted_class[:100],
            probability=peak_prob,
            model_name="LSTMWorldModel+DeltaLSTM",
            model_version="1.0.0",
            explanation=result.get("explanation"),
        )
        db.add(prediction)
        db.flush()

        attack_trajectory = AttackTrajectory(
            prediction_id=prediction.id,
            trajectory_index=0,
            probability=peak_prob,
            trajectory={
                "current_timestamp": raw_ts,
                "trajectory_summary": summary,
                "horizons": trajectory,
            },
            attack_stage=attack_stage[:100],
        )
        db.add(attack_trajectory)
        db.commit()
        db.refresh(prediction)
        db.refresh(attack_trajectory)
        return {
            "prediction_id": prediction.id,
            "trajectory_id": attack_trajectory.id,
        }
    except Exception as exc:
        db.rollback()
        logger.debug("Skipping forecast DB persistence: %s", exc)
        return None
    finally:
        db.close()


def persist_simulation_result(
    *,
    intervention_id_name: str,
    intervention_type: str,
    target: Any,
    operational_cost: float,
    service_disruption: float,
    description: str | None,
    baseline_risk: float,
    simulated_risk: float,
    risk_reduction: float,
    defense_score: float | None = None,
    simulated_state: dict[str, Any] | None = None,
) -> dict[str, int] | None:
    """Persist one counterfactual simulation and its intervention definition."""
    db = SessionLocal()
    try:
        interv = _get_or_create_intervention(
            db,
            name=intervention_id_name,
            intervention_type=intervention_type,
            target=str(target),
            operational_cost=operational_cost,
            service_disruption=service_disruption,
            description=description,
        )
        computed_score = (
            float(defense_score)
            if defense_score is not None
            else float(risk_reduction) - float(operational_cost) - float(service_disruption)
        )
        sim = SimulationResult(
            intervention_id=interv.id,
            baseline_risk=float(baseline_risk),
            simulated_risk=float(simulated_risk),
            risk_reduction=float(risk_reduction),
            defense_score=round(computed_score, 6),
            simulated_state=simulated_state,
        )
        db.add(sim)
        db.commit()
        db.refresh(sim)
        return {
            "intervention_id": interv.id,
            "simulation_id": sim.id,
        }
    except Exception as exc:
        db.rollback()
        logger.debug("Skipping simulation DB persistence: %s", exc)
        return None
    finally:
        db.close()


def persist_compare_results(
    results: list[dict[str, Any]],
    timestamp: float | int | None = None,
) -> list[int]:
    """Persist a batch of compared/evaluated counterfactual options in one transaction."""
    db = SessionLocal()
    created_ids: list[int] = []
    try:
        created_rows: list[SimulationResult] = []
        for item in results:
            if not item.get("available", True):
                continue

            interv_info = item.get("intervention", {})
            summary = item.get("summary", item)

            itype = str(interv_info.get("type", item.get("intervention_type", "NO_ACTION")))
            target = str(interv_info.get("target", 0))
            name = str(interv_info.get("id", f"{itype.lower()}_{target}"))
            op_cost = float(summary.get("operational_cost", 0.0) or 0.0)
            disrup_cost = float(summary.get("service_disruption_cost", 0.0) or 0.0)
            risk_red = float(summary.get("risk_reduction", 0.0) or 0.0)
            red_pct = float(summary.get("risk_reduction_percentage", 0.0) or 0.0)
            baseline_risk = summary.get("baseline_risk")
            cf_risk = summary.get("counterfactual_risk")
            if baseline_risk is None and red_pct > 0.0:
                baseline_val = round(risk_red / (red_pct / 100.0), 6)
                cf_val = round(baseline_val - risk_red, 6)
            else:
                baseline_val = float(baseline_risk or 0.0)
                cf_val = float(cf_risk or 0.0)
            defense_score = float(
                summary.get("defense_score", risk_red - op_cost - disrup_cost)
            )

            interv = _get_or_create_intervention(
                db,
                name=name,
                intervention_type=itype,
                target=target,
                operational_cost=op_cost,
                service_disruption=disrup_cost,
                description=interv_info.get("description"),
            )
            sim = SimulationResult(
                intervention_id=interv.id,
                baseline_risk=baseline_val,
                simulated_risk=cf_val,
                risk_reduction=risk_red,
                defense_score=defense_score,
                simulated_state={
                    "timestamp": timestamp,
                    "risk_reduction_percentage": summary.get("risk_reduction_percentage"),
                    "graph_impact": item.get("graph_impact"),
                },
            )
            db.add(sim)
            created_rows.append(sim)

        db.commit()
        for row in created_rows:
            db.refresh(row)
            created_ids.append(row.id)
        return created_ids
    except Exception as exc:
        db.rollback()
        logger.debug("Skipping batch comparison DB persistence: %s", exc)
        return []
    finally:
        db.close()


__all__ = [
    "persist_compare_results",
    "persist_forecast_trajectory",
    "persist_simulation_result",
]
