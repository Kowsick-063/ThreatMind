"""Attack trajectory forecasting and persisted prediction history endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AttackTrajectory, Prediction
from backend.services.persistence import persist_forecast_trajectory
from forecasting.trajectory import generate_attack_trajectory

router = APIRouter(prefix="/api/forecast", tags=["Forecasting"])


class ForecastTrajectoryRequest(BaseModel):
    """Input payload for trajectory forecasting."""

    timestamp: float = Field(
        ...,
        description=(
            "Unix timestamp (seconds) of the current state. "
            "Requires a contiguous 60-state (5-minute) historical sequence in the dataset."
        ),
    )


def _serialize_prediction(
    prediction: Prediction,
    trajectory_record: AttackTrajectory | None = None,
) -> dict[str, Any]:
    return {
        "prediction_id": prediction.id,
        "state_id": prediction.state_id,
        "prediction_time": prediction.prediction_time,
        "horizon": prediction.horizon,
        "predicted_class": prediction.predicted_class,
        "probability": prediction.probability,
        "model_name": prediction.model_name,
        "model_version": prediction.model_version,
        "explanation": prediction.explanation,
        "created_at": prediction.created_at,
        "trajectory_id": trajectory_record.id if trajectory_record is not None else None,
        "attack_stage": trajectory_record.attack_stage if trajectory_record is not None else None,
        "trajectory": trajectory_record.trajectory if trajectory_record is not None else None,
    }


@router.post("/trajectory")
def forecast_trajectory(request: ForecastTrajectoryRequest) -> dict[str, Any]:
    """Generate a structured H1-H12 attack trajectory fusing ThreatMind models.

    Integrates:
      - Production LSTM world model (absolute state rollout)
      - Delta-LSTM world model (change signal rollout)
      - AttackProbabilityModel + 12 horizon-specific Platt calibrators
      - AttackCategoryEstimator
      - MITRE ATT&CK technique evidence mapper

    Requires a contiguous 60-state history ending at the requested timestamp.
    If unavailable or if temporal gaps exist, returns HTTP 422 with explicit error details.
    """
    try:
        result = generate_attack_trajectory(current_timestamp=request.timestamp)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": str(exc),
                "message": "Contiguous historical sequence unavailable for the requested timestamp.",
                "available": False,
                "timestamp": request.timestamp,
            },
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": str(exc),
                "available": False,
            },
        ) from exc

    persisted = persist_forecast_trajectory(result)
    if persisted is not None:
        result["prediction_id"] = persisted["prediction_id"]
        result["trajectory_id"] = persisted["trajectory_id"]

    return result


@router.get("/history")
def list_forecast_history(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    predicted_class: Annotated[str | None, Query(description="Optional predicted class filter (BENIGN, Bot, PortScan, DDoS).")] = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List persisted forecast predictions and their trajectory IDs, newest first."""
    query = db.query(Prediction)
    if predicted_class:
        query = query.filter(Prediction.predicted_class == predicted_class.strip())

    total = query.count()
    predictions = (
        query.order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    pred_ids = [p.id for p in predictions]
    trajectories_by_pred: dict[int, AttackTrajectory] = {}
    if pred_ids:
        traj_rows = (
            db.query(AttackTrajectory)
            .filter(AttackTrajectory.prediction_id.in_(pred_ids))
            .all()
        )
        for tr in traj_rows:
            if tr.prediction_id is not None and tr.prediction_id not in trajectories_by_pred:
                trajectories_by_pred[tr.prediction_id] = tr

    return {
        "total": total,
        "count": len(predictions),
        "limit": limit,
        "offset": offset,
        "predictions": [
            {
                "prediction_id": p.id,
                "trajectory_id": trajectories_by_pred[p.id].id if p.id in trajectories_by_pred else None,
                "state_id": p.state_id,
                "prediction_time": p.prediction_time,
                "horizon": p.horizon,
                "predicted_class": p.predicted_class,
                "probability": p.probability,
                "attack_stage": trajectories_by_pred[p.id].attack_stage if p.id in trajectories_by_pred else None,
                "model_name": p.model_name,
                "model_version": p.model_version,
                "created_at": p.created_at,
            }
            for p in predictions
        ],
    }


@router.get("/{prediction_id}")
def get_forecast_by_id(
    prediction_id: int,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retrieve a persisted forecast prediction and its full H1-H12 trajectory by ID."""
    prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if prediction is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Prediction '{prediction_id}' not found."},
        )
    trajectory_record = (
        db.query(AttackTrajectory)
        .filter(AttackTrajectory.prediction_id == prediction.id)
        .order_by(AttackTrajectory.id.desc())
        .first()
    )
    return _serialize_prediction(prediction, trajectory_record)


__all__ = ["router"]
