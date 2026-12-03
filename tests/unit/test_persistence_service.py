"""Unit tests for forecast, trajectory, and simulation PostgreSQL persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from backend.api import counterfactual as counterfactual_api
from backend.api import explain as explain_api
from backend.api import forecast as forecast_api
from backend.models import AttackTrajectory, Intervention, Prediction
from backend.services import persistence as persistence_service


def test_persist_forecast_trajectory_creates_prediction_and_trajectory():
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.order_by.return_value.first.return_value = None

    def _assign_ids(obj):
        if isinstance(obj, Prediction):
            obj.id = 11
        elif isinstance(obj, AttackTrajectory):
            obj.id = 22

    fake_db.add.side_effect = _assign_ids

    sample_result = {
        "current_timestamp": 1499446500.0,
        "trajectory": [
            {"horizon": h, "attack_category": "PortScan" if h == 7 else "BENIGN"}
            for h in range(1, 13)
        ],
        "trajectory_summary": {
            "peak_attack_probability": 0.459687,
            "peak_horizon": 7,
            "category_transition": ["BENIGN", "PortScan"],
        },
        "explanation": {"summary": "PortScan trajectory detected."},
    }

    with patch.object(persistence_service, "SessionLocal", return_value=fake_db):
        ids = persistence_service.persist_forecast_trajectory(sample_result)

    assert ids == {"prediction_id": 11, "trajectory_id": 22}
    fake_db.commit.assert_called_once()


def test_persist_simulation_and_compare_results():
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.order_by.return_value.first.return_value = None
    next_id = {"interv": 1, "sim": 100}

    def _assign(obj):
        if isinstance(obj, Intervention):
            obj.id = next_id["interv"]
            next_id["interv"] += 1
        else:
            obj.id = next_id["sim"]
            next_id["sim"] += 1

    fake_db.add.side_effect = _assign

    with patch.object(persistence_service, "SessionLocal", return_value=fake_db):
        single = persistence_service.persist_simulation_result(
            intervention_id_name="block_port_80",
            intervention_type="BLOCK_PORT",
            target=80,
            operational_cost=0.2,
            service_disruption=0.3,
            description="Block port 80",
            baseline_risk=0.8,
            simulated_risk=0.2,
            risk_reduction=0.6,
        )
        batch = persistence_service.persist_compare_results(
            [
                {
                    "intervention": {"type": "BLOCK_SOURCE", "target": "192.168.10.15"},
                    "available": True,
                    "risk_reduction": 0.4,
                    "risk_reduction_percentage": 50.0,
                    "operational_cost": 0.15,
                    "service_disruption_cost": 0.10,
                    "defense_score": 0.15,
                },
                {
                    "intervention": {"type": "BLOCK_PORT", "target": None},
                    "available": False,
                },
            ],
            timestamp=1499446500.0,
        )

    assert single == {"intervention_id": 1, "simulation_id": 100}
    assert batch == [101]


def test_forecast_and_explain_query_routes_handle_found_and_404():
    fake_db = MagicMock()
    pred = Prediction(
        id=5,
        state_id=None,
        prediction_time=datetime.now(timezone.utc),
        horizon=12,
        predicted_class="PortScan",
        probability=0.75,
        model_name="LSTMWorldModel+DeltaLSTM",
        model_version="1.0.0",
        explanation={"summary": "Test explanation"},
        created_at=datetime.now(timezone.utc),
    )
    traj = AttackTrajectory(
        id=9,
        prediction_id=5,
        trajectory_index=0,
        probability=0.75,
        trajectory={"horizons": []},
        attack_stage="PortScan",
        created_at=datetime.now(timezone.utc),
    )

    fake_db.query.return_value.filter.return_value.first.return_value = pred
    fake_db.query.return_value.filter.return_value.order_by.return_value.first.return_value = traj

    forecast_resp = forecast_api.get_forecast_by_id(5, db=fake_db)
    assert forecast_resp["prediction_id"] == 5
    assert forecast_resp["trajectory_id"] == 9

    explain_resp = explain_api.get_prediction_explanation(5, db=fake_db)
    assert explain_resp["prediction_id"] == 5
    assert explain_resp["explanation"]["summary"] == "Test explanation"

    fake_db.query.return_value.filter.return_value.first.return_value = None
    with pytest.raises(HTTPException) as exc_f:
        forecast_api.get_forecast_by_id(999, db=fake_db)
    assert exc_f.value.status_code == 404

    with pytest.raises(HTTPException) as exc_e:
        explain_api.get_prediction_explanation(999, db=fake_db)
    assert exc_e.value.status_code == 404

    fake_db.query.return_value.count.return_value = 1
    fake_db.query.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = [traj]
    traj_list = counterfactual_api.list_trajectories(limit=10, offset=0, db=fake_db)
    assert traj_list["total"] == 1
    assert traj_list["trajectories"][0]["trajectory_id"] == 9
