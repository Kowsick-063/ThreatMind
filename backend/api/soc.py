"""Real-time SOC end-to-end orchestration and timestamp discovery endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.artifacts import require_artifact
from counterfactual import rollout as rollout_module
from counterfactual.graph_simulator import get_graph_dataset
from models.world_model.create_sequences import SEQUENCE_LENGTH, WINDOW_SECONDS
from soc.soc_orchestrator import run_soc_analysis

router = APIRouter(prefix="/api/soc", tags=["SOC"])


class SocAnalyzeRequest(BaseModel):
    """Input payload for end-to-end SOC analysis."""

    timestamp: float = Field(
        ...,
        description="Unix timestamp (seconds) of the network state to execute end-to-end SOC analysis for.",
    )


def _find_contiguous_valid_indices(
    timestamps: np.ndarray,
    sequence_length: int = SEQUENCE_LENGTH,
    window_seconds: float = float(WINDOW_SECONDS),
) -> np.ndarray:
    """Return row indices whose preceding sequence_length-1 steps are contiguous."""
    if len(timestamps) < sequence_length:
        return np.array([], dtype=np.int64)

    step_diffs = np.diff(timestamps)
    valid_steps = (step_diffs == window_seconds).astype(np.int64)
    required_steps = sequence_length - 1
    if required_steps == 0:
        return np.arange(len(timestamps), dtype=np.int64)

    window_sums = np.convolve(
        valid_steps,
        np.ones(required_steps, dtype=np.int64),
        mode="valid",
    )
    matching_starts = np.flatnonzero(window_sums == required_steps)
    return matching_starts + required_steps


def _has_nearby_graph_snapshot(
    timestamp: float,
    sorted_graph_timestamps: np.ndarray | None,
    tolerance_seconds: float = 30.0,
) -> bool:
    """Check in O(log N) whether any graph snapshot lies within tolerance."""
    if sorted_graph_timestamps is None or len(sorted_graph_timestamps) == 0:
        return False

    pos = int(np.searchsorted(sorted_graph_timestamps, timestamp))
    if pos < len(sorted_graph_timestamps) and abs(float(sorted_graph_timestamps[pos]) - timestamp) <= tolerance_seconds:
        return True
    if pos > 0 and abs(float(sorted_graph_timestamps[pos - 1]) - timestamp) <= tolerance_seconds:
        return True
    return False


@router.get("/timestamps")
def list_valid_timestamps(
    limit: Annotated[int, Query(ge=1, le=5000)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
    attack_label: Annotated[str | None, Query(description="Optional attack_label filter (e.g. BENIGN, PortScan, DDoS, Bot).")] = None,
    attack_only: Annotated[bool, Query(description="If true, return only timestamps labeled as attacks.")] = False,
    source: Annotated[str, Query(description="Timestamp source: 'all', 'live', or 'dataset'.")] = "all",
) -> dict[str, Any]:
    """List valid analysis timestamps that have a contiguous 60-state (5-minute) history."""
    from preprocessing.ingestion.live_stream import live_stream_manager

    normalized_source = source.strip().lower()
    if normalized_source not in {"all", "live", "dataset"}:
        raise HTTPException(
            status_code=422,
            detail={"error": f"Invalid source '{source}'. Allowed: all, live, dataset."},
        )

    normalized_filter = attack_label.strip().lower() if attack_label else None
    filtered_entries: list[dict[str, Any]] = []

    if normalized_source in {"all", "live"}:
        for entry in reversed(live_stream_manager.list_timestamps()):
            row_label = entry.get("attack_label")
            row_is_attack = entry.get("is_attack")
            if attack_only and row_is_attack != 1:
                continue
            if normalized_filter is not None and (row_label or "").strip().lower() != normalized_filter:
                continue
            filtered_entries.append(entry)

    states_path = rollout_module._HISTORICAL_STATES_PATH
    if normalized_source in {"all", "dataset"}:
        if not states_path.exists():
            if normalized_source == "dataset" or not filtered_entries:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": f"Historical state dataset not found: {states_path}.",
                        "available": False,
                    },
                )
        else:
            require_artifact("historical_labeled_states")
            df = pd.read_csv(states_path)
            if "timestamp" not in df.columns:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "Historical state dataset is missing 'timestamp' column.", "available": False},
                )

            df = df.sort_values("timestamp").reset_index(drop=True)
            timestamps = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(timestamps)
            if not np.all(valid_mask):
                df = df.loc[valid_mask].reset_index(drop=True)
                timestamps = timestamps[valid_mask]

            valid_indices = _find_contiguous_valid_indices(timestamps)

            sorted_graph_ts: np.ndarray | None = None
            try:
                graph_dataset = get_graph_dataset()
                raw_graph_ts = np.asarray(graph_dataset.arrays["snapshot__timestamps"], dtype=np.float64)
                if len(raw_graph_ts) > 0:
                    sorted_graph_ts = np.sort(raw_graph_ts)
            except FileNotFoundError:
                sorted_graph_ts = None

            has_attack_label = "attack_label" in df.columns
            has_is_attack = "is_attack" in df.columns

            for idx in valid_indices.tolist():
                row_label = str(df.at[idx, "attack_label"]) if has_attack_label else None
                row_is_attack = int(df.at[idx, "is_attack"]) if has_is_attack else None

                if attack_only:
                    if has_is_attack and row_is_attack != 1:
                        continue
                    if not has_is_attack and has_attack_label and (row_label or "").upper() == "BENIGN":
                        continue

                if normalized_filter is not None:
                    if not has_attack_label or (row_label or "").strip().lower() != normalized_filter:
                        continue

                ts_val = float(timestamps[idx])
                filtered_entries.append({
                    "timestamp": ts_val,
                    "iso_time": datetime.fromtimestamp(ts_val, tz=timezone.utc).isoformat(),
                    "attack_label": row_label,
                    "is_attack": row_is_attack,
                    "graph_available": _has_nearby_graph_snapshot(ts_val, sorted_graph_ts),
                    "source": "dataset",
                })

    total = len(filtered_entries)
    page = filtered_entries[offset:offset + limit]

    return {
        "available": True,
        "total": total,
        "limit": limit,
        "offset": offset,
        "timestamps": page,
    }


@router.post("/analyze")
def analyze_soc(request: SocAnalyzeRequest) -> dict[str, Any]:
    """Execute complete ThreatMind pipeline and return structured SOC response.

    Orchestrates:
      1. Historical 60-state sequence retrieval
      2. 26-feature network state evaluation
      3. Graph snapshot inspection
      4. H1-H12 attack trajectory forecasting
      5. Trajectory risk analysis
      6. MITRE ATT&CK evidence mapping
      7. Counterfactual simulation of 7 interventions
      8. Defense score ranking and recommendation
      9. Structured tiered SOC response
    """
    try:
        return run_soc_analysis(timestamp=request.timestamp)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": str(exc),
                "message": "Contiguous historical sequence or snapshot unavailable for timestamp.",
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


__all__ = ["router"]
