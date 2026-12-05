"""Real-time stream ingestion REST and WebSocket endpoints for ThreatMind."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, model_validator

from preprocessing.ingestion.live_stream import (
    list_network_interfaces,
    live_stream_manager,
)

router = APIRouter(prefix="/api/stream", tags=["Live Stream"])


class StreamStartRequest(BaseModel):
    """Configuration payload to start live stream ingestion."""

    mode: str = Field(
        default="push",
        description="Ingestion mode: 'interface' (live NIC capture), 'replay' (real-time paced dataset replay), or 'push' (HTTP ingest).",
        examples=["replay"],
    )
    interface: str | None = Field(
        default=None,
        description="Optional network interface name when mode='interface'.",
        examples=[None],
    )
    auto_analyze: bool = Field(
        default=True,
        description="Automatically run run_soc_analysis whenever a 60-state window closes.",
    )
    auto_create_incident: bool = Field(
        default=False,
        description="Automatically create a DETECTED incident if auto-analysis reports HIGH risk.",
    )
    replay_speed: float = Field(
        default=1.0,
        ge=0.1,
        le=50.0,
        description="Playback speed multiplier when mode='replay' (1.0 = 1 window every 5s; 5.0 = every 1s).",
    )
    replay_start_index: int = Field(
        default=3600,
        ge=0,
        description="Starting row index in the labeled dataset when mode='replay'.",
    )
    seed_history: bool = Field(
        default=True,
        description="When mode='replay', pre-seed 59 prior windows so forecasting starts immediately.",
    )
    reset_buffer: bool = Field(
        default=False,
        description="Clear previously buffered live windows before starting.",
    )


class PacketInput(BaseModel):
    """Normalized packet payload for HTTP live ingestion."""

    timestamp: float | None = Field(default=None, description="Unix timestamp in seconds (defaults to current time).")
    source_ip: str = Field(..., min_length=1, examples=["192.168.10.15"])
    destination_ip: str = Field(..., min_length=1, examples=["192.168.10.50"])
    protocol: int = Field(..., ge=0, le=255, examples=[6])
    source_port: int | None = Field(default=None, examples=[51422])
    destination_port: int | None = Field(default=None, examples=[80])
    packet_length: int = Field(..., ge=1, examples=[128])
    tcp_flags: int | None = Field(..., examples=[2])
    ttl: int = Field(..., ge=0, le=255, examples=[64])
    tcp_window_size: int = Field(..., ge=0, le=65535, examples=[8192])
    payload_size: int = Field(..., ge=0, le=65535, examples=[64])
    ip_fragmented: int = Field(..., ge=0, le=1, examples=[0])
    iat: float | None = Field(default=None, ge=0.0)


class PacketFeatureInput(BaseModel):
    """Observed packet-level values required to derive the 26-feature state."""

    packet_length: int = Field(..., ge=1)
    ttl: int = Field(..., ge=0, le=255)
    tcp_window_size: int = Field(..., ge=0, le=65535)
    payload_size: int = Field(..., ge=0, le=65535)
    ip_fragmented: int = Field(..., ge=0, le=1)
    iat: float = Field(..., ge=0.0)


class FlowInput(BaseModel):
    """Pre-aggregated flow plus packet-level observations for that flow."""

    timestamp: float = Field(..., description="Start timestamp of this window-local flow.")
    source_ip: str = Field(..., min_length=1, examples=["192.168.10.15"])
    destination_ip: str = Field(..., min_length=1, examples=["192.168.10.50"])
    protocol: int = Field(..., ge=0, le=255, examples=[6])
    source_port: int | None = Field(default=None, examples=[51422])
    destination_port: int | None = Field(default=None, examples=[80])
    packets: int = Field(..., ge=1, examples=[10])
    bytes: int = Field(..., ge=1, examples=[1200])
    duration: float = Field(..., ge=0.0, le=5.0, examples=[0.25])
    tcp_flags: list[int] | int | str | None = Field(..., examples=[[2, 16]])
    packet_features: list[PacketFeatureInput] = Field(...)

    @model_validator(mode="after")
    def validate_packet_feature_totals(self) -> "FlowInput":
        if len(self.packet_features) != self.packets:
            raise ValueError("packet_features must contain one entry per packet.")
        if sum(item.packet_length for item in self.packet_features) != self.bytes:
            raise ValueError("bytes must equal the sum of packet_features.packet_length.")
        return self


class StreamIngestRequest(BaseModel):
    """Batch of live packets and/or flows pushed into ThreatMind."""

    packets: list[PacketInput] = Field(default_factory=list)
    flows: list[FlowInput] = Field(default_factory=list)
    flush: bool = Field(
        default=False,
        description="If true, immediately close and emit the active 5-second window after ingesting.",
    )

    @model_validator(mode="after")
    def validate_input_mode(self) -> "StreamIngestRequest":
        if self.packets and self.flows:
            raise ValueError("Submit packets and pre-aggregated flows in separate requests.")
        return self


@router.get("/status")
def get_stream_status() -> dict[str, Any]:
    """Return current live stream ingestion status and buffer readiness."""
    return live_stream_manager.status()


@router.get("/interfaces")
def get_interfaces() -> dict[str, Any]:
    """List network interfaces detected on the host for live packet capture."""
    interfaces = list_network_interfaces()
    return {"count": len(interfaces), "interfaces": interfaces}


@router.post("/start")
def start_stream(request: StreamStartRequest) -> dict[str, Any]:
    """Start live stream ingestion ('interface', 'replay', or 'push' mode)."""
    try:
        return live_stream_manager.start(
            mode=request.mode,
            interface=request.interface,
            auto_analyze=request.auto_analyze,
            auto_create_incident=request.auto_create_incident,
            replay_speed=request.replay_speed,
            replay_start_index=request.replay_start_index,
            seed_history=request.seed_history,
            reset_buffer=request.reset_buffer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": str(exc)}) from exc
    except RuntimeError as exc:
        message = str(exc)
        status_code = 409 if "already running" in message.lower() else 503
        raise HTTPException(status_code=status_code, detail={"error": message}) from exc


@router.post("/stop")
def stop_stream() -> dict[str, Any]:
    """Stop active live stream ingestion and flush the current window."""
    return live_stream_manager.stop()


@router.post("/ingest")
def ingest_stream_batch(request: StreamIngestRequest) -> dict[str, Any]:
    """Push live packets or flows into the 5-second temporal window aggregator."""
    import time as _time

    now_ts = _time.time()
    packets: list[dict[str, Any]] = []
    for pkt in request.packets:
        item = pkt.model_dump()
        if item.get("timestamp") is None:
            item["timestamp"] = now_ts
        packets.append(item)

    flows: list[dict[str, Any]] = []
    for flow in request.flows:
        item = flow.model_dump()
        flows.append(item)

    try:
        return live_stream_manager.ingest_batch(
            packets=packets,
            flows=flows,
            flush=request.flush,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": str(exc)}) from exc


@router.post("/flush")
def flush_stream_window() -> dict[str, Any]:
    """Immediately close and emit the currently open 5-second window."""
    emitted = live_stream_manager.flush()
    return {
        "windows_emitted": len(emitted),
        "windows": emitted,
        "status": live_stream_manager.status(),
    }


@router.get("/latest")
def get_latest_stream_snapshot() -> dict[str, Any]:
    """Return the latest closed live window, graph summary, and auto SOC analysis."""
    return live_stream_manager.latest()


@router.websocket("/ws")
async def stream_websocket(websocket: WebSocket) -> None:
    """WebSocket channel pushing live 5-second windows, SOC analyses, and alerts."""
    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
    live_stream_manager.register_subscriber(loop, queue)
    try:
        await websocket.send_json({
            "event": "stream_status",
            "data": live_stream_manager.status(),
        })
        while True:
            try:
                message = await asyncio.wait_for(queue.get(), timeout=15.0)
                await websocket.send_json(message)
            except asyncio.TimeoutError:
                await websocket.send_json({
                    "event": "heartbeat",
                    "data": live_stream_manager.status(),
                })
    except WebSocketDisconnect:
        pass
    finally:
        live_stream_manager.unregister_subscriber(loop, queue)


__all__ = ["router"]
