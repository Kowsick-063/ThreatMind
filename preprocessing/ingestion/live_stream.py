"""Real-time network stream ingestion and 5-second window aggregation for ThreatMind.

Supports three live ingestion modes:
  1. ``interface`` — Live packet capture via Scapy AsyncSniffer (requires Npcap/root privileges).
  2. ``replay``    — Real-time paced streaming from a PCAP file or labeled temporal states CSV.
  3. ``push``      — Direct HTTP/API ingestion of packet or flow batches via ``POST /api/stream/ingest``.

Every closed 5-second window:
  - Computes the 26-feature network state via ``calculate_network_state``
  - Builds a ``GraphSnapshot`` via ``build_graph_snapshot``
  - Stores both in an in-memory sliding ring buffer for O(1) 60-state rollout & graph queries
  - Persists ``NetworkState`` and ``NetworkSession`` rows to PostgreSQL
  - Optionally executes ``run_soc_analysis`` once 60 contiguous states are available
  - Broadcasts updates to subscribed WebSocket clients
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
import ipaddress
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from backend.database import SessionLocal
from backend.models import NetworkSession, NetworkState
from counterfactual.graph_interventions import GraphSnapshotData
from graph.graph_builder import build_graph_snapshot
from graph_experiment.dataset import (
    GRAPH_FEATURE_NAMES,
    LABEL_TO_ID,
    _numeric,
    _snapshot_arrays,
)
from models.world_model.create_sequences import FEATURES, SEQUENCE_LENGTH, WINDOW_SECONDS
from models.world_model.feature_schema import (
    feature_vector_from_mapping,
    validate_state_sequence,
    validate_state_values,
    validate_timestamps,
)
from preprocessing.ingestion.dpkt_temporal_flow_builder import create_flow_key
from preprocessing.temporal.packet_schema import validate_packet_record
from preprocessing.temporal.network_state_builder import calculate_network_state

logger = logging.getLogger(__name__)

_GRAPH_SNAPSHOT_KEY = "_graph_snapshot"


def _snap_window_start(timestamp: float, window_seconds: int = WINDOW_SECONDS) -> float:
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")
    value = float(timestamp)
    if not math.isfinite(value):
        raise ValueError("Window timestamp must be finite.")
    return float(math.floor(value / window_seconds) * window_seconds)


def _snapshot_to_data(
    snapshot_dict: dict[str, Any],
    default_timestamp: float,
) -> GraphSnapshotData:
    """Convert a serialized GraphSnapshot dictionary into GraphSnapshotData tensors."""
    node_ids, node_values, edge_index, edge_values = _snapshot_arrays(snapshot_dict)
    raw_gf = snapshot_dict.get("graph_features", {})
    graph_features = np.asarray(
        [_numeric(raw_gf[name], feature_name=f"graph.{name}") for name in GRAPH_FEATURE_NAMES],
        dtype=np.float32,
    )
    attack_label = snapshot_dict.get("attack_label")
    label_id = LABEL_TO_ID.get(str(attack_label), 0) if attack_label else 0
    is_attack = int(snapshot_dict.get("is_attack") or 0)
    return GraphSnapshotData(
        timestamp=float(snapshot_dict.get("timestamp", default_timestamp)),
        is_attack=is_attack,
        label=label_id,
        node_ids=node_ids,
        node_features=node_values,
        edge_index=edge_index,
        edge_features=edge_values,
        graph_features=graph_features,
    )


def _scapy_packet_to_record(packet: Any, previous_timestamp: float | None) -> tuple[dict[str, Any] | None, float | None]:
    """Convert a Scapy packet into the normalized ThreatMind packet record."""
    try:
        from scapy.layers.inet import IP, TCP, UDP
    except Exception:
        return None, previous_timestamp

    if not packet.haslayer(IP):
        return None, previous_timestamp

    ip_layer = packet[IP]
    ts = float(getattr(packet, "time", time.time()))
    iat = 0.0 if previous_timestamp is None else max(0.0, ts - previous_timestamp)

    flags = getattr(ip_layer, "flags", 0)
    frag_offset = int(getattr(ip_layer, "frag", 0) or 0)
    mf_flag = bool(int(flags) & 0x1) if isinstance(flags, int) else ("MF" in str(flags))
    ip_fragmented = int(mf_flag or frag_offset > 0)

    record: dict[str, Any] = {
        "timestamp": ts,
        "source_ip": str(ip_layer.src),
        "destination_ip": str(ip_layer.dst),
        "protocol": int(getattr(ip_layer, "proto", 0) or 0),
        "source_port": None,
        "destination_port": None,
        "packet_length": int(len(packet)),
        "tcp_flags": None,
        "ttl": int(getattr(ip_layer, "ttl", 64) or 0),
        "tcp_window_size": 0,
        "payload_size": 0,
        "ip_fragmented": ip_fragmented,
        "iat": iat,
    }

    if packet.haslayer(TCP):
        tcp = packet[TCP]
        record["source_port"] = int(tcp.sport)
        record["destination_port"] = int(tcp.dport)
        record["tcp_flags"] = int(tcp.flags)
        record["tcp_window_size"] = int(getattr(tcp, "window", 0) or 0)
        record["payload_size"] = int(len(tcp.payload)) if getattr(tcp, "payload", None) is not None else 0
    elif packet.haslayer(UDP):
        udp = packet[UDP]
        record["source_port"] = int(udp.sport)
        record["destination_port"] = int(udp.dport)
        record["payload_size"] = int(len(udp.payload)) if getattr(udp, "payload", None) is not None else 0

    return record, ts


def list_network_interfaces() -> list[dict[str, Any]]:
    """Return available capture interfaces on the host (best-effort)."""
    try:
        from scapy.all import conf, get_if_list

        interfaces: list[dict[str, Any]] = []
        if hasattr(conf, "ifaces") and conf.ifaces:
            for iface in conf.ifaces.values():
                interfaces.append({
                    "name": str(getattr(iface, "name", "")),
                    "description": str(getattr(iface, "description", "")),
                    "ip": str(getattr(iface, "ip", "") or ""),
                })
        else:
            for name in get_if_list():
                interfaces.append({"name": str(name), "description": str(name), "ip": ""})
        return interfaces
    except Exception as exc:
        return [{"name": "", "description": f"Scapy interface enumeration unavailable: {exc}", "ip": ""}]


class LiveWindowAggregator:
    """Thread-safe 5-second flow & packet aggregator producing ThreatMind states."""

    def __init__(self, window_seconds: int = WINDOW_SECONDS) -> None:
        self.window_seconds = int(window_seconds)
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self._lock = threading.RLock()
        self.current_window: float | None = None
        self._flows: dict[Any, dict[str, Any]] = {}
        self._previous_packet_ts: float | None = None
        self._input_mode: str | None = None
        self.total_packets = 0
        self.total_flows = 0

    def validate_packet_batch(self, packets: list[dict[str, Any]]) -> None:
        """Validate a whole packet batch before mutating live aggregation state."""
        with self._lock:
            if self._input_mode == "flow":
                raise ValueError("A live stream cannot mix packet and pre-aggregated flow inputs.")
            previous = self._previous_packet_ts
            current_window = self.current_window
            for index, packet in enumerate(packets):
                try:
                    timestamp = float(packet["timestamp"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Packet {index} has an invalid timestamp.") from error
                if not math.isfinite(timestamp) or timestamp < 0:
                    raise ValueError(f"Packet {index} timestamp must be finite and non-negative.")
                if previous is not None and timestamp < previous:
                    raise ValueError(
                        f"Packet {index} timestamp {timestamp} is out of order after {previous}."
                    )
                expected_iat = 0.0 if previous is None else timestamp - previous
                validate_packet_record(
                    packet,
                    expected_iat=expected_iat,
                    context=f"packet {index}",
                )
                window = _snap_window_start(timestamp, self.window_seconds)
                if current_window is not None and window < current_window:
                    raise ValueError(
                        f"Packet {index} belongs to earlier window {window}; "
                        f"current window is {current_window}."
                    )
                previous = timestamp
                current_window = window

    def validate_flow_batch(self, flows: list[dict[str, Any]]) -> None:
        """Validate all flows against a disposable copy before changing live state."""
        with self._lock:
            probe = LiveWindowAggregator(window_seconds=self.window_seconds)
            probe.current_window = self.current_window
            probe._flows = {
                key: dict(flow) for key, flow in self._flows.items()
            }
            probe._input_mode = self._input_mode
            for flow in flows:
                probe.add_flow(flow)

    def reset(self) -> None:
        with self._lock:
            self.current_window = None
            self._flows = {}
            self._previous_packet_ts = None
            self._input_mode = None
            self.total_packets = 0
            self.total_flows = 0

    def _finalize_current(self) -> tuple[float, list[dict[str, Any]]]:
        assert self.current_window is not None
        finalized: list[dict[str, Any]] = []
        for flow in self._flows.values():
            flow_copy = dict(flow)
            flow_copy["duration"] = max(0.0, float(flow_copy["end_time"]) - float(flow_copy["start_time"]))
            finalized.append(flow_copy)
        window_ts = self.current_window
        self._flows = {}
        return window_ts, finalized

    def add_packet(self, packet: dict[str, Any]) -> list[tuple[float, list[dict[str, Any]]]]:
        """Add one normalized packet record and return any newly closed windows."""
        closed: list[tuple[float, list[dict[str, Any]]]] = []
        with self._lock:
            if self._input_mode == "flow":
                raise ValueError("A live stream cannot mix packet and pre-aggregated flow inputs.")
            try:
                ts = float(packet["timestamp"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Packet timestamp must be finite and non-negative.") from error
            if not math.isfinite(ts) or ts < 0:
                raise ValueError("Packet timestamp must be finite and non-negative.")
            if self._previous_packet_ts is not None and ts < self._previous_packet_ts:
                raise ValueError(
                    f"Packet timestamp {ts} is out of order after {self._previous_packet_ts}."
                )
            expected_iat = (
                0.0
                if self._previous_packet_ts is None
                else ts - self._previous_packet_ts
            )
            pkt_record = validate_packet_record(
                packet,
                expected_iat=expected_iat,
                context="live packet",
            )
            win = _snap_window_start(ts, self.window_seconds)
            if self.current_window is None:
                self.current_window = win
            elif win > self.current_window:
                closed.extend(self._advance_windows_locked(win))
            elif win < self.current_window:
                raise ValueError(
                    f"Packet for window {win} arrived after window {self.current_window}."
                )
            self._input_mode = "packet"
            self._previous_packet_ts = ts
            key = create_flow_key(pkt_record)
            if key not in self._flows:
                self._flows[key] = {
                    "source_ip": pkt_record["source_ip"],
                    "destination_ip": pkt_record["destination_ip"],
                    "source_port": pkt_record["source_port"],
                    "destination_port": pkt_record["destination_port"],
                    "protocol": pkt_record["protocol"],
                    "start_time": ts,
                    "end_time": ts,
                    "packets": 0,
                    "bytes": 0,
                    "tcp_flags": set(),
                    "packet_features": [],
                }
                self.total_flows += 1

            flow = self._flows[key]
            flow["packets"] += 1
            flow["bytes"] += pkt_record["packet_length"]
            flow["end_time"] = max(float(flow["end_time"]), ts)
            flow["packet_features"].append({
                "packet_length": pkt_record["packet_length"],
                "ttl": pkt_record["ttl"],
                "tcp_window_size": pkt_record["tcp_window_size"],
                "payload_size": pkt_record["payload_size"],
                "ip_fragmented": pkt_record["ip_fragmented"],
                "iat": pkt_record["iat"],
            })
            if pkt_record["tcp_flags"] is not None:
                flow["tcp_flags"].add(int(pkt_record["tcp_flags"]))
            self.total_packets += 1

        return closed

    def add_flow(self, flow: dict[str, Any]) -> list[tuple[float, list[dict[str, Any]]]]:
        """Add one pre-aggregated flow record and return any newly closed windows."""
        closed: list[tuple[float, list[dict[str, Any]]]] = []
        required_fields = {
            "timestamp",
            "source_ip",
            "destination_ip",
            "protocol",
            "source_port",
            "destination_port",
            "packets",
            "bytes",
            "duration",
            "tcp_flags",
            "packet_features",
        }
        missing = sorted(required_fields - flow.keys())
        if missing:
            raise ValueError(f"Pre-aggregated flow is missing required fields: {missing}.")

        def exact_integer(value: Any, name: str) -> int:
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Pre-aggregated flow {name} must be an integer.") from error
            if not math.isfinite(number) or not number.is_integer():
                raise ValueError(f"Pre-aggregated flow {name} must be an integer.")
            return int(number)

        try:
            ts = float(flow["timestamp"])
            duration = float(flow["duration"])
        except (TypeError, ValueError) as error:
            raise ValueError("Pre-aggregated flow contains invalid numeric fields.") from error
        protocol = exact_integer(flow["protocol"], "protocol")
        pkt_count = exact_integer(flow["packets"], "packet count")
        byte_count = exact_integer(flow["bytes"], "byte count")
        if not math.isfinite(ts) or ts < 0:
            raise ValueError("Pre-aggregated flow timestamp must be finite and non-negative.")
        if protocol < 0 or protocol > 255 or pkt_count < 1 or byte_count < 0:
            raise ValueError("Pre-aggregated flow protocol, packet count, or bytes are invalid.")
        if not math.isfinite(duration) or duration < 0 or duration > self.window_seconds:
            raise ValueError("Pre-aggregated flow duration must fit within its window.")
        for field in ("source_ip", "destination_ip"):
            try:
                address = ipaddress.ip_address(str(flow[field]))
            except ValueError as error:
                raise ValueError(f"Pre-aggregated flow {field} must be a valid IPv4 address.") from error
            if address.version != 4:
                raise ValueError(f"Pre-aggregated flow {field} must be a valid IPv4 address.")
        for field in ("source_port", "destination_port"):
            port = flow[field]
            if port is not None and (not isinstance(port, int) or not 0 <= port <= 65535):
                raise ValueError(f"Pre-aggregated flow {field} must be null or an integer from 0 to 65535.")

        packet_features = flow["packet_features"]
        if not isinstance(packet_features, list) or len(packet_features) != pkt_count:
            raise ValueError(
                "Pre-aggregated flow requires one packet_features record per packet."
            )
        feature_fields = {
            "packet_length",
            "ttl",
            "tcp_window_size",
            "payload_size",
            "ip_fragmented",
            "iat",
        }
        for feature_index, feature in enumerate(packet_features):
            feature_missing = sorted(feature_fields - feature.keys())
            if feature_missing:
                raise ValueError(
                    f"Pre-aggregated flow packet feature {feature_index} is missing "
                    f"fields: {feature_missing}."
                )
            for name, maximum in (
                ("packet_length", None),
                ("ttl", 255),
                ("tcp_window_size", 65535),
                ("payload_size", 65535),
                ("ip_fragmented", 1),
            ):
                value = feature[name]
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError(f"Packet feature {name!r} must be finite numeric data.")
                if value < 0 or (maximum is not None and value > maximum):
                    raise ValueError(f"Packet feature {name!r} is outside its valid domain.")
                if not float(value).is_integer():
                    raise ValueError(f"Packet feature {name!r} must be an integer.")
            iat = feature["iat"]
            if not isinstance(iat, (int, float)) or not math.isfinite(float(iat)) or iat < 0:
                raise ValueError("Packet feature 'iat' must be finite and non-negative.")
            if protocol != 6 and feature["tcp_window_size"] != 0:
                raise ValueError(
                    "Non-TCP pre-aggregated packets must have zero TCP window size."
                )
            if protocol not in {6, 17} and feature["payload_size"] != 0:
                raise ValueError(
                    "Non-TCP/UDP pre-aggregated packets must have zero payload size."
                )
        if sum(int(feature["packet_length"]) for feature in packet_features) != byte_count:
            raise ValueError("Pre-aggregated flow bytes must equal its packet lengths.")

        raw_flags = flow["tcp_flags"]
        if isinstance(raw_flags, (int, float)):
            raw_flags = [raw_flags]
        elif isinstance(raw_flags, str):
            raw_flags = raw_flags.split(",") if raw_flags else []
        if not isinstance(raw_flags, (list, tuple, set)):
            raise ValueError("Pre-aggregated flow tcp_flags must be a sequence of masks.")
        flag_set = set()
        for raw_flag in raw_flags:
            flag = exact_integer(raw_flag, "TCP flag mask")
            if flag < 0 or flag > 255:
                raise ValueError("Pre-aggregated flow TCP flags must be between 0 and 255.")
            flag_set.add(flag)
        if protocol != 6 and flag_set:
            raise ValueError("Non-TCP pre-aggregated flows must have no TCP flag masks.")

        start_ts = float(flow.get("start_time", ts))
        end_ts = float(flow.get("end_time", start_ts + duration))
        if (
            not math.isfinite(start_ts)
            or not math.isfinite(end_ts)
            or start_ts < 0
            or end_ts < start_ts
            or not math.isclose(end_ts - start_ts, duration, rel_tol=1e-6, abs_tol=1e-6)
        ):
            raise ValueError("Pre-aggregated flow start/end timestamps must match duration.")
        win = _snap_window_start(start_ts, self.window_seconds)
        if not math.isclose(ts, start_ts, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Pre-aggregated flow timestamp must match start_time.")
        if _snap_window_start(end_ts, self.window_seconds) != win:
            raise ValueError("Pre-aggregated flow start/end timestamps must share one window.")

        with self._lock:
            if self._input_mode == "packet":
                raise ValueError("A live stream cannot mix packet and pre-aggregated flow inputs.")
            if self.current_window is None:
                self.current_window = win
            elif win > self.current_window:
                closed.extend(self._advance_windows_locked(win))
            elif win < self.current_window:
                raise ValueError(
                    f"Pre-aggregated flow for window {win} arrived after "
                    f"window {self.current_window}."
                )
            key = create_flow_key(flow)
            if key in self._flows:
                raise ValueError(
                    "Duplicate pre-aggregated bidirectional flow in one window; "
                    "combine its packet records before ingestion."
                )
            self._input_mode = "flow"
            self._flows[key] = {
                "source_ip": str(flow["source_ip"]),
                "destination_ip": str(flow["destination_ip"]),
                "source_port": flow["source_port"],
                "destination_port": flow["destination_port"],
                "protocol": protocol,
                "start_time": start_ts,
                "end_time": end_ts,
                "duration": duration,
                "packets": pkt_count,
                "bytes": byte_count,
                "tcp_flags": flag_set,
                "packet_features": [dict(feature) for feature in packet_features],
            }
            self.total_flows += 1
            self.total_packets += pkt_count

        return closed

    def _advance_windows_locked(self, target_window: float) -> list[tuple[float, list[dict[str, Any]]]]:
        closed: list[tuple[float, list[dict[str, Any]]]] = []
        if self.current_window is None:
            self.current_window = target_window
            return closed

        closed.append(self._finalize_current())
        self.current_window = target_window
        return closed

    def flush_until(self, up_to_timestamp: float | None = None) -> list[tuple[float, list[dict[str, Any]]]]:
        """Close the current open window (and optionally advance up to ``up_to_timestamp``)."""
        with self._lock:
            if self.current_window is None:
                return []
            if up_to_timestamp is None:
                closed = [self._finalize_current()]
                self.current_window = None
                return closed

            target_win = _snap_window_start(up_to_timestamp, self.window_seconds)
            if target_win <= self.current_window:
                return []
            return self._advance_windows_locked(target_win)


class LiveStreamManager:
    """Coordinates live capture/replay/push ingestion, persistence, and SOC analysis."""

    def __init__(self, buffer_capacity: int = 360) -> None:
        self._lock = threading.RLock()
        self._buffer: deque[dict[str, Any]] = deque(maxlen=buffer_capacity)
        self._by_timestamp: dict[float, dict[str, Any]] = {}
        self.aggregator = LiveWindowAggregator(window_seconds=WINDOW_SECONDS)

        self.running = False
        self.mode: str | None = None
        self.interface: str | None = None
        self.auto_analyze = True
        self.auto_create_incident = False
        self.replay_speed = 1.0
        self.last_error: str | None = None
        self.latest_analysis: dict[str, Any] | None = None
        self.total_windows_emitted = 0

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._ticker_thread: threading.Thread | None = None
        self._sniffer: Any = None

        self._subscribers_lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    def clear_buffer(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._by_timestamp.clear()
            self.latest_analysis = None
            self.total_windows_emitted = 0
            self.last_error = None
        self.aggregator.reset()

    def register_subscriber(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        with self._subscribers_lock:
            self._subscribers.add((loop, queue))

    def unregister_subscriber(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        with self._subscribers_lock:
            self._subscribers.discard((loop, queue))

    def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        message = {
            "event": event_type,
            "timestamp": time.time(),
            "data": payload,
        }
        with self._subscribers_lock:
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, message)
                except Exception:
                    pass

    def _record_window(
        self,
        window_start: float,
        state_dict: dict[str, float],
        graph_data: GraphSnapshotData | None,
        flows: list[dict[str, Any]],
        attack_label: str | None = None,
        is_attack: int | None = None,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        ts_key = float(window_start)
        state_values = feature_vector_from_mapping(
            state_dict,
            context=f"live network state at {ts_key}",
        )
        entry = {
            "timestamp": ts_key,
            "iso_time": datetime.fromtimestamp(ts_key, tz=timezone.utc).isoformat(),
            "state": {
                feature: float(state_values[index])
                for index, feature in enumerate(FEATURES)
            },
            "graph_snapshot": graph_data,
            "attack_label": attack_label,
            "is_attack": is_attack,
            "flow_count": int(state_values[0]),
            "packet_count": int(state_values[1]),
        }

        with self._lock:
            if ts_key in self._by_timestamp:
                self._by_timestamp[ts_key].update(entry)
            else:
                if len(self._buffer) == self._buffer.maxlen and self._buffer:
                    evicted = self._buffer[0]
                    self._by_timestamp.pop(evicted["timestamp"], None)
                self._buffer.append(entry)
                self._by_timestamp[ts_key] = entry
            self.total_windows_emitted += 1

        if persist_db:
            self._persist_window_to_db(ts_key, entry["state"], graph_data, flows)

        analysis_payload: dict[str, Any] | None = None
        if self.auto_analyze:
            try:
                seq = self.get_sequence(ts_key, sequence_length=SEQUENCE_LENGTH)
            except ValueError:
                seq = None
            if seq is not None:
                try:
                    from soc.soc_orchestrator import run_soc_analysis

                    analysis_payload = run_soc_analysis(timestamp=ts_key)
                    with self._lock:
                        self.latest_analysis = analysis_payload
                    if (
                        self.auto_create_incident
                        and analysis_payload.get("risk", {}).get("risk_level") == "HIGH"
                    ):
                        self._maybe_create_incident(analysis_payload)
                except Exception as exc:
                    logger.warning("Auto SOC analysis skipped/failed at %s: %s", ts_key, exc)

        summary = {
            "timestamp": ts_key,
            "iso_time": entry["iso_time"],
            "flow_count": entry["flow_count"],
            "packet_count": entry["packet_count"],
            "graph_available": graph_data is not None,
            "nodes": len(graph_data.node_ids) if graph_data is not None else 0,
            "edges": len(graph_data.edge_index) if graph_data is not None else 0,
            "windows_buffered": len(self._buffer),
            "sequence_ready": self.has_contiguous_sequence(ts_key),
            "analysis": analysis_payload,
        }
        self._broadcast("window_closed", summary)
        return summary

    def _maybe_create_incident(self, analysis: dict[str, Any]) -> None:
        try:
            from soc.incident_manager import DuplicateIncidentError, create_incident

            incident = create_incident(analysis, initial_status="DETECTED")
            self._broadcast("incident_created", {
                "incident_id": incident["incident_id"],
                "risk_level": incident["risk_level"],
                "peak_attack_probability": incident["peak_attack_probability"],
            })
        except DuplicateIncidentError:
            pass
        except Exception as exc:
            logger.warning("Failed to auto-create incident: %s", exc)

    def _persist_window_to_db(
        self,
        window_start: float,
        state_features: dict[str, float],
        graph_data: GraphSnapshotData | None,
        flows: list[dict[str, Any]],
    ) -> None:
        db = SessionLocal()
        try:
            dt = datetime.fromtimestamp(window_start, tz=timezone.utc).replace(tzinfo=None)
            payload_features: dict[str, Any] = dict(state_features)
            if graph_data is not None:
                payload_features[_GRAPH_SNAPSHOT_KEY] = {
                    "timestamp": graph_data.timestamp,
                    "is_attack": graph_data.is_attack,
                    "label": graph_data.label,
                    "node_ids": graph_data.node_ids,
                    "node_features": graph_data.node_features.tolist(),
                    "edge_index": graph_data.edge_index.tolist(),
                    "edge_features": graph_data.edge_features.tolist(),
                    "graph_features": graph_data.graph_features.tolist(),
                }

            db_state = NetworkState(
                timestamp=dt,
                window_size_seconds=WINDOW_SECONDS,
                node_count=len(graph_data.node_ids) if graph_data is not None else 0,
                edge_count=len(graph_data.edge_index) if graph_data is not None else 0,
                state_features=payload_features,
                anomaly_score=None,
            )
            db.add(db_state)

            # Cap per-window session inserts so volumetric floods don't stall live ingestion.
            for flow in flows[:200]:
                start_dt = datetime.fromtimestamp(float(flow.get("start_time", window_start)), tz=timezone.utc).replace(tzinfo=None)
                end_dt = datetime.fromtimestamp(float(flow.get("end_time", window_start)), tz=timezone.utc).replace(tzinfo=None)
                flags_val = flow.get("tcp_flags")
                flags_str = ",".join(str(f) for f in sorted(flags_val)) if isinstance(flags_val, set) else (str(flags_val) if flags_val is not None else None)
                db.add(NetworkSession(
                    source_ip=str(flow["source_ip"])[:45],
                    destination_ip=str(flow["destination_ip"])[:45],
                    source_port=flow.get("source_port"),
                    destination_port=flow.get("destination_port"),
                    protocol=str(flow.get("protocol", ""))[:20],
                    start_time=start_dt,
                    end_time=end_dt,
                    duration=float(flow.get("duration", 0.0)),
                    packets=int(flow.get("packets", 0)),
                    bytes_transferred=int(flow.get("bytes", 0)),
                    tcp_flags=flags_str[:50] if flags_str else None,
                ))

            db.commit()
        except Exception as exc:
            db.rollback()
            logger.debug("Live DB persistence skipped: %s", exc)
        finally:
            db.close()

    def _emit_closed_windows(
        self,
        closed_windows: list[tuple[float, list[dict[str, Any]]]],
        persist_db: bool = True,
    ) -> list[dict[str, Any]]:
        emitted: list[dict[str, Any]] = []
        for win_ts, flows in closed_windows:
            raw_state = calculate_network_state(win_ts, flows, window_seconds=WINDOW_SECONDS)
            graph_snap = build_graph_snapshot(
                flows=flows,
                window_start=win_ts,
                window_end=win_ts + WINDOW_SECONDS,
            )
            graph_data = _snapshot_to_data(graph_snap.to_dict(), win_ts)
            emitted.append(
                self._record_window(
                    window_start=win_ts,
                    state_dict=raw_state,
                    graph_data=graph_data,
                    flows=flows,
                    persist_db=persist_db,
                )
            )
        return emitted

    def ingest_batch(
        self,
        packets: list[dict[str, Any]] | None = None,
        flows: list[dict[str, Any]] | None = None,
        flush: bool = False,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        """Ingest a batch of packet or flow dicts into live 5-second windows."""
        packet_batch = packets or []
        flow_batch = flows or []
        if packet_batch and flow_batch:
            raise ValueError("Submit packets and pre-aggregated flows in separate batches.")
        closed: list[tuple[float, list[dict[str, Any]]]] = []
        with self.aggregator._lock:
            if packet_batch:
                self.aggregator.validate_packet_batch(packet_batch)
            elif flow_batch:
                self.aggregator.validate_flow_batch(flow_batch)
            for pkt in packet_batch:
                closed.extend(self.aggregator.add_packet(pkt))
            for flow in flow_batch:
                closed.extend(self.aggregator.add_flow(flow))
            if flush:
                closed.extend(self.aggregator.flush_until(None))

        emitted = self._emit_closed_windows(closed, persist_db=persist_db)
        return {
            "packets_accepted": len(packet_batch),
            "flows_accepted": len(flow_batch),
            "windows_emitted": len(emitted),
            "windows": emitted,
            "status": self.status(),
        }

    def flush(self, persist_db: bool = True) -> list[dict[str, Any]]:
        closed = self.aggregator.flush_until(None)
        return self._emit_closed_windows(closed, persist_db=persist_db)

    def has_contiguous_sequence(
        self,
        timestamp: float,
        sequence_length: int = SEQUENCE_LENGTH,
    ) -> bool:
        try:
            self.get_sequence(timestamp, sequence_length=sequence_length)
            return True
        except ValueError:
            return False

    def get_sequence(
        self,
        timestamp: float,
        sequence_length: int = SEQUENCE_LENGTH,
    ) -> np.ndarray | None:
        """Return (sequence_length, 26) float32 array if timestamp is in live buffer.

        Returns None when ``timestamp`` does not exist in the live buffer so callers
        can fall back to the historical dataset or DB. Raises ValueError if ``timestamp``
        exists in the live buffer without enough contiguous 5-second predecessors.
        """
        target = float(timestamp)
        if not math.isfinite(target):
            raise ValueError("Live sequence timestamp must be finite.")
        if sequence_length < 1:
            raise ValueError("sequence_length must be at least 1.")
        with self._lock:
            if target not in self._by_timestamp:
                return None

            ordered = sorted(self._by_timestamp.keys())
            idx = ordered.index(target)
            start_idx = idx - sequence_length + 1
            if start_idx < 0:
                raise ValueError(
                    "Contiguous live sequence unavailable: "
                    f"timestamp={target} has only {idx + 1} buffered states, requires {sequence_length}."
                )

            selected = ordered[start_idx:idx + 1]
            diffs = np.diff(np.asarray(selected, dtype=np.float64))
            invalid = np.flatnonzero(diffs != float(WINDOW_SECONDS))
            if len(invalid) > 0:
                gap_i = int(invalid[0])
                raise ValueError(
                    "Contiguous live sequence unavailable: temporal gap "
                    f"between {selected[gap_i]} and {selected[gap_i + 1]} is "
                    f"{diffs[gap_i]} seconds; expected {WINDOW_SECONDS}.0 seconds."
                )

            rows = [
                feature_vector_from_mapping(
                    self._by_timestamp[ts]["state"],
                    context=f"live state at {ts}",
                )
                for ts in selected
            ]
            return validate_state_sequence(
                np.asarray(rows, dtype=np.float32),
                context="live state history",
                expected_length=sequence_length,
                timestamps=np.asarray(selected, dtype=np.float64),
            ).astype(np.float32)

    def get_graph_snapshot(
        self,
        timestamp: float | None,
        tolerance_seconds: float = 30.0,
    ) -> GraphSnapshotData | None:
        with self._lock:
            if not self._buffer:
                return None
            if timestamp is None:
                for entry in reversed(self._buffer):
                    if entry.get("graph_snapshot") is not None:
                        return entry["graph_snapshot"]
                return None

            target = float(timestamp)
            best_entry: dict[str, Any] | None = None
            best_diff = float("inf")
            for entry in self._buffer:
                if entry.get("graph_snapshot") is None:
                    continue
                diff = abs(entry["timestamp"] - target)
                if diff < best_diff:
                    best_diff = diff
                    best_entry = entry
            if best_entry is not None and best_diff <= tolerance_seconds:
                return best_entry["graph_snapshot"]
            return None

    def list_timestamps(self, sequence_length: int = SEQUENCE_LENGTH) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._by_timestamp.keys())
            entries: list[dict[str, Any]] = []
            for idx, ts in enumerate(ordered):
                entry = self._by_timestamp[ts]
                contiguous = False
                if idx >= sequence_length - 1:
                    window = np.asarray(ordered[idx - sequence_length + 1:idx + 1], dtype=np.float64)
                    contiguous = bool(np.all(np.diff(window) == float(WINDOW_SECONDS)))
                if contiguous:
                    entries.append({
                        "timestamp": ts,
                        "iso_time": entry["iso_time"],
                        "attack_label": entry.get("attack_label"),
                        "is_attack": entry.get("is_attack"),
                        "graph_available": entry.get("graph_snapshot") is not None,
                        "source": "live",
                    })
            return entries

    def _run_ticker(self) -> None:
        while not self._stop_event.wait(timeout=1.0):
            try:
                now_win = _snap_window_start(time.time(), WINDOW_SECONDS)
                if self.aggregator.current_window is not None and now_win > self.aggregator.current_window:
                    closed = self.aggregator.flush_until(time.time())
                    if closed:
                        self._emit_closed_windows(closed, persist_db=True)
            except Exception as exc:
                self.last_error = str(exc)

    def _run_replay(
        self,
        states_file: Path,
        replay_interval_seconds: float,
        start_offset: int,
        seed_history: bool,
    ) -> None:
        try:
            if not states_file.exists():
                raise FileNotFoundError(f"Replay state dataset not found: {states_file}")
            df = pd.read_csv(states_file).reset_index(drop=True)
            if len(df) == 0:
                raise ValueError("Replay dataset is empty.")
            missing_columns = [
                feature for feature in FEATURES if feature not in df.columns
            ]
            missing_required = (
                (["timestamp"] if "timestamp" not in df.columns else [])
                + missing_columns
            )
            if missing_required:
                raise ValueError(
                    f"Replay dataset is missing required columns: "
                    f"{missing_required}."
                )
            timestamps = validate_timestamps(
                pd.to_numeric(df["timestamp"], errors="raise").to_numpy(dtype=np.float64),
                context="replay state timestamps",
            )
            df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="raise")
            validate_state_values(
                df[FEATURES].to_numpy(),
                context="replay network states",
            )
            df["timestamp"] = timestamps

            # Optionally load graph dataset for authentic replay graph snapshots
            graph_lookup_fn = None
            try:
                from counterfactual.graph_simulator import get_graph_dataset

                _ = get_graph_dataset()
                from counterfactual.graph_simulator import get_graph_snapshot_by_timestamp as _get_ds_graph

                graph_lookup_fn = _get_ds_graph
            except Exception:
                graph_lookup_fn = None

            start_idx = max(0, min(start_offset, len(df) - 1))
            if seed_history and start_idx >= SEQUENCE_LENGTH - 1:
                seed_start = start_idx - (SEQUENCE_LENGTH - 1)
                for row_idx in range(seed_start, start_idx):
                    if self._stop_event.is_set():
                        return
                    row = df.iloc[row_idx]
                    ts_val = float(row["timestamp"])
                    state_dict = {f: float(row[f]) for f in FEATURES}
                    graph_data = graph_lookup_fn(ts_val) if graph_lookup_fn else None
                    # Seed quietly without running heavy SOC analysis on every warm-up step
                    was_auto = self.auto_analyze
                    self.auto_analyze = False
                    try:
                        self._record_window(
                            window_start=ts_val,
                            state_dict=state_dict,
                            graph_data=graph_data,
                            flows=[],
                            attack_label=str(row["attack_label"]) if "attack_label" in df.columns else None,
                            is_attack=int(row["is_attack"]) if "is_attack" in df.columns else None,
                            persist_db=False,
                        )
                    finally:
                        self.auto_analyze = was_auto

            for row_idx in range(start_idx, len(df)):
                if self._stop_event.is_set():
                    break
                row = df.iloc[row_idx]
                ts_val = float(row["timestamp"])
                state_dict = {f: float(row[f]) for f in FEATURES}
                graph_data = graph_lookup_fn(ts_val) if graph_lookup_fn else None
                self._record_window(
                    window_start=ts_val,
                    state_dict=state_dict,
                    graph_data=graph_data,
                    flows=[],
                    attack_label=str(row["attack_label"]) if "attack_label" in df.columns else None,
                    is_attack=int(row["is_attack"]) if "is_attack" in df.columns else None,
                    persist_db=True,
                )
                if self._stop_event.wait(timeout=max(0.1, replay_interval_seconds)):
                    break
        except Exception as exc:
            self.last_error = str(exc)
            logger.error("Live replay worker failed: %s", exc)
        finally:
            with self._lock:
                self.running = False
            self._broadcast("stream_status", self.status())

    def start(
        self,
        mode: str = "interface",
        interface: str | None = None,
        auto_analyze: bool = True,
        auto_create_incident: bool = False,
        replay_speed: float = 1.0,
        replay_start_index: int = 3600,
        seed_history: bool = True,
        reset_buffer: bool = False,
    ) -> dict[str, Any]:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in {"interface", "replay", "push"}:
            raise ValueError(f"Unsupported stream mode: '{mode}'. Allowed: interface, replay, push.")

        with self._lock:
            if self.running:
                raise RuntimeError(f"Live stream is already running in '{self.mode}' mode.")
            if reset_buffer:
                self.clear_buffer()

            self._stop_event.clear()
            self.mode = normalized_mode
            self.interface = interface
            self.auto_analyze = auto_analyze
            self.auto_create_incident = auto_create_incident
            self.replay_speed = max(0.1, float(replay_speed))
            self.last_error = None

            if normalized_mode == "interface":
                try:
                    from scapy.all import AsyncSniffer
                except Exception as exc:
                    raise RuntimeError(f"Scapy AsyncSniffer unavailable: {exc}") from exc

                def _on_packet(pkt: Any) -> None:
                    record, _ = _scapy_packet_to_record(
                        pkt,
                        self.aggregator._previous_packet_ts,
                    )
                    if record is None:
                        return
                    closed = self.aggregator.add_packet(record)
                    if closed:
                        self._emit_closed_windows(closed, persist_db=True)

                try:
                    sniffer_kwargs: dict[str, Any] = {
                        "filter": "ip",
                        "prn": _on_packet,
                        "store": False,
                    }
                    if interface:
                        sniffer_kwargs["iface"] = interface
                    self._sniffer = AsyncSniffer(**sniffer_kwargs)
                    self._sniffer.start()
                except Exception as exc:
                    self._sniffer = None
                    raise RuntimeError(
                        f"Failed to start live packet capture (ensure Npcap/administrator privileges): {exc}"
                    ) from exc

                self._ticker_thread = threading.Thread(
                    target=self._run_ticker,
                    name="threatmind-live-ticker",
                    daemon=True,
                )
                self._ticker_thread.start()

            elif normalized_mode == "push":
                self._ticker_thread = threading.Thread(
                    target=self._run_ticker,
                    name="threatmind-push-ticker",
                    daemon=True,
                )
                self._ticker_thread.start()

            elif normalized_mode == "replay":
                from models.world_model.create_sequences import INPUT_FILE

                interval = float(WINDOW_SECONDS) / self.replay_speed
                self._worker_thread = threading.Thread(
                    target=self._run_replay,
                    args=(INPUT_FILE, interval, replay_start_index, seed_history),
                    name="threatmind-live-replay",
                    daemon=True,
                )
                self._worker_thread.start()

            self.running = True

        status_payload = self.status()
        self._broadcast("stream_status", status_payload)
        return status_payload

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            if self._sniffer is not None:
                try:
                    self._sniffer.stop()
                except Exception:
                    pass
                self._sniffer = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        if self._ticker_thread is not None and self._ticker_thread.is_alive():
            self._ticker_thread.join(timeout=2.0)

        self.flush(persist_db=True)

        with self._lock:
            self.running = False
            self._worker_thread = None
            self._ticker_thread = None

        status_payload = self.status()
        self._broadcast("stream_status", status_payload)
        return status_payload

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._buffer[-1] if self._buffer else None
            windows_buffered = len(self._buffer)
            latest_ts = latest["timestamp"] if latest else None
            sequence_ready = (
                self.has_contiguous_sequence(latest_ts)
                if latest_ts is not None
                else False
            )
            return {
                "running": self.running,
                "mode": self.mode,
                "interface": self.interface,
                "window_seconds": WINDOW_SECONDS,
                "required_sequence_length": SEQUENCE_LENGTH,
                "windows_buffered": windows_buffered,
                "windows_needed_for_forecast": max(0, SEQUENCE_LENGTH - windows_buffered),
                "sequence_ready": sequence_ready,
                "total_packets": self.aggregator.total_packets,
                "total_flows": self.aggregator.total_flows,
                "total_windows_emitted": self.total_windows_emitted,
                "last_window_timestamp": latest_ts,
                "last_window_iso": latest["iso_time"] if latest else None,
                "auto_analyze": self.auto_analyze,
                "auto_create_incident": self.auto_create_incident,
                "last_error": self.last_error,
                "has_latest_analysis": self.latest_analysis is not None,
            }

    def latest(self) -> dict[str, Any]:
        with self._lock:
            latest_entry = self._buffer[-1] if self._buffer else None
            graph_snap = latest_entry.get("graph_snapshot") if latest_entry else None
            return {
                "status": self.status(),
                "latest_window": (
                    {
                        "timestamp": latest_entry["timestamp"],
                        "iso_time": latest_entry["iso_time"],
                        "flow_count": latest_entry["flow_count"],
                        "packet_count": latest_entry["packet_count"],
                        "attack_label": latest_entry.get("attack_label"),
                        "is_attack": latest_entry.get("is_attack"),
                        "features": latest_entry["state"],
                        "graph": (
                            {
                                "available": True,
                                "nodes": len(graph_snap.node_ids),
                                "edges": len(graph_snap.edge_index),
                            }
                            if graph_snap is not None
                            else {"available": False}
                        ),
                    }
                    if latest_entry is not None
                    else None
                ),
                "latest_analysis": self.latest_analysis,
            }


live_stream_manager = LiveStreamManager()


__all__ = [
    "LiveStreamManager",
    "LiveWindowAggregator",
    "live_stream_manager",
    "list_network_interfaces",
]
