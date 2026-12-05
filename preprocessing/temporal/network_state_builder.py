import math
from statistics import mean, pstdev

from models.world_model.feature_schema import feature_vector_from_mapping


# TCP flag bit values
TCP_FIN = 1
TCP_SYN = 2
TCP_RST = 4
TCP_PSH = 8
TCP_ACK = 16


def calculate_network_state(
    window_start: float,
    flows: list[dict],
    window_seconds: int = 5,
) -> dict:
    """
    Convert flows from one temporal window
    into a numerical network state.
    """
    try:
        window_start = float(window_start)
    except (TypeError, ValueError) as error:
        raise ValueError("window_start must be a finite timestamp.") from error
    if not math.isfinite(window_start):
        raise ValueError("window_start must be a finite timestamp.")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")

    if not flows:
        state = {
            "timestamp": window_start,
            "window_size_seconds": window_seconds,

            "flow_count": 0,
            "packet_count": 0,
            "byte_count": 0,

            "unique_sources": 0,
            "unique_destinations": 0,
            "unique_ports": 0,

            "syn_count": 0,
            "ack_count": 0,
            "rst_count": 0,
            "fin_count": 0,
            "psh_count": 0,

            "mean_flow_duration": 0.0,
            "mean_packets_per_flow": 0.0,
            "mean_bytes_per_flow": 0.0,

            "packets_per_second": 0.0,
            "bytes_per_second": 0.0,

            "mean_ttl": 0.0,
            "std_ttl": 0.0,
            "mean_tcp_window": 0.0,
            "std_tcp_window": 0.0,
            "mean_payload_size": 0.0,
            "std_payload_size": 0.0,
            "fragment_count": 0,
            "mean_iat": 0.0,
            "std_iat": 0.0,
            "max_iat": 0.0,
        }
        feature_vector_from_mapping(state, context="empty network state")
        return state

    required_flow_fields = {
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
    packet_feature_fields = {
        "packet_length",
        "ttl",
        "tcp_window_size",
        "payload_size",
        "ip_fragmented",
        "iat",
    }

    def finite_value(
        value: object,
        field: str,
        minimum: float,
        maximum: float | None = None,
    ) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{field} must be numeric.") from error
        if not math.isfinite(result) or result < minimum:
            raise ValueError(f"{field} must be finite and at least {minimum}.")
        if maximum is not None and result > maximum:
            raise ValueError(f"{field} must not exceed {maximum}.")
        return result

    validated_flows = []
    for flow_index, flow in enumerate(flows):
        missing = sorted(required_flow_fields - flow.keys())
        if missing:
            raise ValueError(
                f"Flow {flow_index} is missing required fields: {missing}."
            )
        packet_count_value = finite_value(
            flow["packets"], f"Flow {flow_index} packets", 1
        )
        byte_count_value = finite_value(
            flow["bytes"], f"Flow {flow_index} bytes", 0
        )
        if not packet_count_value.is_integer() or not byte_count_value.is_integer():
            raise ValueError(f"Flow {flow_index} packet and byte counts must be integers.")
        protocol = finite_value(
            flow["protocol"],
            f"Flow {flow_index} protocol",
            0,
            255,
        )
        if not protocol.is_integer():
            raise ValueError(f"Flow {flow_index} protocol must be an integer.")
        normalized_ports = {}
        for port_name in ("source_port", "destination_port"):
            port = flow[port_name]
            if port is not None:
                port_value = finite_value(
                    port,
                    f"Flow {flow_index} {port_name}",
                    0,
                    65535,
                )
                if not port_value.is_integer():
                    raise ValueError(f"Flow {flow_index} {port_name} must be an integer.")
                normalized_ports[port_name] = int(port_value)
            else:
                normalized_ports[port_name] = None
        duration = finite_value(
            flow["duration"],
            f"Flow {flow_index} duration",
            0,
            float(window_seconds),
        )
        packet_features = flow["packet_features"]
        if (
            not isinstance(packet_features, list)
            or len(packet_features) != int(packet_count_value)
        ):
            raise ValueError(
                f"Flow {flow_index} requires one packet_features record per packet."
            )
        normalized_features = []
        for feature_index, feature in enumerate(packet_features):
            missing_features = sorted(packet_feature_fields - feature.keys())
            if missing_features:
                raise ValueError(
                    f"Flow {flow_index} packet feature {feature_index} is missing "
                    f"fields: {missing_features}."
                )
            for name, maximum in (
                ("packet_length", None),
                ("ttl", 255),
                ("tcp_window_size", 65535),
                ("payload_size", 65535),
                ("ip_fragmented", 1),
            ):
                value = finite_value(
                    feature[name],
                    f"Flow {flow_index} packet feature {feature_index} {name}",
                    0,
                    maximum,
                )
                if not value.is_integer():
                    raise ValueError(
                        f"Flow {flow_index} packet feature {feature_index} {name} "
                        "must be an integer."
                    )
            iat = finite_value(
                feature["iat"],
                f"Flow {flow_index} packet feature {feature_index} iat",
                0,
            )
            normalized_features.append({
                "packet_length": int(feature["packet_length"]),
                "ttl": int(feature["ttl"]),
                "tcp_window_size": int(feature["tcp_window_size"]),
                "payload_size": int(feature["payload_size"]),
                "ip_fragmented": int(feature["ip_fragmented"]),
                "iat": iat,
            })
        if duration > float(window_seconds):
            raise ValueError(f"Flow {flow_index} duration exceeds its window.")
        if sum(feature["packet_length"] for feature in normalized_features) != int(
            byte_count_value
        ):
            raise ValueError(
                f"Flow {flow_index} byte count does not equal its packet lengths."
            )
        raw_flags = flow["tcp_flags"]
        if isinstance(raw_flags, int):
            raw_flags = [raw_flags]
        if isinstance(raw_flags, str):
            raw_flags = [flag for flag in raw_flags.split(",") if flag]
        if not isinstance(raw_flags, (list, tuple, set)):
            raise ValueError(f"Flow {flow_index} tcp_flags must be a sequence.")
        flags = set()
        for raw_flag in raw_flags:
            flag = finite_value(
                raw_flag,
                f"Flow {flow_index} TCP flag",
                0,
                255,
            )
            if not flag.is_integer():
                raise ValueError(f"Flow {flow_index} TCP flags must be integer masks.")
            flags.add(int(flag))
        if int(protocol) != 6 and flags:
            raise ValueError(f"Flow {flow_index} non-TCP protocols cannot have TCP flags.")
        if int(protocol) != 6 and any(
            feature["tcp_window_size"] != 0
            for feature in normalized_features
        ):
            raise ValueError(
                f"Flow {flow_index} non-TCP packets must contribute zero TCP window size."
            )
        if int(protocol) not in {6, 17} and any(
            feature["payload_size"] != 0
            for feature in normalized_features
        ):
            raise ValueError(
                f"Flow {flow_index} non-TCP/UDP packets must contribute zero payload size."
            )
        validated_flows.append({
            **flow,
            "source_ip": str(flow["source_ip"]),
            "destination_ip": str(flow["destination_ip"]),
            "protocol": int(protocol),
            **normalized_ports,
            "packets": int(packet_count_value),
            "bytes": int(byte_count_value),
            "duration": duration,
            "tcp_flags": flags,
            "packet_features": normalized_features,
        })

    flows = validated_flows

    flow_count = len(flows)

    packet_count = sum(
        flow["packets"]
        for flow in flows
    )

    byte_count = sum(
        flow["bytes"]
        for flow in flows
    )

    unique_sources = {
        flow["source_ip"]
        for flow in flows
    }

    unique_destinations = {
        flow["destination_ip"]
        for flow in flows
    }

    unique_ports = set()

    for flow in flows:

        if flow["source_port"] is not None:

            unique_ports.add(
                flow["source_port"]
            )

        if flow["destination_port"] is not None:

            unique_ports.add(
                flow["destination_port"]
            )

    syn_count = 0
    ack_count = 0
    rst_count = 0
    fin_count = 0
    psh_count = 0

    for flow in flows:

        for flags in flow["tcp_flags"]:

            if flags & TCP_SYN:
                syn_count += 1

            if flags & TCP_ACK:
                ack_count += 1

            if flags & TCP_RST:
                rst_count += 1

            if flags & TCP_FIN:
                fin_count += 1

            if flags & TCP_PSH:
                psh_count += 1

    durations = [
        flow["duration"]
        for flow in flows
    ]

    packets_per_flow = [
        flow["packets"]
        for flow in flows
    ]

    bytes_per_flow = [
        flow["bytes"]
        for flow in flows
    ]

    packet_features = [
        packet_feature
        for flow in flows
        for packet_feature in flow["packet_features"]
    ]

    ttl_values = [
        feature["ttl"]
        for feature in packet_features
    ]

    tcp_window_values = [
        feature["tcp_window_size"]
        for feature in packet_features
    ]

    payload_values = [
        feature["payload_size"]
        for feature in packet_features
    ]

    iat_values = [
        feature["iat"]
        for feature in packet_features
    ]

    state = {
        "timestamp": window_start,
        "window_size_seconds": window_seconds,

        "flow_count": flow_count,
        "packet_count": packet_count,
        "byte_count": byte_count,

        "unique_sources": len(
            unique_sources
        ),

        "unique_destinations": len(
            unique_destinations
        ),

        "unique_ports": len(
            unique_ports
        ),

        "syn_count": syn_count,
        "ack_count": ack_count,
        "rst_count": rst_count,
        "fin_count": fin_count,
        "psh_count": psh_count,

        "mean_flow_duration": mean(
            durations
        ),

        "mean_packets_per_flow": mean(
            packets_per_flow
        ),

        "mean_bytes_per_flow": mean(
            bytes_per_flow
        ),

        "packets_per_second": (
            packet_count
            / window_seconds
        ),

        "bytes_per_second": (
            byte_count
            / window_seconds
        ),

        "mean_ttl": mean(ttl_values),
        "std_ttl": pstdev(ttl_values),
        "mean_tcp_window": mean(
            tcp_window_values
        ),
        "std_tcp_window": pstdev(
            tcp_window_values
        ),
        "mean_payload_size": mean(
            payload_values
        ),
        "std_payload_size": pstdev(
            payload_values
        ),
        "fragment_count": sum(
            feature["ip_fragmented"]
            for feature in packet_features
        ),
        "mean_iat": mean(iat_values),
        "std_iat": pstdev(iat_values),
        "max_iat": max(iat_values),
    }
    feature_vector_from_mapping(state, context="calculated network state")
    return state