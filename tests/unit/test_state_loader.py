from datetime import datetime

from preprocessing import state_loader


def test_save_states_builds_state_features_without_database(
    install_session_spy,
    session_spy,
) -> None:
    install_session_spy(state_loader)

    count = state_loader.save_states(
        [
            {
                "window_index": 0,
                "start_time": 100.0,
                "end_time": 105.0,
                "sessions": 2,
                "total_packets": 15,
                "total_bytes": 1500,
                "unique_sources": 2,
                "unique_destinations": 1,
                "unique_destination_ports": 2,
            }
        ],
        window_size=5,
    )

    assert count == 1
    assert len(session_spy.added) == 1
    saved = session_spy.added[0]
    assert saved.timestamp == datetime(1970, 1, 1, 0, 1, 40)
    assert saved.node_count == 3
    assert saved.edge_count == 2
    assert saved.state_features["window_index"] == 0
    assert saved.window_size_seconds == 5
    assert session_spy.commits == 1
    assert session_spy.rollbacks == 0
    assert session_spy.closed == 1