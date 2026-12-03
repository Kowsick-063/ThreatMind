from datetime import datetime

import pytest

from preprocessing import database_loader


def test_save_sessions_persists_converted_sessions(
    install_session_spy,
    session_spy,
) -> None:
    install_session_spy(database_loader)

    count = database_loader.save_sessions(
        [
            {
                "source_ip": "192.168.1.10",
                "destination_ip": "192.168.1.20",
                "source_port": 5000,
                "destination_port": 80,
                "protocol": 6,
                "start_time": 1.0,
                "end_time": 3.0,
                "duration": 2.0,
                "packets": 3,
                "bytes_transferred": 450,
            }
        ]
    )

    assert count == 1
    assert len(session_spy.added) == 1
    saved = session_spy.added[0]
    assert saved.protocol == "6"
    assert saved.start_time == datetime(1970, 1, 1, 0, 0, 1)
    assert saved.end_time == datetime(1970, 1, 1, 0, 0, 3)
    assert session_spy.commits == 1
    assert session_spy.rollbacks == 0
    assert session_spy.closed == 1


def test_save_sessions_rolls_back_invalid_timestamp(
    install_session_spy,
    session_spy,
) -> None:
    install_session_spy(database_loader)

    with pytest.raises((TypeError, ValueError)):
        database_loader.save_sessions([{"start_time": "invalid"}])

    assert session_spy.rollbacks == 1
    assert session_spy.commits == 0
    assert session_spy.closed == 1