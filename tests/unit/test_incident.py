from soc.incident import LIFECYCLE_STAGES


def test_lifecycle_stages() -> None:
    assert LIFECYCLE_STAGES == (
        "DETECTED",
        "ASSESSED",
        "FORECASTED",
        "SIMULATED",
        "RECOMMENDED",
    )
