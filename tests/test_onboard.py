from collections import defaultdict

from traffic.data.samples import (
    af162,
    af162_route,
    af333,
    af333_route,
    af342,
    af342_route,
)


def offsets(flight, route) -> dict[float, float]:
    """Minutes flown at each lateral offset, above FL200."""
    minutes: dict[float, float] = defaultdict(float)
    cruise = flight.query("altitude > 20000")
    for segment in cruise.aligned(route, method="offset"):
        minutes[segment.offset_max] += segment.duration.total_seconds() / 60
    return minutes


def test_offset_nat() -> None:
    assert offsets(af342, af342_route)[0.5] > 150  # NAT D, 0.5 NM
    assert offsets(af333, af333_route)[1.0] > 120  # NAT X, 1 NM


def test_offset_china() -> None:
    minutes = offsets(af162, af162_route)
    assert minutes[3.0] > 80  # western China
    assert minutes[5.0] > 10  # Yellow Sea
    assert minutes[0.0] > 200  # Europe, Russia, Japan


def test_direct() -> None:
    navaids = [
        segment.navaid_max
        for segment in af333.aligned(af333_route)
        if segment.longer_than("10 min")
    ]
    # directly to the oceanic entry point, skipping ALLEX and ELSIR
    assert navaids[0] == "50/50"
    assert "MID" in navaids
