"""Alignment on the legs of a route, with a lateral offset, on synthetic
trajectories flown at 450 kts along great circles."""

from itertools import pairwise
from typing import Any

import pytest
from pitot import geodesy as geo

import numpy as np
import pandas as pd
from traffic.algorithms.navigation.alignment import LateralOffsetAlignment
from traffic.core import Flight

NM = 1852  # in meters, as pitot.geodesy


class Point:
    def __init__(self, name: str, latitude: float, longitude: float) -> None:
        self.name = name
        self.latitude = latitude
        self.longitude = longitude


ROUTE = [Point("ALPHA", 45.0, 0.0), Point("BRAVO", 46.0, 2.5)]
ROUTE.append(Point("CHARL", 46.5, 5.5))


def fly(points: list[Point], offset: float = 0.0) -> Flight:
    """Positions every 4 s along the legs, `offset` NM to the right."""
    latitude, longitude = [], []
    step = 450 * NM / 3600 * 4  # 4 s at 450 kts
    for p, q in pairwise(points):
        length = geo.distance(p.latitude, p.longitude, q.latitude, q.longitude)
        course = geo.bearing(p.latitude, p.longitude, q.latitude, q.longitude)
        s = np.arange(0, length, step)
        lat, lon, back = geo.destination(
            np.full_like(s, p.latitude),
            np.full_like(s, p.longitude),
            np.full_like(s, course),
            s,
        )
        # the direction of the leg at each position: the back azimuth, turned
        lat, lon, _ = geo.destination(
            lat, lon, back + 180 + 90, np.full_like(s, offset * NM)
        )
        latitude.extend(lat)
        longitude.extend(lon)
    df = pd.DataFrame(
        dict(
            timestamp=pd.date_range(
                "2026-12-20 10:00", periods=len(latitude), freq="4s", tz="utc"
            ),
            latitude=latitude,
            longitude=longitude,
        )
    )
    track = geo.bearing(
        df.latitude.to_numpy()[:-1],
        df.longitude.to_numpy()[:-1],
        df.latitude.to_numpy()[1:],
        df.longitude.to_numpy()[1:],
    )
    df = df.iloc[:-1].assign(track=np.asarray(track) % 360)
    return Flight(df.assign(icao24="abcdef", callsign="TEST", altitude=36000))


def legs(flight: Flight, **kwargs: Any) -> list[tuple[str, str, float]]:
    return [
        (s.previous_max, s.navaid_max, s.offset_max)
        for s in flight.aligned(LateralOffsetAlignment(ROUTE, **kwargs))
    ]


@pytest.mark.parametrize("offset", [0.0, 0.5, 1.0, 3.0])
def test_offset_to_the_right(offset: float) -> None:
    assert legs(fly(ROUTE, offset)) == [
        ("ALPHA", "BRAVO", offset),
        ("BRAVO", "CHARL", offset),
    ]


def test_offset_to_the_left() -> None:
    flight = fly(ROUTE, -1.0)
    assert legs(flight) == []
    assert legs(flight, side="both") == [
        ("ALPHA", "BRAVO", -1.0),
        ("BRAVO", "CHARL", -1.0),
    ]


def test_beyond_the_largest_offset() -> None:
    assert legs(fly(ROUTE, 3.0), max_offset=2.0) == []


def test_direct() -> None:
    # a direct from ALPHA to CHARL, which BRAVO is far from: on no leg
    assert legs(fly([ROUTE[0], ROUTE[2]])) == []


def test_resolved_route() -> None:
    # the segments of resolver.parse_route()
    route = [
        {
            "start": vars(p) | {"name": p.name},
            "end": vars(q) | {"name": q.name},
            "name": "UN869",
        }
        for p, q in pairwise(ROUTE)
    ]
    method = LateralOffsetAlignment(route)
    assert [s.offset_max for s in fly(ROUTE, 1.0).aligned(method)] == [1.0, 1.0]


def test_method_name() -> None:
    flight = fly(ROUTE, 1.0)
    assert [s.offset_max for s in flight.aligned(ROUTE, method="offset")] == [
        1.0,
        1.0,
    ]


def test_direct_close_to_a_point() -> None:
    # a direct from ALPHA to CHARL, 2 NM to the right of a point of the
    # route halfway: no false offset on the legs to and from this point
    a, c = ROUTE[0], ROUTE[2]
    half = geo.distance(a.latitude, a.longitude, c.latitude, c.longitude) / 2
    course = geo.bearing(a.latitude, a.longitude, c.latitude, c.longitude)
    lat, lon, back = geo.destination(a.latitude, a.longitude, course, half)
    lat, lon, _ = geo.destination(lat, lon, back + 180 - 90, 2 * NM)
    route = [ROUTE[0], Point("DELTA", lat, lon), ROUTE[2]]
    flight = fly([ROUTE[0], ROUTE[2]])
    found = [
        (s.navaid_max, s.offset_max)
        for s in flight.aligned(LateralOffsetAlignment(route))
    ]
    assert all(offset == 0 for _, offset in found), found
