"""Alignment on the legs of a route, with a lateral offset, on synthetic
trajectories flown at 450 kts along great circles."""

from itertools import pairwise
from typing import Any

import pytest

import numpy as np
import pandas as pd
from pyproj import Geod
from traffic.algorithms.navigation.alignment import LateralOffsetAlignment
from traffic.core import Flight

NM = 3440.065
geod = Geod(ellps="WGS84")


class Point:
    def __init__(self, name: str, latitude: float, longitude: float) -> None:
        self.name = name
        self.latitude = latitude
        self.longitude = longitude


ROUTE = [Point("ALPHA", 45.0, 0.0), Point("BRAVO", 46.0, 2.5)]
ROUTE.append(Point("CHARL", 46.5, 5.5))


def xyz(lat: float, lon: float) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.array(
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    )


def latlon(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    return float(np.degrees(np.arcsin(v[2]))), float(
        np.degrees(np.arctan2(v[1], v[0]))
    )


def fly(points: list[Point], offset: float = 0.0) -> Flight:
    """Positions every 4 s along the legs, `offset` NM to the right."""
    rows: list[dict[str, Any]] = []
    t = pd.Timestamp("2026-12-20 10:00", tz="utc")
    step = 450 / 3600 * 4 / NM  # 4 s at 450 kts, in radians
    for p, q in pairwise(points):
        a, b = xyz(p.latitude, p.longitude), xyz(q.latitude, q.longitude)
        pole = np.cross(a, b)
        pole /= np.linalg.norm(pole)
        tangent = np.cross(pole, a)
        length = np.arccos(np.clip(a @ b, -1, 1))
        for s in np.arange(0, length, step):
            on_leg = np.cos(s) * a + np.sin(s) * tangent
            d = offset / NM  # the pole is on the left
            rows.append(
                dict(
                    zip(
                        ("latitude", "longitude"),
                        latlon(np.cos(d) * on_leg - np.sin(d) * pole),
                    )
                )
            )
            rows[-1]["timestamp"] = t
            t += pd.Timedelta("4s")
    df = pd.DataFrame(rows)
    track, _, _ = geod.inv(
        df.longitude.to_numpy()[:-1],
        df.latitude.to_numpy()[:-1],
        df.longitude.to_numpy()[1:],
        df.latitude.to_numpy()[1:],
    )
    df = df.iloc[:-1].assign(track=np.asarray(track) % 360)
    # no segment across the turn: the last two samples of each leg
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
    a = xyz(ROUTE[0].latitude, ROUTE[0].longitude)
    c = xyz(ROUTE[2].latitude, ROUTE[2].longitude)
    pole = np.cross(a, c)
    pole /= np.linalg.norm(pole)
    middle = (a + c) / np.linalg.norm(a + c)
    d = 2 / NM
    lat, lon = latlon(np.cos(d) * middle + np.sin(d) * pole)
    route = [ROUTE[0], Point("DELTA", lat, lon), ROUTE[2]]
    flight = fly([ROUTE[0], ROUTE[2]])
    found = [
        (s.navaid_max, s.offset_max)
        for s in flight.aligned(LateralOffsetAlignment(route))
    ]
    assert all(offset == 0 for _, offset in found), found
