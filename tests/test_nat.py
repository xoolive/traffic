from typing import cast

import pandas as pd
from traffic.data.basic.nat import NATracks
from traffic.data.resolver.route import ResolvedRoute, complete

TRACK = {
    "system": "NAT",
    "ident": "D",
    "direction": "west",
    "source": "EGGX",
    "tmi": "257",
    "points": [
        {"name": "PIKIL", "latitude": 56.0, "longitude": -15.0},
        {"name": "57/20", "latitude": 57.0, "longitude": -20.0},
        {"name": "58/30", "latitude": 58.0, "longitude": -30.0},
        {"name": "HOIST", "latitude": 55.03, "longitude": -57.0},
    ],
    "east_levels": [],
    "west_levels": [350, 360],
    "nar": ["N756C"],
    "eur": [],
}


def point(name: str, lat: float, lon: float) -> dict[str, object]:
    return {"name": name, "latitude": lat, "longitude": lon}


def test_tracks() -> None:
    tracks = NATracks.from_tracks([TRACK])
    assert tracks.data.levels.iloc[0] == [350, 360]
    # no validity period: selected by the TMI (day of the year)
    assert len(tracks.at("2025-09-14 11:00")) == 1
    assert len(tracks.at("2025-09-15 11:00")) == 0
    assert tracks.to_tracks()[0]["west_levels"] == [350, 360]
    assert len(tracks["D"].navaids) == 4


def test_complete() -> None:
    pikil, hoist = point("PIKIL", 56.0, -15.0), point("HOIST", 55.03, -57.0)
    anati = point("ANATI", 47.76, -69.59)
    segments = [
        {"start": pikil, "end": hoist},
        {"start": hoist, "end": anati},
    ]
    route = "M084F380 PIKIL NATD HOIST/N0490F380 N756C ANATI"
    tracks = NATracks.from_tracks([TRACK])
    # without a date, the track is not expanded
    resolved = ResolvedRoute(
        complete(route, segments, when=None, tracks=tracks), route
    )
    assert resolved.data.name.tolist() == ["NATD", "N756C"]
    when = cast(pd.Timestamp, pd.Timestamp("2025-09-14 11:00", tz="utc"))
    resolved = ResolvedRoute(
        complete(route, segments, when=when, tracks=tracks), route
    )
    assert resolved.data.name.tolist() == ["NATD", "NATD", "NATD", "N756C"]
    assert resolved.data.end.tolist() == ["57/20", "58/30", "HOIST", "ANATI"]
    connectors = [(p["before"], p["after"]) for p in resolved.points()]
    assert connectors[0] == (None, "NATD")
    assert connectors[3] == ("NATD", "N756C")
