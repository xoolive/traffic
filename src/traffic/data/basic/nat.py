"""North Atlantic Tracks (NAT).

The North Atlantic Organized Track System is published twice a day, as
NOTAMs from Shanwick (EGGX, westbound tracks) and Gander (CZQX, eastbound
tracks). Each track is valid for a few hours.

The messages are parsed by ``thrust`` (``thrust.oceanic``); this module
places the named points with the navigation data of ``traffic``, selects the
tracks valid at a given time, and turns tracks into routes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from ...core.mixins import DataFrameMixin
from ...core.structure import Navaid, Route

COLUMNS = [
    "ident",
    "direction",
    "source",
    "notam",
    "tmi",
    "valid_from",
    "valid_to",
    "route",
    "nar",
    "eur",
    "levels",
    "points",
]


def _oceanic() -> Any:
    try:
        import thrust.oceanic
    except ImportError as exc:  # coverage: ignore
        raise ImportError(
            "North Atlantic Tracks need traffic-thrust with the "
            "thrust.oceanic module"
        ) from exc
    return thrust.oceanic


class NATracks(DataFrameMixin):
    """North Atlantic Tracks, one per row, with their validity period.

    >>> from traffic.data.basic.nat import NATracks
    >>> tracks = NATracks.fetch()  # doctest: +SKIP
    >>> tracks.resolve()["D"]  # doctest: +SKIP

    Each row has the identifier of the track (a letter), its direction, the
    publishing center, the NOTAM number, the track message identifier
    (TMI), the validity period, the points, the North American (NAR) and
    European routes, and the flight levels (in the direction of the track).
    """

    def __init__(self, data: pd.DataFrame) -> None:
        super().__init__(data)

    @classmethod
    def from_tracks(cls, tracks: Iterable[dict[str, Any]]) -> "NATracks":
        """Tracks as parsed by ``thrust.oceanic`` (a list of dicts)."""
        rows = []
        for track in tracks:
            points = track.get("points", [])
            rows.append(
                {
                    **{key: track.get(key) for key in COLUMNS},
                    "route": " ".join(p["name"] for p in points),
                    "points": points,
                    "nar": track.get("nar", []),
                    "eur": track.get("eur", []),
                    # the levels in the direction of the track
                    "levels": sorted(
                        {
                            *track.get("east_levels", []),
                            *track.get("west_levels", []),
                        }
                    ),
                }
            )
        data = pd.DataFrame.from_records(rows, columns=COLUMNS)
        for column in ("valid_from", "valid_to"):
            data[column] = pd.to_datetime(data[column], utc=True)
        return cls(data)

    @classmethod
    def from_json(cls, path: str | Path) -> "NATracks":
        """Tracks stored in a JSON file, in the format of ``thrust``."""
        return cls.from_tracks(json.loads(Path(path).read_text()))

    @classmethod
    def fetch(cls) -> "NATracks":
        """The current tracks, from the public FAA feed
        (https://nms.aim.faa.gov/datanat/nat.json)."""
        return cls.from_tracks(_oceanic().fetch_faa_nat())

    @classmethod
    def parse(cls, message: str, year: int) -> "NATracks":
        """Tracks from the text of a North Atlantic track message (one or
        several parts). The year dates the validity period."""
        return cls.from_tracks(_oceanic().parse_nat(message, year))

    def to_tracks(self) -> list[dict[str, Any]]:
        """The tracks as a list of dicts, in the format of ``thrust``."""
        tracks = []
        for row in self.data.itertuples(index=False):
            track = {
                "system": "NAT",
                **{
                    key: getattr(row, key)
                    for key in COLUMNS
                    if key not in ("route", "levels")
                },
                "east_levels": row.levels if row.direction == "east" else [],
                "west_levels": row.levels if row.direction != "east" else [],
            }
            for key in ("valid_from", "valid_to"):
                value = track[key]
                track[key] = (
                    None
                    if pd.isna(value)
                    else value.strftime("%Y-%m-%dT%H:%M:%SZ")
                )
            tracks.append({k: v for k, v in track.items() if v is not None})
        return tracks

    def resolve(self, navaids: Any = None) -> "NATracks":
        """Places the named points of the tracks (e.g. ``RESNO``).

        Points are looked for in ``traffic.data.navaids`` (or the navaids
        passed as argument), the nearest to the neighbouring points of the
        track when a name is ambiguous.
        """
        if navaids is None:
            from .. import navaids

        def position(point: dict[str, Any]) -> None | tuple[float, float]:
            if point.get("latitude") is None:
                return None
            return point["latitude"], point["longitude"]

        resolved = []
        for points in self.data.points:
            points = [dict(p) for p in points]
            for i, point in enumerate(points):
                if position(point) is not None:
                    continue
                # the nearest point with coordinates, before or after
                neighbours = points[:i][::-1] + points[i + 1 :]
                reference = next(
                    (position(p) for p in neighbours if position(p)), None
                )
                try:
                    navaid = navaids.get(point["name"], reference=reference)
                except AttributeError:
                    continue
                point["latitude"] = navaid.latitude
                point["longitude"] = navaid.longitude
            resolved.append(points)
        return self.__class__(self.data.assign(points=resolved))

    def at(self, timestamp: str | pd.Timestamp) -> "NATracks":
        """The tracks valid at a given time.

        Tracks without a validity period (e.g. reconstructed from a flight)
        are selected by their track message identifier (TMI), the day of
        the year.
        """
        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("utc")
        dated = self.data.valid_from.notna() & self.data.valid_to.notna()
        valid = dated & (self.data.valid_from <= ts) & (ts < self.data.valid_to)
        same_day = self.data.tmi.astype(str) == f"{ts.dayofyear:03d}"
        valid |= ~dated & same_day
        return self.__class__(self.data.loc[valid])

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, key: str) -> Route:
        """The track as a route, e.g. ``tracks["D"]``, through its points
        with coordinates."""
        selected = self.data.query("ident == @key")
        if selected.empty:
            raise KeyError(f"Track {key} not found")
        return self._route(selected.iloc[0])

    def __iter__(self) -> Iterator[Route]:
        for _, row in self.data.iterrows():
            yield self._route(row)

    @staticmethod
    def _route(row: pd.Series) -> Route:
        navaids = [
            Navaid(
                p["name"],
                "FIX",
                p["latitude"],
                p["longitude"],
                0,
                None,
                None,
                None,
            )
            for p in row.points
            if p.get("latitude") is not None
        ]
        return Route(f"NAT{row.ident}", navaids)
