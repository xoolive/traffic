"""The SIDs and STARs resolved (``resolver.resolve(sid=...)``), with the
attributes of their legs: in a table (``data``), on a map (the constraints
on the points pop up), point by point (``points``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator

import pandas as pd

from ...core.mixins import PointMixin

if TYPE_CHECKING:
    from ipyleaflet import LayerGroup, Map, Marker

    from shapely.geometry import LineString

    from .models import ResolutionCandidate


class AmbiguousProcedureError(ValueError):
    """Several procedures match a query: the airport and/or the runway (or
    the transition) select one of them."""

    def __init__(self, query: str, candidates: list["ResolutionCandidate"]):
        self.query = query
        self.candidates = candidates
        lines = "\n".join(f"  - {_label(c)}" for c in candidates)
        super().__init__(
            f"{len(candidates)} procedures match {query}:\n{lines}\n"
            "Select one with airport=... and/or runway=... "
            "(or transition=...)"
        )


def _label(candidate: "ResolutionCandidate") -> str:
    payload = candidate.payload
    parts = [candidate.kind.upper()]
    if airport := payload.get("airport"):
        parts.append(f"airport={airport}")
    if runways := payload.get("runways"):
        parts.append(f"runway={runways}")
    if transition := payload.get("transition"):
        parts.append(f"transition={transition}")
    name = candidate.code
    if short := payload.get("database_designator"):
        name = f"{name}/{short}"
    return f"{name} ({', '.join(parts)}) [{candidate.source}]"


_TURNS = {"L": "left", "R": "right"}


@dataclass
class ProcedurePoint(PointMixin):
    """A point of a procedure, with the attributes of the leg ending there:
    the path terminator (``TF``, ``DF``, ``CA``…), the constraints on
    the altitude and the speed (as published, e.g. ``≥ FL160``,
    ``≤ 205 kt``), the course, the turn direction, fly-over."""

    latitude: float
    longitude: float
    name: str
    sequence: int = 0
    kind: None | str = None
    path_terminator: None | str = None
    altitude_constraint: None | str = None
    speed_constraint: None | str = None
    course: None | float = None
    turn: None | str = None
    fly_over: bool = False
    procedure: str = ""

    @property
    def altitude(self) -> float:  # type: ignore[override]
        return float("nan")

    def constraints(self) -> str:
        """The attributes of the leg, as text: ``TF · 3600 m · ≤ 230 kt``."""
        parts = [
            self.path_terminator,
            self.altitude_constraint,
            self.speed_constraint,
            None if self.course is None else f"course {self.course:g}°",
            None if self.turn is None else f"turn {_TURNS[self.turn]}",
            "fly-over" if self.fly_over else None,
        ]
        return " · ".join(p for p in parts if p)

    def rows(self) -> list[tuple[str, str]]:
        """The constraints of the leg for a card: altitude, speed, course
        and turn, when published."""
        rows = [
            ("altitude", self.altitude_constraint),
            ("speed", self.speed_constraint),
            ("course", None if self.course is None else f"{self.course:g}°"),
            ("turn", None if self.turn is None else _TURNS[self.turn]),
        ]
        return [(key, value) for key, value in rows if value]

    def __repr__(self) -> str:
        constraints = self.constraints()
        return f"{self.name} ({self.latitude:.4f}, {self.longitude:.4f})" + (
            f" {constraints}" if constraints else ""
        )

    def leaflet(self, **kwargs: Any) -> "Marker":
        """A marker named after the point: its card (on hover and on click)
        shows the constraints of the leg."""
        from ipyleaflet import Icon, Marker
        from ipywidgets import HTML

        from ...visualize.symbols import card_html, symbol_url

        kind = "FIX" if self.kind in (None, "fix") else self.kind.upper()
        if kind not in ("FIX", "AIRPORT"):
            kind = "VOR"
        symbol = "airport" if kind == "AIRPORT" else kind
        marker = Marker(
            location=(self.latitude, self.longitude),
            title=self.name,
            draggable=False,
            icon=Icon(
                icon_url=symbol_url(symbol),
                icon_size=[22, 22],
                icon_anchor=[11, 11],
            ),
            **kwargs,
        )
        marker.popup = HTML(card_html(symbol, self.name, rows=self.rows()))
        return marker


class Procedure:
    """A SID, a STAR or an approach (one variant: for runways, with a
    transition), with its legs in the order of flight.

    >>> procedure = resolver.resolve(sid="BOTPU3T", runway="34L").procedure
    >>> procedure.data  # the legs, with their constraints
    >>> procedure.map_leaflet()
    """

    def __init__(self, record: Any, source: str = "") -> None:
        self.record = record
        self.source = source or record.source
        self.kind: str = record.kind
        self.designator: str = record.designator
        # the designator of the navigation databases, when it differs
        # (IDKE5Y for IDKEX5Y, XAC1A for OSHIMA1A)
        self.database_designator: None | str = record.database_designator
        self.airport: None | str = record.airport
        self.runways: list[str] = list(record.runways)
        self.transition: None | str = record.transition

    @classmethod
    def from_candidate(cls, candidate: "ResolutionCandidate") -> "Procedure":
        return cls(candidate.payload["record"], candidate.source)

    @property
    def label(self) -> str:
        """``BOTPU3T (SID ZBTJ RWY 34L)``"""
        return self.record.label()

    def __repr__(self) -> str:
        return f"Procedure({self.label}, {len(self.record.legs)} legs)"

    @property
    def data(self) -> pd.DataFrame:
        """The legs, one per row: their point (``fix``, none for a leg
        ending at an altitude), path terminator, constraints, course, turn
        direction… without the columns empty for all of them."""
        rows = []
        for leg in self.record.legs:
            rows.append(
                {
                    "sequence": leg.sequence,
                    "path_terminator": leg.path_terminator,
                    "fix": leg.fix,
                    "latitude": leg.latitude,
                    "longitude": leg.longitude,
                    "altitude": None
                    if leg.altitude is None
                    else str(leg.altitude),
                    "speed": None if leg.speed is None else str(leg.speed),
                    "course": leg.course,
                    "turn": leg.turn,
                    "fly_over": leg.fly_over or None,
                    "missed": getattr(leg, "missed", False) or None,
                    "navigation": leg.navigation,
                    "distance": leg.distance,
                    "center": leg.center,
                    "radius": leg.radius,
                    "time": leg.time,
                    "remarks": leg.remarks,
                }
            )
        frame = pd.DataFrame.from_records(rows)
        return frame.dropna(axis=1, how="all")

    @property
    def points(self) -> list[ProcedurePoint]:
        """The points of the procedure with a position, with the attributes
        of the legs ending there."""
        out = []
        for leg in self.record.legs:
            if leg.latitude is None or leg.longitude is None or not leg.fix:
                continue
            out.append(
                ProcedurePoint(
                    latitude=leg.latitude,
                    longitude=leg.longitude,
                    name=leg.fix,
                    sequence=leg.sequence,
                    kind=leg.fix_kind,
                    path_terminator=leg.path_terminator,
                    altitude_constraint=None
                    if leg.altitude is None
                    else str(leg.altitude),
                    speed_constraint=None
                    if leg.speed is None
                    else str(leg.speed),
                    course=leg.course,
                    turn=leg.turn,
                    fly_over=leg.fly_over,
                    procedure=self.label,
                )
            )
        return out

    def __iter__(self) -> Iterator[ProcedurePoint]:
        yield from self.points

    @property
    def shape(self) -> "LineString":
        from shapely.geometry import LineString

        return LineString([(p.longitude, p.latitude) for p in self.points])

    def leaflet(self, **kwargs: Any) -> "LayerGroup":
        """The path of the procedure and its points, the constraints on
        them on hover and on click."""
        from ipyleaflet import LayerGroup, Polyline

        group = LayerGroup(name=kwargs.pop("name", self.designator))
        style = {"color": "#d67195", "weight": 2, **kwargs}
        points = self.points
        if len(points) > 1:
            group.add(
                Polyline(
                    locations=[(p.latitude, p.longitude) for p in points],
                    fill=False,
                    **style,
                )
            )
        for point in points:
            group.add(point.leaflet())
        return group

    def map_leaflet(self, **kwargs: Any) -> "Map":
        """A Leaflet map of the procedure, fitted to it unless ``zoom`` and
        ``center`` are given."""
        from ipyleaflet import Map

        from ...visualize.leaflet import fit

        points = self.points
        view = fit([p.latitude for p in points], [p.longitude for p in points])
        for key in ("zoom", "center"):
            if key in kwargs:
                view[key] = kwargs.pop(key)
        m = Map(**view)
        m.add(self.leaflet(**kwargs))
        return m
