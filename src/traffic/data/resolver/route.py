"""Resolved routes: the segments of an ICAO flight plan route (Field 15).

The segments come from a field 15 provider (e.g. AIXM data with thrust).
Elements the provider does not know are completed here: North Atlantic
Tracks (``NATD``) with the tracks valid at the time of the flight, connectors
outside its data (e.g. North American routes) by their name, and points
outside its data with the navaids of traffic.
"""

from __future__ import annotations

import logging
import re
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Iterator

import pandas as pd

if TYPE_CHECKING:
    import geopandas as gpd
    from ipyleaflet import LayerGroup, Map

    from ..basic.nat import NATracks

_log = logging.getLogger(__name__)

NAT_TOKEN = re.compile(r"^NAT([A-Z])$")


def _point(name: str, latitude: float, longitude: float) -> dict[str, Any]:
    return {"name": name, "latitude": latitude, "longitude": longitude}


def _chain(route: str) -> list[tuple[str, str]]:
    """The points of a route, each with the connector leading to it
    (airway, procedure, track or DCT)."""
    from ...core.flightplan import FlightPlan

    chain, connector = [], "DCT"
    for element in FlightPlan(route).decompose():
        kind = type(element).__name__
        if kind in ("Point", "SpeedLevelChangePoint"):
            chain.append((connector, element.name))
            connector = "DCT"
        elif kind in ("Airway", "Direct", "SID", "STAR"):
            connector = element.name
    return chain


def complete(
    route: str,
    segments: list[dict[str, Any]],
    when: None | pd.Timestamp = None,
    tracks: None | "NATracks" = None,
    origin: None | str = None,
    destination: None | str = None,
) -> list[dict[str, Any]]:
    """Completes the segments returned by a field 15 provider."""
    segments = [dict(s) for s in segments]
    chain = _chain(route)
    if when is None and any(NAT_TOKEN.match(c) for c, _ in chain):
        _log.warning(
            "North Atlantic Tracks are not expanded without a date (when=...)"
        )

    def find(start: str, end: str) -> None | int:
        return next(
            (
                i
                for i, s in enumerate(segments)
                if s["start"].get("name") == start
                and s["end"].get("name") == end
            ),
            None,
        )

    # points outside the data of the provider (e.g. in North America)
    known = {s[k].get("name") for s in segments for k in ("start", "end")}
    for i, (connector, name) in enumerate(chain):
        if name in known or i == 0:
            continue
        previous = chain[i - 1][1]
        following = chain[i + 1][1] if i + 1 < len(chain) else None
        before = [s for s in segments if s["end"].get("name") == previous]
        if not before:
            continue
        reference = before[-1]["end"]
        navaid = _navaid(name, (reference["latitude"], reference["longitude"]))
        if navaid is None:
            continue
        point = _point(name, navaid.latitude, navaid.longitude)
        j = find(previous, following) if following is not None else None
        if j is not None:  # split the direct segment
            end = segments[j]["end"]
            segments[j : j + 1] = [
                {**segments[j], "end": point},
                {"start": point, "end": end, "name": chain[i + 1][0]},
            ]
        else:  # after the previous point
            j = segments.index(before[-1]) + 1
            segments.insert(j, {"start": reference, "end": point})
        known.add(name)

    # named connectors outside the data (tracks, North American routes)
    for i in range(1, len(chain)):
        connector, end = chain[i]
        start = chain[i - 1][1]
        j = find(start, end)
        if j is None or connector == "DCT":
            continue
        match = NAT_TOKEN.match(connector)
        if match and tracks is not None and when is not None:
            points = _track(tracks, match[1], when)
            if points:
                # the points between the entry and exit points (the whole
                # track when they are not on it): DOGAL NATX BEXET is the
                # last segment of the track only
                names = [p["name"] for p in points]
                first = names.index(start) + 1 if start in names else 0
                last = (
                    len(names) - 1 - names[::-1].index(end)
                    if end in names
                    else len(names)
                )
                inner = [
                    _point(p["name"], p["latitude"], p["longitude"])
                    for p in points[first : max(last, first)]
                    if p.get("latitude") is not None
                ]
                path = [segments[j]["start"], *inner, segments[j]["end"]]
                segments[j : j + 1] = [
                    {"start": a, "end": b, "name": connector}
                    for a, b in pairwise(path)
                ]
                continue
        if segments[j].get("name") is None:
            segments[j]["name"] = connector

    # the route is connected to the airports
    if segments and origin and segments[0]["start"].get("name") != origin:
        airport = _airport(origin)
        if airport is not None:
            segments.insert(0, {"start": airport, "end": segments[0]["start"]})
    if (
        segments
        and destination
        and segments[-1]["end"].get("name") != destination
    ):
        airport = _airport(destination)
        if airport is not None:
            segments.append({"start": segments[-1]["end"], "end": airport})
    return segments


def _airport(icao: str) -> None | dict[str, Any]:
    from .. import airports

    try:
        airport = airports.get(icao, source="ourairports")
    except Exception:
        _log.warning(f"Airport {icao} not found")
        return None
    return _point(icao, airport.latitude, airport.longitude)


def _track(
    tracks: "NATracks", ident: str, when: pd.Timestamp
) -> list[dict[str, Any]]:
    selected = tracks.at(when).data.query("ident == @ident")
    if selected.empty:
        _log.warning(f"No North Atlantic Track {ident} at {when}")
        return []
    # all the points, named ones without coordinates included
    return list(selected.iloc[0].points)


def _navaid(name: str, reference: tuple[float, float]) -> Any:
    from .. import navaids

    try:
        return navaids.get(name, reference=reference)
    except Exception:
        return None


def _geodesic_line(
    start: dict[str, Any], end: dict[str, Any], step: float = 20.0
) -> list[tuple[float, float]]:
    """The points of the geodesic from start to end, every ``step`` NM: a
    straight line between both ends on a Mercator map is a rhumb line, which
    departs from the geodesic on long legs (by 6 NM over 10 degrees of
    longitude around 57°N)."""
    from pitot import geodesy as geo

    a = (float(start["latitude"]), float(start["longitude"]))
    b = (float(end["latitude"]), float(end["longitude"]))
    n = int(geo.distance(*a, *b) / 1852 / step)
    middle = geo.greatcircle(*a, *b, n) if n > 0 else []
    return [a, *((float(lat), float(lon)) for lat, lon in middle), b]


class ResolvedRoute(list):  # type: ignore[type-arg]
    """The segments of a route, as returned by ``resolver.parse_route()``.

    It remains a list of segments, each a dict::

        {
            "start": {"latitude": float, "longitude": float, "name": str},
            "end": {"latitude": float, "longitude": float, "name": str},
            "name": str | None,  # airway, procedure or track; None for DCT
        }

    with a table (``data``), a GeoDataFrame (``geoframe()``) and a Leaflet
    layer (``leaflet()``).
    """

    def __init__(self, segments: list[dict[str, Any]], route: str = ""):
        super().__init__(segments)
        self.route = route

    def _connector_kind(self, name: str) -> str:
        """What a connector is: airway, procedure, track or direct."""
        if name == "DCT":
            return "direct"
        if NAT_TOKEN.match(name):
            return "North Atlantic Track"
        from ...core.flightplan import FlightPlan

        kinds = {
            "SID": "departure procedure",
            "STAR": "arrival procedure",
            "Airway": "airway",
        }
        for element in FlightPlan(self.route).decompose() if self.route else []:
            if element.name == name:
                return kinds.get(type(element).__name__, "")
        return ""

    @property
    def data(self) -> pd.DataFrame:
        """The segments as a table: connector, start and end points."""
        return pd.DataFrame(
            {
                "name": [s.get("name") or "DCT" for s in self],
                "start": [s["start"].get("name", "") for s in self],
                "end": [s["end"].get("name", "") for s in self],
            }
        )

    def geoframe(self) -> "gpd.GeoDataFrame":
        """The segments as a GeoDataFrame, e.g. for ``.explore()``."""
        import geopandas as gpd

        from shapely.geometry import LineString

        return gpd.GeoDataFrame(
            self.data,
            geometry=[
                LineString(
                    [
                        (s[k]["longitude"], s[k]["latitude"])
                        for k in ("start", "end")
                    ]
                )
                for s in self
            ],
            crs="EPSG:4326",
        )

    def points(self) -> Iterator[dict[str, Any]]:
        """The points of the route, each with the connectors before and
        after it."""
        for i, segment in enumerate(self):
            if i == 0:
                yield {
                    **segment["start"],
                    "before": None,
                    "after": segment.get("name") or "DCT",
                }
            following = self[i + 1] if i + 1 < len(self) else None
            yield {
                **segment["end"],
                "before": segment.get("name") or "DCT",
                "after": (following.get("name") or "DCT")
                if following is not None
                else None,
            }

    def leaflet(self, **kwargs: Any) -> "LayerGroup":
        """A Leaflet layer: the segments, with their information card (the
        airway, procedure or track), and the points, with their chart symbol
        (airports, VOR, etc.) and their information card.

        The keyword arguments are passed to the Polyline of each segment.
        """
        from ipyleaflet import Icon, LayerGroup, Marker, Polyline
        from ipywidgets import HTML

        from ...visualize.symbols import card_html, symbol_url

        group = LayerGroup(name=kwargs.pop("name", "route"))
        style = {"color": "#d67195", "weight": 2, **kwargs}
        kinds: dict[str, str] = {}
        for segment in self:
            name = segment.get("name") or "DCT"
            start, end = segment["start"], segment["end"]
            line = Polyline(
                locations=_geodesic_line(start, end),
                fill=False,
                **style,
            )
            line.popup = HTML(
                card_html(
                    "route",
                    name,
                    subtitle=kinds.setdefault(name, self._connector_kind(name)),
                    caption=f"{start.get('name') or '·'} → "
                    f"{end.get('name') or '·'}",
                )
            )
            group.add(line)

        for point in self.points():
            if not point.get("name"):  # e.g. some legs of procedures
                continue
            card = _card(point)
            marker = Marker(
                location=(point["latitude"], point["longitude"]),
                title=point.get("name") or "",
                draggable=False,
                icon=Icon(
                    icon_url=symbol_url(card["kind"]),
                    icon_size=[22, 22],
                    icon_anchor=[11, 11],
                ),
            )
            marker.popup = HTML(card_html(**card))
            group.add(marker)
        return group

    def map_leaflet(self, **kwargs: Any) -> "Map":
        """A Leaflet map of the route, fitted to the route unless ``zoom`` and
        ``center`` are given.

        The route is the first layer: trajectories added to the map are
        drawn above it.
        """
        from ipyleaflet import Map

        from ...visualize.leaflet import fit

        lats = [p["latitude"] for p in self.points()]
        lons = [p["longitude"] for p in self.points()]
        view = fit(lats, lons)
        for key in ("zoom", "center"):
            if key in kwargs:
                view[key] = kwargs.pop(key)
        m = Map(**view)
        m.add(self.leaflet(**kwargs))
        return m


def _card(point: dict[str, Any]) -> dict[str, str]:
    """The information card of a point of the route: an airport, a navaid
    or a point."""
    from ...visualize.symbols import airport_info, navaid_info

    name = point.get("name") or ""
    info = None
    if len(name) == 4 and (point["before"] is None or point["after"] is None):
        from .. import airports

        try:
            # OurAirports: names, countries and altitudes
            airport = airports.get(name, source="ourairports")
        except Exception:
            airport = None
        if airport is not None:
            info = airport_info(airport)
    if info is None and name.isalpha():
        navaid = _navaid(name, (point["latitude"], point["longitude"]))
        if navaid is not None and (
            abs(navaid.latitude - point["latitude"]) < 0.05
            and abs(navaid.longitude - point["longitude"]) < 0.05
        ):
            info = navaid_info(navaid)
    if info is None:
        info = dict(kind="FIX", title=name, extra="", subtitle="", caption="")
    return info
