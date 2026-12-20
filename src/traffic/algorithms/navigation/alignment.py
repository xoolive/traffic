import logging
from itertools import pairwise
from typing import Annotated, Any, Iterable, Iterator, Literal, Sequence

from impunity import impunity
from pitot import geodesy as geo

import numpy as np
import numpy.typing as npt

from ...core import Flight, FlightPlan
from ...core import types as tt
from ...core.mixins import PointLike

_log = logging.getLogger(__name__)


class BeaconTrackBearingAlignment:
    """Iterates on segments of trajectories aligned with one of the given
    navigational beacons passed in parameter.

    The name of the navigational beacon is assigned in a new column
    `navaid`.

    :param points: a set of point or identifiers constituting the flight plan.
      A :class:`~traffic.core.FlightPlan` structure, or a route resolved by
      ``resolver.parse_route()``, can also be provided.

    :param angle_precision: in degrees. The difference between the track angle
      and the bearing with respect to the point must be less than this
      threshold.

    :param time_precision: The maximum time interval during which the difference
      between the angles can exceed the threshold.

    :param min_time: Only segments with a duration of at least ``min_time``
      will be yielded.

    :param min_distance: The minimal distance to a given point must be above the
      ``min_distance`` value to be returned.

    Usage:

    >>> from traffic.data import navaids
    >>> from traffic.data.samples import elal747
    >>> subset = elal747.skip("2h30min").first("2h30min")
    >>> for segment in subset.aligned([navaids['KAVOS'], navaids['PEDER']]):
    ...     print(f"aligned on {segment.navaid_max} for {segment.duration}")
    aligned on KAVOS for 0 days 00:07:00
    aligned on PEDER for 0 days 00:05:40

    See also: :ref:`How to infer a flight plan from a trajectory?`

    """

    points: Sequence[PointLike]

    def __init__(
        self,
        points: str
        | PointLike
        | Iterable[PointLike]
        | Iterable[dict[str, Any]]
        | FlightPlan,
        angle_precision: int = 1,
        time_precision: str = "2 min",
        min_time: str = "30s",
        min_distance: int = 80,
    ) -> None:
        self.angle_precision = angle_precision
        self.time_precision = time_precision
        self.min_time = min_time
        self.min_distance = min_distance

        if isinstance(points, str):
            from ...data import navaids

            navaid = navaids[points]
            if navaid is None:
                _log.warning(f"Navaid {points} unknown")
                self.points = []
            else:
                self.points = [navaid]
        elif isinstance(points, PointLike):
            self.points = [points]
        elif isinstance(points, FlightPlan):
            self.points = points.all_points
        else:
            elements: list[Any] = list(points)
            if _is_route(elements):
                self.points = _route_points(elements)
            else:
                self.points = elements

    def apply(self, flight: Flight) -> Iterator[Flight]:
        for navpoint in self.points:
            tentative = (
                flight.distance(navpoint)
                .bearing(navpoint)
                .assign(
                    shift=lambda df: (
                        df.distance * (np.radians(df.bearing - df.track).abs())
                    ),
                    delta=lambda df: (df.bearing - df.track).abs(),
                )
                .query(f"delta < {self.angle_precision} and distance < 500")
            )
            if tentative is not None:
                for segment in tentative.split(self.time_precision):
                    if (
                        segment.longer_than(self.min_time)
                        and segment.min("distance") < self.min_distance
                    ):
                        yield segment.assign(navaid=navpoint.name)


def _is_route(points: list[Any]) -> bool:
    """The segments of a route resolved by ``resolver.parse_route()``."""
    return (
        len(points) > 0 and isinstance(points[0], dict) and "start" in points[0]
    )


def _route_points(segments: list[dict[str, Any]]) -> list[PointLike]:
    """The named points of a resolved route, in order, once each."""
    from ...core.structure import Navaid

    points: dict[str, PointLike] = {}
    for segment in segments:
        for point in (segment["start"], segment["end"]):
            name = point.get("name")
            if name and name not in points:
                points[name] = Navaid(
                    name,
                    "FIX",
                    float(point["latitude"]),
                    float(point["longitude"]),
                    0.0,
                    None,
                    None,
                    None,
                )
    return list(points.values())


@impunity(ignore_warnings=True)
def _leg_geometry(
    latitude: Annotated[npt.NDArray[np.float64], "degree"],
    longitude: Annotated[npt.NDArray[np.float64], "degree"],
    leg: tuple[str, float, float, str, float, float],
) -> tuple[tt.distance_array, tt.distance_array, tt.distance, tt.angle_array]:
    """For the positions of an aircraft and a leg from A to B: the distance
    to the leg (positive to the right), the distance along the leg from A,
    the length of the leg, and the direction of the leg at the positions."""
    _, lat_a, lon_a, _, lat_b, lon_b = leg
    n = len(latitude)
    a_lat, a_lon = np.full(n, lat_a), np.full(n, lon_a)
    b_lat, b_lon = np.full(n, lat_b), np.full(n, lon_b)

    length: tt.distance = geo.distance(lat_a, lon_a, lat_b, lon_b)
    to_aircraft: tt.distance_array = geo.distance(
        a_lat, a_lon, latitude, longitude
    )
    to_end: tt.distance_array = geo.distance(latitude, longitude, b_lat, b_lon)
    angle = np.radians(
        geo.bearing(a_lat, a_lon, latitude, longitude)
        - geo.bearing(lat_a, lon_a, lat_b, lon_b)
    )
    xtd: tt.distance_array = to_aircraft * np.sin(angle)
    along: tt.distance_array = to_aircraft * np.cos(angle)
    # parallel to the leg: the bearing to B, turned by the offset seen from
    # the aircraft
    course: tt.angle_array = geo.bearing(
        latitude, longitude, b_lat, b_lon
    ) + np.degrees(np.arcsin(np.clip(xtd / np.maximum(to_end, 1e-9), -1, 1)))
    return xtd, along, length, course


class LateralOffsetAlignment:
    """Iterates on segments of trajectories flown along the legs of a route,
    on the centreline or with a lateral offset.

    Aircraft sometimes fly parallel to the route, at a constant distance
    of its centreline: in oceanic airspace with the Strategic Lateral Offset
    Procedure (SLOP, 0.1 to 2 NM to the right, e.g. on the North Atlantic
    Tracks), or on routes where an offset is required (3 NM to the right on
    some routes in China). The angle between the track and the bearing to the
    next point then grows as the aircraft comes closer to the point, and
    :class:`BeaconTrackBearingAlignment` loses the alignment.

    A leg is a pair of consecutive points of the route: a segment is aligned
    on a leg when the aircraft is between its two points, flies parallel to
    it, and stays at a constant distance from it (the offset). Directs out of
    the route are not aligned on any leg: an offset is only measured when
    the aircraft follows the route.

    The segments get the columns ``navaid`` (the point at the end of the
    leg), ``previous`` (the point at the start of the leg), ``xtd`` (the
    distance to the leg, in NM, positive to the right) and ``offset`` (its
    median, rounded to 0.1 NM).

    :param points: the points of the route, in order: a
      :class:`~traffic.core.FlightPlan`, the route resolved by
      ``resolver.parse_route()``, or a sequence of points.

    :param max_offset: in NM, the largest offset to detect.

    :param side: ``"right"`` (the default, as in the procedures) or
      ``"both"``.

    :param tolerance: in NM, how much the distance to the leg may vary along
      a segment.

    :param angle_precision: in degrees, the largest difference between the
      track and the direction of the leg.

    :param time_precision: segments separated by less than this interval are
      merged.

    :param min_time: only segments of at least ``min_time`` are yielded.

    Usage:

    >>> from traffic.data import resolver
    >>> route = resolver.parse_route(...)  # doctest: +SKIP
    >>> for segment in flight.aligned(LateralOffsetAlignment(route)):
    ...     print(segment.previous_max, segment.navaid_max, segment.offset_max)
    ... # doctest: +SKIP

    """

    def __init__(
        self,
        points: Any,
        max_offset: float = 10.0,
        side: Literal["right", "both"] = "right",
        tolerance: float = 0.3,
        angle_precision: float = 1.0,
        time_precision: str = "2 min",
        min_time: str = "1 min",
    ) -> None:
        self.max_offset = max_offset
        self.side = side
        self.tolerance = tolerance
        self.angle_precision = angle_precision
        self.time_precision = time_precision
        self.min_time = min_time
        self.legs = self._legs(points)

    @staticmethod
    def _legs(points: Any) -> list[tuple[str, float, float, str, float, float]]:
        """The legs of the route: (name, latitude, longitude) of their
        start and end points."""
        nodes: list[tuple[str, float, float]] = []
        if isinstance(points, FlightPlan):
            points = points.all_points
        points = list(points)
        if _is_route(points):
            # a route resolved by resolver.parse_route(): its segments
            legs = []
            for s in points:
                a, b = s["start"], s["end"]
                legs.append(
                    (
                        str(a.get("name") or ""),
                        float(a["latitude"]),
                        float(a["longitude"]),
                        str(b.get("name") or ""),
                        float(b["latitude"]),
                        float(b["longitude"]),
                    )
                )
            return [leg for leg in legs if leg[1:3] != leg[4:6]]
        for p in points:
            nodes.append((str(p.name), float(p.latitude), float(p.longitude)))
        return [(*a, *b) for a, b in pairwise(nodes) if a[1:] != b[1:]]

    def apply(self, flight: Flight) -> Iterator[Flight]:
        df = flight.data.dropna(subset=["latitude", "longitude", "track"])
        if df.empty:
            return
        latitude = df.latitude.to_numpy(dtype=np.float64)
        longitude = df.longitude.to_numpy(dtype=np.float64)
        track = df.track.to_numpy()

        for leg in self.legs:
            xtd, along, length, course = _leg_geometry(latitude, longitude, leg)
            delta = np.abs((track - course + 180) % 360 - 180)
            low = -self.max_offset if self.side == "both" else -self.tolerance
            mask = (
                (along >= 0)
                & (along <= length)
                & (delta < self.angle_precision)
                & (xtd >= low)
                & (xtd <= self.max_offset)
            )
            if not mask.any():
                continue
            candidate = flight.__class__(df[mask].assign(xtd=xtd[mask]))
            for segment in candidate.split(self.time_precision):
                yield from self._steady(segment, leg[0], leg[3])

    def _steady(
        self, segment: Flight, previous: str, navaid: str
    ) -> Iterator[Flight]:
        """The parts of a segment at a constant distance from the leg."""
        data = segment.data
        values = data.xtd.to_numpy()
        start = 0
        for i in range(1, len(values) + 1):
            if i < len(values) and (
                abs(values[i] - np.median(values[start:i])) <= self.tolerance
            ):
                continue
            part = segment.__class__(data.iloc[start:i])
            # a slow return to the centreline (or a slow drift away from
            # it) is cut in parts within the tolerance: a steady offset does
            # not drift by more than the tolerance in 10 minutes
            minutes = (
                part.data.timestamp - part.data.timestamp.iloc[0]
            ).dt.total_seconds().to_numpy() / 60
            drift = (
                abs(np.polyfit(minutes, values[start:i], 1)[0]) * 10
                if len(minutes) > 2 and minutes[-1] > 0
                else 0.0
            )
            if part.longer_than(self.min_time) and drift <= self.tolerance:
                yield part.assign(
                    navaid=navaid,
                    previous=previous,
                    offset=round(float(np.median(values[start:i])), 1),
                )
            start = i
