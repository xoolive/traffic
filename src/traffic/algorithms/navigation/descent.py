from datetime import timedelta
from typing import Any

from ...core import Flight
from ...core.structure import Airport
from .landing import LandingAlignedOnILS


class DescentDetection:
    """Returns the descent to an airport, from the top of descent.

    The method labels the trajectory with :meth:`~traffic.core.Flight.phases`,
    and follows the definitions of the Performance Review Unit of EUROCONTROL
    for the analysis of vertical flight efficiency:

    - the **end of the descent** is ``min_altitude`` ft above the airport,
      before the landing;

    - the **top of descent** is where the aircraft leaves its highest altitude
      within ``max_distance`` nautical miles of the airport. If it then flies
      level for more than five minutes, above 90% of this altitude, it is still
      in cruise: the top of descent is at the end of this segment.

    Only the part of the trajectory after the last climb (of about 1000 ft or
    more) is considered. After a go-around, the descent starts from the altitude
    reached before the last approach.

    The result is None if the aircraft does not land at the airport. If the
    trajectory starts after the top of descent, the descent starts with the
    first point labelled ``DESCENT``. If it contains several landings at the
    airport, the descent is the one before the last landing.

    **See also:** the page *Top of descent* of the user guide.

    Example usage:

    ```pycon
    >>> from traffic.data.samples import af279
    >>> descent = af279.descent("LFPG")
    >>> f"{descent.start:%H:%M}, {descent.altitude_max:.0f} ft"
    '03:53, 37950 ft'

    ```

    :param airport: the landing airport

    :param max_distance: distance to the airport within which the top of descent
        is searched, in nautical miles

    :param min_altitude: altitude of the end of the descent, in ft above the
        airport. Below the default value, aircraft are usually established on
        the ILS.

    :param twindow: duration of the windows used to label the phases, in
        seconds. Level segments shorter than two windows may be missed.

    :param kwargs: are passed to the constructor of
        :class:`~traffic.algorithms.navigation.landing.LandingAlignedOnILS`
    """

    def __init__(
        self,
        airport: str | Airport,
        max_distance: float = 200,
        min_altitude: float = 1800,
        twindow: int = 20,
        **kwargs: Any,
    ) -> None:
        self.landing_ils = LandingAlignedOnILS(airport=airport, **kwargs)
        self.airport = self.landing_ils.airport
        self.max_distance = max_distance
        self.min_altitude = min_altitude
        self.twindow = twindow

    def apply(self, flight: Flight) -> None | Flight:
        flight = flight.sort_values("timestamp")
        # an aircraft on the ground may be aligned with a runway of another
        # airport nearby. In a landing, 5000 ft is at 16 NM of the threshold
        # (3 degrees), even if the end of the trajectory is missing
        attempts = [
            segment
            for segment in flight.landing(method=self.landing_ils)
            if segment.distance_min < 15
        ]
        if len(attempts) == 0:
            return None

        arrival = self._arrival(flight, attempts[-1])
        if arrival is None:
            return None

        # with one missing value, a whole window is labelled LEVEL
        filled = (
            arrival.data[["timestamp", "altitude", "vertical_rate"]]
            .astype({"altitude": float, "vertical_rate": float})
            .set_index("timestamp")
            .interpolate("time", limit_area="inside")
        )
        labels = arrival.assign(
            altitude=filled.altitude.to_numpy(),
            vertical_rate=filled.vertical_rate.to_numpy(),
        ).phases(twindow=self.twindow)
        phases = arrival.assign(phase=labels.data.phase.to_numpy())

        # one wrong altitude is enough to move the top of descent: take the
        # median over one minute, which does not change a steady descent
        median = filled.altitude.rolling("1 min", center=True).median()
        profile = phases.assign(altitude=median.to_numpy())

        # the median and the windows hide up to 400 ft of a climb: 800 ft here
        # is a climb of about 1000 ft
        climbing = profile.query("phase == 'CLIMB'")
        climbs = [
            segment
            for segment in (climbing.split("3 min") if climbing else [])
            if segment.data.altitude.iloc[-1] - segment.data.altitude.iloc[0]
            > 800
        ]

        # the last landing attempt which is not followed by a climb
        for attempt in reversed(attempts):
            limit = attempt.stop + timedelta(minutes=10)
            if not any(
                climb.stop > attempt.start and climb.start < limit
                for climb in climbs
            ):
                break
        else:
            return None

        start = max(
            (climb.stop for climb in climbs if climb.stop <= attempt.start),
            default=profile.start,
        )
        # the aircraft may be aligned with the runway after the end of the
        # descent: look for the last point above the floor before the alignment
        floor = (self.airport.altitude or 0) + self.min_altitude
        high = profile.between(start, attempt.start, strict=False)
        high = high and high.query(f"altitude >= {floor}")
        if high is None:
            return None
        low = profile.after(high.stop, strict=False)
        low = low and low.query(f"altitude < {floor}")
        stop = attempt.stop if low is None else low.start

        descent = profile.between(start, stop, strict=False)
        assert descent is not None
        highest = descent.altitude_max
        top = descent.query(f"altitude == {highest}")
        assert top is not None
        start = top.stop

        cruise = descent.query(
            f"phase in ['CRUISE', 'LEVEL'] and altitude > {0.9 * highest}"
        )
        if cruise is not None:
            for segment in cruise.split("1 min"):
                if segment.longer_than("5 min"):
                    start = max(start, segment.stop)

        # phases are labelled by windows: the end of the cruise may include
        # points after the last one at the highest altitude
        descent = descent.query("phase == 'DESCENT'")
        descent = descent and descent.after(start, strict=False)
        if descent is None:
            return None
        return phases.between(descent.start, stop, strict=False)

    def _arrival(self, flight: Flight, attempt: Flight) -> None | Flight:
        """The part of the trajectory around a landing attempt, since the
        aircraft last came within ``max_distance`` of the airport."""
        arrival = flight.distance(
            self.airport, column_name="to_airport"
        ).before(attempt.stop + timedelta(minutes=30), strict=False)
        if arrival is None:
            return None
        far = arrival.query(f"to_airport > {self.max_distance}")
        if far is not None:
            arrival = arrival.after(far.stop)
            if arrival is None:
                return None
        return arrival.drop(columns=["to_airport"])


def level_ratio(descent: Flight) -> float:
    """Returns the share of the time spent in level flight.

    Both phases ``LEVEL`` and ``CRUISE`` (at high altitude) are level flight.
    The time between two points counts for one minute at most, so that gaps in
    the data do not weigh more than the rest of the trajectory.

    ```pycon
    >>> from traffic.data.samples import af279
    >>> level_ratio(af279.descent("LFPG"))
    0.13

    ```

    :param descent: a trajectory with a ``phase`` column, as returned by
        :meth:`~traffic.core.Flight.descent`
    """
    # each point stands for the time until the next one
    duration = (
        descent.data.timestamp.diff()
        .shift(-1)
        .dt.total_seconds()
        .astype(float)
        .clip(upper=60)
    )
    level = descent.data.phase.isin(["LEVEL", "CRUISE"])
    total = duration.sum()
    return float(duration[level].sum() / total) if total > 0 else float("nan")
