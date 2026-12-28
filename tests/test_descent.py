from typing import Any

import pitot.geodesy as geo
import pytest

import numpy as np
import pandas as pd
from traffic.algorithms.navigation.descent import (
    DescentDetection,
    level_ratio,
)
from traffic.core import Flight, Traffic
from traffic.data import airports
from traffic.data.samples import (
    af279,
    af342,
    belevingsvlucht,
    elal747,
    quickstart,
)

START = pd.Timestamp("2026-01-01 12:00", tz="UTC")
CRUISE = 36_000


def straight_in(*profile: tuple[float, float], airport: str = "LFPG") -> Flight:
    """A trajectory along the axis of a runway, until its threshold.

    The vertical profile is a sequence of (duration in minutes, altitude
    reached at the end), starting in cruise.
    """
    minutes, altitudes = zip((0, CRUISE), *profile)
    knots = np.cumsum(minutes) * 60
    seconds = np.arange(knots[-1] + 1)
    altitude = np.interp(seconds, knots, altitudes)

    runways = airports[airport].runways
    assert runways is not None
    threshold = runways.list[0]
    # 300 kts, i.e. 5 NM per minute
    distance = (seconds[-1] - seconds) * 300 * 1852 / 3600
    latitude, longitude, _ = geo.destination(
        np.full(seconds.size, threshold.latitude),
        np.full(seconds.size, threshold.longitude),
        np.full(seconds.size, (threshold.bearing + 180) % 360),
        distance,
    )
    return Flight(
        pd.DataFrame(
            {
                "timestamp": START + pd.to_timedelta(seconds, unit="s"),
                "icao24": "39b415",
                "callsign": "TEST",
                "latitude": latitude,
                "longitude": longitude,
                "altitude": altitude,
                "groundspeed": 300.0,
                "track": float(threshold.bearing),
                "vertical_rate": np.gradient(altitude) * 60,
            }
        )
    )


def minutes(descent: None | Flight) -> tuple[float, float]:
    """The start and the stop of a descent, in minutes after the start."""
    assert descent is not None
    return tuple(  # type: ignore
        (t - START).total_seconds() / 60 for t in (descent.start, descent.stop)
    )


def follow(first: Flight, second: Flight, delay: str = "1s") -> Flight:
    """Two trajectories, one after the other."""
    offset = first.stop - second.start + pd.Timedelta(delay)
    shifted = second.assign(timestamp=lambda df: df.timestamp + offset)
    return Flight(pd.concat([first.data, shifted.data], ignore_index=True))


def test_continuous() -> None:
    flight = straight_in((10, CRUISE), (24, 0))
    descent = flight.descent("LFPG")
    start, stop = minutes(descent)
    # LFPG is at 392 ft: the descent stops at 2192 ft
    assert start == pytest.approx(10, abs=0.5)
    assert stop == pytest.approx(34 - 2192 / 1500, abs=0.1)
    assert descent is not None
    assert level_ratio(descent) == 0
    assert flight.continuous_descent("LFPG")
    # the original columns, and the phases
    assert set(descent.data.columns) == {*flight.data.columns, "phase"}


def test_level_off() -> None:
    # 3 minutes at 6000 ft, at 20 + 3 minutes of descent
    flight = straight_in((10, CRUISE), (20, 6000), (3, 6000), (4, 0))
    descent = flight.descent("LFPG")
    assert descent is not None
    expected = 3 / (minutes(descent)[1] - 10)
    assert level_ratio(descent) == pytest.approx(expected, abs=0.02)
    assert not flight.continuous_descent("LFPG")
    assert flight.continuous_descent("LFPG", ratio_threshold=0.2)
    # the default threshold: 1 minute is 4% of the descent, 2 minutes are 8%
    for level in (1, 2):
        flight = straight_in((10, CRUISE), (20, 6000), (level, 6000), (4, 0))
        assert flight.continuous_descent("LFPG") is (level == 1)


def test_level_off_at_high_altitude() -> None:
    # labelled CRUISE, not LEVEL, but level flight all the same
    flight = straight_in((10, CRUISE), (6, 28_000), (4, 28_000), (18, 0))
    flight = flight.assign(groundspeed=450.0)
    descent = flight.descent("LFPG")
    assert descent is not None
    assert "CRUISE" in set(descent.data.phase)
    assert minutes(descent)[0] == pytest.approx(10, abs=0.5)
    assert not flight.continuous_descent("LFPG")


@pytest.mark.parametrize("groundspeed", [300.0, 450.0])  # LEVEL, CRUISE
@pytest.mark.parametrize("level, start", [(6, 18), (4.5, 10)])
def test_cruise_at_lower_altitude(
    level: float, start: float, groundspeed: float
) -> None:
    # after a descent to 33,000 ft, more than 90% of the highest altitude: the
    # cruise goes on if the level segment lasts more than 5 minutes
    flight = straight_in((10, CRUISE), (2, 33_000), (level, 33_000), (22, 0))
    flight = flight.assign(groundspeed=groundspeed)
    assert minutes(flight.descent("LFPG"))[0] == pytest.approx(start, abs=0.5)
    assert flight.continuous_descent("LFPG") is (level > 5)


def test_max_distance() -> None:
    # cruise at 32,000 ft from 175 to 125 NM (at 5 NM per minute)
    flight = straight_in((10, CRUISE), (5, 32_000), (10, 32_000), (25, 0))
    assert minutes(flight.descent("LFPG"))[0] == pytest.approx(10, abs=0.5)
    # the highest altitude within 150 NM is 32,000 ft
    descent = flight.descent("LFPG", max_distance=150)
    assert minutes(descent)[0] == pytest.approx(25, abs=0.5)
    method = DescentDetection("LFPG", max_distance=150)
    assert minutes(flight.descent(method))[0] == minutes(descent)[0]
    assert flight.continuous_descent("LFPG", max_distance=150)


def approach_after(first: Flight, altitude: float, top: float) -> Flight:
    """After a go-around: climb, 4 minutes of level flight, new approach."""
    knots = np.cumsum([0, (top - altitude) / 2000, 4, 5]) * 60
    second = straight_in((knots[-1] / 60, 0))
    second = second.assign(
        altitude=np.interp(
            np.arange(len(second)), knots, [altitude, top, top, 0]
        )
    )
    return follow(
        first,
        second.assign(
            vertical_rate=lambda df: np.gradient(df.altitude) * 60,
        ),
    )


@pytest.mark.parametrize("altitude, top", [(1000, 5000), (1500, 2900)])
def test_go_around(altitude: float, top: float) -> None:
    first = straight_in((10, CRUISE), (23, altitude))
    flight = approach_after(first, altitude, top)
    # only the last approach counts
    expected = 33 + (top - altitude) / 2000 + 4
    assert minutes(flight.descent("LFPG"))[0] == pytest.approx(
        expected, abs=0.5
    )
    assert flight.continuous_descent("LFPG")


def test_go_around_with_a_gap() -> None:
    first = straight_in((10, CRUISE), (23, 1000))
    flight = approach_after(first, 1000, 4400)
    # 65 seconds are missing in the climb
    gap = Flight(flight.data.drop(index=range(33 * 60 + 25, 33 * 60 + 90)))
    assert minutes(gap.descent("LFPG"))[0] == pytest.approx(38.7, abs=0.5)


def test_no_landing() -> None:
    flight = straight_in((10, CRUISE), (24, 0))
    # another airport
    assert flight.descent("LFBO") is None
    assert not flight.continuous_descent("LFBO")
    # a low approach followed by a long climb
    climb = straight_in((20, CRUISE), (10, CRUISE)).assign(
        altitude=lambda df: np.linspace(500, 30_000, len(df)),
        vertical_rate=1000.0,
        track=0.0,
    )
    assert follow(flight, climb, "8 min").descent("LFPG") is None
    # but the next flight of the same aircraft does not matter
    assert follow(flight, climb, "12 min").descent("LFPG") is not None


@pytest.mark.parametrize("altitude", [105_000, 39_000, -100])
def test_wrong_altitude(altitude: float) -> None:
    flight = straight_in((10, CRUISE), (24, 0))
    expected = flight.descent("LFPG")
    data = flight.data.copy()
    data.loc[1500:1510, "altitude"] = altitude
    assert minutes(Flight(data).descent("LFPG")) == pytest.approx(
        minutes(expected), abs=0.5
    )


@pytest.mark.parametrize("column", ["altitude", "vertical_rate"])
@pytest.mark.parametrize("dtype", ["float64", "double[pyarrow]"])
def test_missing_values(column: str, dtype: str) -> None:
    flight = straight_in((10, CRUISE), (24, 0))
    data = flight.data.astype({column: dtype})
    data.loc[data.sample(frac=0.02, random_state=0).index, column] = None
    incomplete = Flight(data)
    descent = incomplete.descent("LFPG")
    assert minutes(descent) == pytest.approx(
        minutes(flight.descent("LFPG")), abs=0.5
    )
    assert descent is not None
    # the missing values are not filled in the result
    assert descent.data[column].isna().any()
    assert incomplete.continuous_descent("LFPG")


def test_late_alignment() -> None:
    # level at 1500 ft, aligned with the runway for the last 2 minutes only:
    # the descent ends at 2192 ft all the same
    flight = straight_in((10, CRUISE), (23, 1500), (6, 1500), (2, 0))
    late = START + pd.Timedelta("39 min")
    flight = flight.assign(
        track=lambda df: df.track.where(
            df.timestamp > late, (df.track + 120) % 360
        )
    )
    stop = 10 + 23 * (CRUISE - 2192) / (CRUISE - 1500)
    assert minutes(flight.descent("LFPG"))[1] == pytest.approx(stop, abs=0.1)
    assert flight.continuous_descent("LFPG")


def test_gap_and_order() -> None:
    flight = straight_in((10, CRUISE), (20, 6000), (3, 6000), (4, 0))
    ratio = level_ratio(flight.descent("LFPG"))  # type: ignore
    # 150 of the 180 seconds of level flight are missing: they count for one
    # minute, in the level flight and in the descent
    gap = Flight(flight.data.drop(index=range(1830, 1980)))
    assert level_ratio(gap.descent("LFPG")) == pytest.approx(  # type: ignore
        90 / (1532 - 90), abs=0.01
    )
    shuffled = Flight(flight.data.sample(frac=1, random_state=0))
    descent = shuffled.descent("LFPG")
    assert descent is not None
    assert level_ratio(descent) == pytest.approx(ratio)
    # no landing at Orly, whatever the order
    shuffled = Flight(quickstart["KBD216"].data.sample(frac=1, random_state=0))
    assert shuffled.descent("LFPO") is None


def test_samples() -> None:
    # Tokyo to Paris: top of descent at 38,000 ft, 3 minutes at 3900 ft
    descent = af279.descent("LFPG")
    assert descent is not None
    assert f"{descent.start:%H:%M}" == "03:53"
    assert descent.altitude_max == pytest.approx(38_000, abs=100)
    assert not af279.continuous_descent("LFPG")
    # Paris to Montreal
    assert af342.continuous_descent("CYUL")
    # two climbs, the last descent is towards Tel Aviv
    descent = elal747.descent("LLBG")
    assert descent is not None
    expected = pd.Timestamp("2019-11-03 14:41", tz="UTC")
    assert abs((descent.start - expected).total_seconds()) < 60
    # landing at Le Bourget, then aligned with a runway of Pontoise on the
    # ground, 17 NM away
    assert quickstart["ENT52YA"].descent("LFPB") is not None
    assert quickstart["ENT52YA"].descent("LFPT") is None


def test_several_approaches() -> None:
    # low approaches at Lelystad, landing at Amsterdam
    assert belevingsvlucht.descent("EHLE") is None
    descent = belevingsvlucht.descent("EHAM")
    assert descent is not None
    assert f"{descent.start:%H:%M}" == "20:09"
    assert belevingsvlucht.continuous_descent("EHAM")


def test_traffic() -> None:
    subset = quickstart[["AFR26TR", "VLG9497", "AFR98HL"]]
    assert subset is not None
    descents: Any = subset.descent("LFPG").eval()
    assert isinstance(descents, Traffic)
    assert set(descents.callsigns) == {"AFR26TR", "AFR98HL"}
    continuous: Any = subset.continuous_descent("LFPO").eval()
    assert set(continuous.callsigns) == {"VLG9497"}


@pytest.mark.parametrize("top, start", [(10_700, 10), (11_500, 31)])
def test_small_climb(top: float, start: float) -> None:
    # the descent starts again after a climb of about 1000 ft or more
    flight = straight_in(
        (10, CRUISE), (16, 10_000), (2, 10_000), (1, top), (2, top), (8, 0)
    )
    assert minutes(flight.descent("LFPG"))[0] == pytest.approx(start, abs=0.5)


def test_options() -> None:
    flight = straight_in((10, CRUISE), (24, 0))
    _, stop = minutes(flight.descent("LFPG", min_altitude=3000))
    assert stop == pytest.approx(34 - 3392 / 1500, abs=0.1)
    # passed to the landing detection
    assert flight.descent("LFPG", min_duration="5 min") is None
    # 30 seconds of level flight
    flight = straight_in((10, CRUISE), (12, 18_000), (0.5, 18_000), (12, 0))
    ratios = [
        level_ratio(flight.descent("LFPG", twindow=twindow))  # type: ignore
        for twindow in (20, 60)
    ]
    assert ratios[0] > ratios[1] == 0


def test_data_stops_early() -> None:
    flight = straight_in((10, CRUISE), (24, 0))
    # at 10 NM of the runway
    cut = flight.before("2026-01-01 12:32")
    assert cut is not None
    assert minutes(cut.descent("LFPG")) == pytest.approx((10, 32), abs=0.5)


def test_two_flights() -> None:
    # two flights to the same airport, 20 minutes apart: the last one
    flight = straight_in((5, CRUISE), (24, 0))
    descent = follow(flight, flight, "20 min").descent("LFPG")
    assert minutes(descent)[0] == pytest.approx(29 + 20 + 5, abs=0.5)
