from typing import Any

import cartes.crs
import pytest

import numpy as np
import pandas as pd
from traffic.algorithms.filters.aggressive import FilterClustering
from traffic.algorithms.filters.ekf import EKF
from traffic.algorithms.filters.kalman import KalmanFilter6D, KalmanSmoother6D
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway
from traffic.core import Flight
from traffic.data.samples import full_flight_short

# projections are classes built by a metaclass, which ty does not follow
EuroPP: Any = cartes.crs.EuroPP
Lambert93: Any = cartes.crs.Lambert93

full_flight_short = full_flight_short.assign(callsign="AFR34ZG")


def test_snappy() -> None:
    # Taking here some raw data which contains both groundspeed and track angle
    # values. They are also available on OpenSky trino database but not in the
    # regular state vectors, only in the position4 table.

    g1 = full_flight_short.first("20 min").query('bds == "06"')
    assert g1 is not None
    snappy_cdg = KalmanTaxiway(airport="LFPG", projection=Lambert93())
    h1 = g1.filter(snappy_cdg)
    assert h1 is not None

    g2 = full_flight_short.last("20 min").query('bds == "06"')
    assert g2 is not None
    snappy_tls = KalmanTaxiway(airport="LFBO", projection=Lambert93())
    h2 = g2.filter(snappy_tls)
    assert h2 is not None

    assert 0 < g1.distance(h1).lateral.max() < 0.1
    assert 0 < g2.distance(h2).lateral.max() < 0.1


@pytest.mark.skipif(
    __import__("sys").platform == "win32",
    reason="TODO fix bug on Windows",
)
def test_ekf() -> None:
    subset = full_flight_short.compute_xy(projection=Lambert93()).query(
        'bds in ["05", "09"]'
    )
    assert subset is not None
    f = subset.resample("1s")
    assert f is not None
    g = f.filter(EKF())
    distance = g.distance(f)

    assert distance.lateral.median() < 0.05  # in nautical miles
    assert distance.vertical.max() < 50


def airborne() -> Flight:
    subset = full_flight_short.compute_xy(projection=EuroPP()).query(
        'bds in ["05", "09"]'
    )
    assert subset is not None
    return subset


def test_ekf_partial_measurements() -> None:
    # Positions (BDS 0,5) and velocities (BDS 0,9) come in separate
    # messages: each row only has part of the measurements, and the
    # timestamps are not regular.
    f = airborne().first("10 min")
    assert f is not None
    g = f.filter(EKF())
    assert g.data.x.notna().all()
    assert g.distance(f).lateral.median() < 0.05


@pytest.mark.parametrize("filter", [KalmanFilter6D, KalmanSmoother6D, EKF])
def test_kalman_grid_convergence(filter: Any) -> None:
    # In EuroPP, the grid north is ~5° away from the true north over France:
    # the track angle must be rotated before being compared with x and y.
    f = airborne().resample("1s")
    assert f is not None
    g = f.filter(filter())
    assert g.distance(f).lateral.median() < 0.05
    gap = (g.data.track - f.data.track.astype(float) + 180) % 360 - 180
    assert gap.abs().median() < 1


@pytest.mark.parametrize("filter", [KalmanFilter6D, KalmanSmoother6D, EKF])
def test_kalman_outliers(filter: Any) -> None:
    # pyarrow columns (as in the samples), and wrong altitudes
    f = airborne().resample("1s")
    assert f is not None
    altitude = f.data.altitude.astype(float).to_numpy().copy()
    altitude[100::200] += 5000
    noisy = f.assign(altitude=altitude)
    g = noisy.filter(filter())
    assert (g.data.altitude - f.data.altitude).abs().max() < 100


def test_filter_clustering_onground_pyarrow() -> None:
    """FilterClustering must handle pyarrow-backed bool onground with NA.

    When pandas (2.x or 3.x) reads ADS-B data from parquet, boolean
    columns like ``onground`` use the ``bool[pyarrow]`` dtype.  After
    resampling, NA values appear.  ``FilterClustering`` calls
    ``diff().astype(bool)`` which raises
    ``TypeError: boolean value of NA is ambiguous`` unless NA values
    are handled before the cast.
    """
    n = 50
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2025-01-01", periods=n, freq="1s", tz="UTC"
            ),
            "latitude": [48.0 + i * 0.001 for i in range(n)],
            "longitude": [2.0 + i * 0.001 for i in range(n)],
            "altitude": [35000.0] * n,
            "groundspeed": [450.0] * n,
            "track": [180.0] * n,
            "vertical_rate": [0.0] * n,
            # pyarrow bool with NA — reproduces post-resample state
            "onground": pd.array(
                [False] * 20 + [None] * 10 + [False] * 20,
                dtype="bool[pyarrow]",
            ),
        }
    )

    filt = FilterClustering()
    result = filt.apply(df)

    assert len(result) == n
    assert "onground" in result.columns


def ground_movement() -> Flight:
    """Surface positions resampled to 1 s, as float64 (numpy) columns."""
    g = full_flight_short.last("20 min").query('bds == "06"')
    assert g is not None
    g = g.resample("1s").compute_xy(Lambert93())
    columns = ["x", "y", "groundspeed", "track"]
    return g.assign(
        **{c: g.data[c].astype("float64") for c in columns},
        altitude=0.0,
        vertical_rate=0.0,
    )


def test_kalman_smoother_ground() -> None:
    # On the ground, the altitude does not vary: the measurement noise must
    # stay invertible.
    g = ground_movement()
    h = g.filter(KalmanSmoother6D())
    assert h.data.x.notna().all()
    assert g.distance(h).lateral.max() < 0.05


def test_kalman_smoother_without_velocity() -> None:
    # Some aircraft send no groundspeed nor track angle on the ground: the
    # positions alone must be smoothed.
    g = ground_movement().assign(groundspeed=np.nan, track=np.nan)
    h = g.filter(KalmanSmoother6D())
    assert h.data.x.notna().all()
    assert g.distance(h).lateral.max() < 0.05

    f = g.filter(KalmanFilter6D())
    assert f.data.x.notna().all()


def test_kalman_smoother_irregular() -> None:
    # The time step follows the timestamps: no need to resample
    n, speed = 60, 10.0  # m/s
    t = np.cumsum(np.random.default_rng(1).uniform(0.2, 3, n))
    flight = Flight(
        pd.DataFrame(
            {
                "timestamp": pd.Timestamp("2025-01-01", tz="UTC")
                + pd.to_timedelta(t, unit="s"),
                "icao24": "abcdef",
                "callsign": "TEST",
                "x": speed * t,
                "y": 0.0,
                "altitude": 0.0,
                "groundspeed": np.nan,
                "track": np.nan,
                "vertical_rate": 0.0,
            }
        )
    )
    smoothed = flight.filter(KalmanSmoother6D()).data
    assert (smoothed.x - speed * t).abs().max() < 1
    assert (smoothed.groundspeed * 0.514444 - speed).abs().max() < 0.5


def test_kalman_smoother_aligned() -> None:
    # A straight line flown at constant speed: the smoothed positions are
    # the measured ones, not shifted by one time step along the track.
    n, speed = 60, 10.0  # m/s
    t = np.arange(n, dtype=float)
    noise = np.random.default_rng(0).normal(0, 0.5, n)
    flight = Flight(
        pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2025-01-01", periods=n, freq="1s", tz="UTC"
                ),
                "icao24": "abcdef",
                "callsign": "TEST",
                "latitude": 48.0,
                "longitude": 2.0,
                "x": speed * t + noise,
                "y": noise[::-1],
                "altitude": 0.0,
                "groundspeed": speed / 0.514444,  # kts
                "track": 90.0,
                "vertical_rate": 0.0,
            }
        )
    )
    smoothed = flight.filter(KalmanSmoother6D()).data
    assert (smoothed.x - speed * t).abs().max() < 1


def test_kalman_taxiway_float64() -> None:
    # float64 columns: the first state, read from the data frame, is
    # read-only with pandas copy-on-write.
    g = ground_movement()
    h = g.filter(KalmanTaxiway(airport="LFBO", projection=Lambert93()))
    assert h.data.x.notna().all()


def test_kalman_taxiway_missing_positions() -> None:
    # missing positions (resample with how=None) and a pyproj projection
    from traffic.data.samples import noisy_time_issue

    flight = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    ground = flight.last("90s").assign(
        groundspeed=np.nan, track=np.nan, vertical_rate=np.nan
    )
    projection = ground.projection()
    resampled = ground.resample("1s", how=None).compute_xy(projection)
    assert resampled.data.x.isna().any()
    snapped = resampled.filter(
        KalmanTaxiway(airport="LSZH", projection=projection), strategy=None
    )
    assert snapped.data.x.notna().all()


def test_kalman_taxiway_route() -> None:
    # the lines are restricted to the most likely route (Viterbi)
    from traffic.data.samples import noisy_time_issue

    flight = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    ground = flight.last("90s").assign(
        groundspeed=np.nan, track=np.nan, vertical_rate=np.nan
    )
    projection = ground.projection()
    resampled = ground.resample("1s", how=None).compute_xy(projection)
    taxiway = KalmanTaxiway(airport="LSZH", projection=projection, route=True)
    snapped = resampled.filter(taxiway, strategy=None)
    assert snapped.data.x.notna().all()
    assert taxiway.allowed is not None
    assert all(lines for lines in taxiway.allowed)
    # within a few metres of the measured positions
    measured = resampled.data.dropna(subset=["x"])
    distance = np.hypot(
        snapped.data.x[measured.index] - measured.x,
        snapped.data.y[measured.index] - measured.y,
    )
    assert distance.median() < 10
