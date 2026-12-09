import pytest
from cartes.crs import Lambert93  # type: ignore

import numpy as np
import pandas as pd
from traffic.algorithms.filters.aggressive import FilterClustering
from traffic.algorithms.filters.ekf import EKF
from traffic.algorithms.filters.kalman import KalmanFilter6D, KalmanSmoother6D
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway
from traffic.core import Flight
from traffic.data.samples import full_flight_short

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
    # TODO the filter should work with partial measurements
    f = subset.resample("1s")
    assert f is not None
    g = f.filter(EKF())
    distance = g.distance(f)

    # assert distance.lateral.max() <  # currently 0
    assert distance.vertical.max() < 50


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
