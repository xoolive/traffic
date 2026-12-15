"""Generate the Leaflet maps used by the taxiway guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_taxiway_charts.py

The surface positions of AFR76FH and DLH97E were recorded at Toulouse airport
(raw ADS-B messages, BDS 0,6) and are stored in tools/data.
"""

from pathlib import Path

from chart_style import BLUE, GREEN, ORANGE, RED, save_tracks

import numpy as np
import pandas as pd
from traffic.algorithms.filters.kalman import KalmanSmoother6D
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway
from traffic.core import Flight
from traffic.data.samples import noisy_time_issue

DATA_DIR = Path(__file__).parent / "data"
CELL = 180 / 2**20  # the grid of the coarse surface positions


def ground_tracks(
    flight: Flight, airport: str, route: bool = True
) -> list[dict[str, object]]:
    """The smoother, KalmanTaxiway and the measured positions."""
    local = flight.projection()
    resampled = flight.resample("1s", how=None).compute_xy(local)

    def latlon(f: Flight) -> Flight:
        return f.compute_latlon_from_xy(local)

    tracks: list[dict[str, object]] = [
        {
            "name": "KalmanSmoother6D()",
            "color": ORANGE,
            "flight": latlon(
                resampled.filter(KalmanSmoother6D(), strategy=None)
            ),
        },
        {
            "name": "KalmanTaxiway()",
            "color": GREEN,
            "flight": latlon(
                resampled.filter(
                    KalmanTaxiway(airport=airport, projection=local),
                    strategy=None,
                )
            ),
        },
    ]
    if route:
        tracks.append(
            {
                "name": "KalmanTaxiway(route=True)",
                "color": RED,
                "flight": latlon(
                    resampled.filter(
                        KalmanTaxiway(
                            airport=airport, projection=local, route=True
                        ),
                        strategy=None,
                    )
                ),
            }
        )
    tracks.append(
        {
            "name": "measured positions",
            "color": BLUE,
            "markers": True,
            "radius": 1.5,
            "flight": flight,
        }
    )
    return tracks


def coarse_positions(name: str) -> Flight:
    flight = Flight(pd.read_parquet(DATA_DIR / f"{name}.parquet"))
    return flight.assign(altitude=0.0, vertical_rate=0.0)


def taxiway_grid() -> None:
    """AFR76FH (AF6103), Toulouse, 7 October 2024: positions on a grid of
    180/2**20 degrees, no ground speed nor track."""
    flight = coarse_positions("afr76fh")
    flight = flight.assign(
        latitude=flight.data.latitude + CELL / 2,  # centre of the cell
        longitude=flight.data.longitude + CELL / 2,
    )
    save_tracks(
        "taxiway-grid",
        ground_tracks(flight, "LFBO"),
        # the turns near the terminal, where the staircase shows
        view={"center": [43.62896, 1.36818], "zoom": 16},
    )


def taxiway_gap() -> None:
    """noisy_time_issue on the ground in Zurich."""
    flight = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    last = flight.data.timestamp[flight.data.groundspeed.diff() != 0].max()
    ground = flight.after(last, strict=False).assign(
        groundspeed=np.nan, track=np.nan, vertical_rate=np.nan
    )
    save_tracks(
        "taxiway-gap",
        ground_tracks(ground, "LSZH", route=False),
        # the track on the left, away from the control
        view={"center": [47.4655, 8.5620], "zoom": 15},
    )


def taxiway_drift() -> None:
    """DLH97E (LH1097), Toulouse, 10 October 2018: inertial positions,
    re-registered at the start of the takeoff roll."""
    flight = coarse_positions("dlh97e")
    save_tracks(
        "taxiway-drift",
        ground_tracks(flight, "LFBO"),
        view={"center": [43.63429, 1.36344], "zoom": 16},
    )


def main() -> None:
    taxiway_grid()
    taxiway_gap()
    taxiway_drift()


if __name__ == "__main__":
    main()
