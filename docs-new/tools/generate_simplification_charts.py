"""Generate the Altair charts used by the simplification, resampling and
interpolation guides.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_simplification_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt
from chart_style import (
    BLUE,
    GREEN,
    GREY,
    ORANGE,
    RED,
    TEAL,
    WIDTH,
    code,
    code_legend,
    save,
    save_tracks,
)

import numpy as np
import pandas as pd
from traffic.algorithms.filters.kalman import KalmanSmoother6D
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway
from traffic.core import Flight
from traffic.data.samples import (
    elal747,
    noisy_time_issue,
    quickstart,
    texas_longhorn,
)

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"

TIME = alt.X(
    "utcyearmonthdatehoursminutesseconds(timestamp):T",
    axis=alt.Axis(format="%H:%M", title=None),
)


def frame(flight: Flight, name: str, *columns: str) -> pd.DataFrame:
    return flight.data[["timestamp", *columns]].assign(name=name)


# -- Simplification --


DATA_DIR = Path(__file__).parent / "data"


def simplify_by_altitude(
    flight: Flight, tolerances: tuple[float, ...] = (50, 150, 500)
) -> Flight:
    """As in the simplification guide."""
    data = flight.data.dropna(subset=["altitude"]).reset_index(drop=True)
    band = np.digitize(data.altitude, [10_000, 25_000])
    start = np.flatnonzero(np.diff(band, prepend=-1))
    stop = np.r_[start[1:], len(data)]
    parts = [
        Flight(data.iloc[max(a - 1, 0) : b]).simplify(tolerances[band[a]]).data
        for a, b in zip(start, stop)
    ]
    return Flight(pd.concat(parts).drop_duplicates("timestamp"))


def simplification_bands() -> None:
    """EZY92QC, Amsterdam to Manchester with a holding pattern (OpenSky,
    15 July 2026, resampled to 1 s; extracted from the 30 day map data)."""
    flight = Flight(pd.read_parquet(DATA_DIR / "ezy92qc.parquet"))
    uniform, bands = flight.simplify(500), simplify_by_altitude(flight)
    save_tracks(
        "simplification-bands",
        [
            {
                "name": f"original ({len(flight)} points)",
                "color": BLUE,
                "flight": flight,
            },
            {
                "name": f"simplify_by_altitude() ({len(bands)} points)",
                "color": ORANGE,
                "markers": True,
                "flight": bands,
            },
            {
                "name": f"simplify(500) ({len(uniform)} points)",
                "color": RED,
                "markers": True,
                "flight": uniform,
            },
        ],
        view={"center": [53.68, -2.45], "zoom": 10},
    )


def simplification_map() -> None:
    save_tracks(
        "simplification-map",
        [
            {"name": "original", "color": BLUE, "flight": texas_longhorn},
            {
                "name": "simplify(1e3)",
                "color": ORANGE,
                "markers": True,
                "flight": texas_longhorn.simplify(1e3),
            },
            {
                "name": "simplify(1e4)",
                "color": RED,
                "markers": True,
                "flight": texas_longhorn.simplify(1e4),
            },
        ],
    )


SIMPLE_2D = "simplify(1e4)"
SIMPLE_3D = 'simplify(1e4, altitude="altitude", z_factor=30.48)'


def simplification_altitude() -> alt.VConcatChart:
    original = frame(texas_longhorn, "original", "altitude")
    color = alt.Color(
        "name:N",
        # same colours as the map for the original and simplify(1e4)
        scale=alt.Scale(
            domain=["original", SIMPLE_2D, SIMPLE_3D], range=[BLUE, RED, TEAL]
        ),
        legend=code_legend(),
    )
    y = alt.Y("altitude:Q", title="altitude (in ft)")

    def panel(simplified: Flight, name: str) -> alt.LayerChart:
        data = pd.concat([original, frame(simplified, name, "altitude")])
        return (
            alt.Chart(data)
            .mark_line()
            .encode(TIME, y, color)
            .properties(width=WIDTH, height=180)
        )

    return alt.vconcat(
        panel(texas_longhorn.simplify(1e4), SIMPLE_2D),
        panel(
            texas_longhorn.simplify(1e4, altitude="altitude", z_factor=30.48),
            SIMPLE_3D,
        ),
    )


# -- Resampling --


def resampling_altitude() -> alt.VConcatChart:
    flight = texas_longhorn
    original = frame(flight, "original", "altitude")
    color = alt.Color(
        "name:N",
        scale=alt.Scale(
            domain=["original", "resample('1 min')", "resample('5 min')"],
            range=[BLUE, ORANGE, GREEN],
        ),
        legend=code_legend(),
    )
    y = alt.Y("altitude:Q", title="altitude (in ft)")

    def panel(rule: str) -> alt.LayerChart:
        name = f"resample('{rule}')"
        resampled = frame(flight.resample(rule), name, "altitude")
        data = pd.concat([original, resampled])
        return (
            alt.layer(
                alt.Chart(data).mark_line().encode(TIME, y, color),
                alt.Chart(resampled)
                .mark_circle(size=20)
                .encode(TIME, y, color),
            )
        ).properties(width=WIDTH, height=180)

    return alt.vconcat(panel("1 min"), panel("5 min"))


def resampling_map() -> None:
    flight = texas_longhorn
    save_tracks(
        "resampling-map",
        [
            {
                "name": "resample('1 min')",
                "color": ORANGE,
                "flight": flight.resample("1 min"),
            },
            # the original on top of the 1 min line
            {
                "name": "original",
                "color": BLUE,
                "flight": flight,
                "gap": "2 min",  # show the 8 min gap
            },
            {
                "name": "resample('5 min')",
                "color": GREEN,
                "markers": True,
                "flight": flight.resample("5 min"),
            },
        ],
    )


def resampling_landing() -> alt.LayerChart:
    landing = (
        quickstart.assign_id()
        .next("aligned_on_ils('LFPO')")
        .cumulative_distance(reverse=True)
        .query("cumdist < 10")
        .resample(30)
        .eval()
    )
    data = landing.data[["flight_id", "timestamp", "cumdist", "altitude"]]
    base = alt.Chart(data).encode(
        alt.X(
            "cumdist:Q",
            scale=alt.Scale(reverse=True),
            title="distance to the runway threshold (in nm)",
        ),
        alt.Y(
            "altitude:Q",
            scale=alt.Scale(domain=(0, 4000)),
            title="altitude (in ft)",
        ),
        alt.Detail("flight_id:N"),
        alt.Order("timestamp:T"),
    )
    return alt.layer(
        base.mark_line(color=BLUE, opacity=0.6),
        base.mark_circle(color=ORANGE, size=20),
    ).properties(width=WIDTH, height=280)


# -- Interpolation --


LEVEL_OFF_GAP = (
    pd.Timestamp("2021-10-07 12:15:16Z"),
    pd.Timestamp("2021-10-07 12:16:16Z"),
)


def level_off() -> tuple[Flight, Flight]:
    """MSR799 levels off near 11,000 ft: the reports are removed between
    12:15:16 and 12:16:16 (see issue #579)."""
    flight = quickstart["MSR799"]
    assert flight is not None
    start, stop = LEVEL_OFF_GAP
    timestamp = flight.data.timestamp
    with_gap = Flight(flight.data[(timestamp <= start) | (timestamp >= stop)])
    return flight, with_gap


def resampling_gap() -> alt.VConcatChart:
    flight, with_gap = level_off()
    window = (
        pd.Timestamp("2021-10-07 12:14:30Z"),
        pd.Timestamp("2021-10-07 12:17:00Z"),
    )

    def cut(f: Flight, name: str) -> pd.DataFrame:
        data = frame(f, name, "altitude")
        return data[data.timestamp.between(*window)]

    removed = cut(flight, "removed reports")
    removed = removed[
        removed.timestamp.between(*LEVEL_OFF_GAP, inclusive="neither")
    ]
    domain = ["removed reports", "resampled"]
    color = alt.Color(
        "name:N",
        title=None,
        scale=alt.Scale(domain=domain, range=[GREY, BLUE]),
        legend=alt.Legend(),
    )
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M:%S", title=None),
    )
    y = alt.Y(
        "altitude:Q", title="altitude (in ft)", scale=alt.Scale(zero=False)
    )
    band = (
        alt.Chart(
            pd.DataFrame(
                {"start": [LEVEL_OFF_GAP[0]], "stop": [LEVEL_OFF_GAP[1]]}
            )
        )
        .mark_rect(opacity=0.12, color="#888")
        .encode(
            alt.X("start:T", scale=alt.Scale(type="utc")),
            x2="stop:T",
        )
    )

    def panel(resampled: Flight, title: str) -> alt.LayerChart:
        line = cut(resampled, "resampled")
        return alt.layer(
            band,
            alt.Chart(removed).mark_circle(size=20).encode(x, y, color),
            alt.Chart(line)
            .mark_line(point=alt.OverlayMarkDef(size=12))
            .encode(x, y, color),
        ).properties(width=WIDTH, height=180, title=code(title))

    return alt.vconcat(
        panel(with_gap.resample("1s"), 'resample("1s")'),
        panel(with_gap.resample("1s", how=None), 'resample("1s", how=None)'),
    )


def gap() -> tuple[Flight, Flight]:
    flight = elal747
    t0 = flight.start + (flight.stop - flight.start) * 0.3
    t1 = flight.start + (flight.stop - flight.start) * 0.7
    timestamp = flight.data.timestamp
    with_gap = Flight(flight.data[(timestamp < t0) | (timestamp > t1)])
    return flight, with_gap


def interpolation_gap() -> None:
    flight, with_gap = gap()
    save_tracks(
        "interpolation-gap",
        [
            {
                "name": "resample('1 min')",
                "color": ORANGE,
                "flight": with_gap.resample("1 min"),
            },
            # drawn last, on top
            {"name": "actual trajectory", "color": BLUE, "flight": flight},
        ],
    )


def resampling_great_circle() -> None:
    """AFR006, Paris to New York (OpenSky, 15 July 2026): no position was
    received for four hours over the Atlantic."""
    flight = Flight(pd.read_parquet(DATA_DIR / "afr006.parquet"))
    save_tracks(
        "resampling-great-circle",
        [
            {
                "name": 'resample("1 min")',
                "color": ORANGE,
                "dashed": True,
                "flight": flight.resample("1 min"),
            },
            {
                "name": 'resample("1 min", projection="lcc")',
                "color": ORANGE,
                "flight": flight.resample("1 min", projection="lcc"),
            },
            # drawn last, on top
            {
                "name": "positions received",
                "color": BLUE,
                "flight": flight.resample("15s", how=None),
                "gap": "10 min",
            },
        ],
    )


CELL = 180 / 2**20  # the grid of the positions of AFR76FH


def interpolation_grid() -> None:
    """AFR76FH (AF6103), Toulouse to Paris-Orly, 7 October 2024: surface
    positions on a grid of 180/2**20 degrees, no ground speed nor track."""
    flight = Flight(pd.read_parquet(DATA_DIR / "afr76fh.parquet"))
    flight = flight.assign(
        latitude=flight.data.latitude + CELL / 2,  # centre of the cell
        longitude=flight.data.longitude + CELL / 2,
        altitude=0.0,
        vertical_rate=0.0,
    )
    local = flight.projection()
    resampled = flight.resample("1s", how=None).compute_xy(local)
    smoothed = resampled.filter(KalmanSmoother6D(), strategy=None)
    snapped = resampled.filter(
        KalmanTaxiway(airport="LFBO", projection=local), strategy=None
    )
    save_tracks(
        "interpolation-grid",
        [
            {
                "name": "KalmanSmoother6D()",
                "color": ORANGE,
                "flight": smoothed.compute_latlon_from_xy(local),
            },
            {
                "name": "KalmanTaxiway()",
                "color": RED,
                "flight": snapped.compute_latlon_from_xy(local),
            },
            {
                "name": "measured positions",
                "color": BLUE,
                "markers": True,
                "flight": flight,
            },
        ],
        # zoom on the turns near the terminal, where the staircase shows
        view={"center": [43.62896, 1.36818], "zoom": 17},
    )


def interpolation_taxiway() -> None:
    """noisy_time_issue on the ground in Zurich."""
    flight = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    last = flight.data.timestamp[flight.data.groundspeed.diff() != 0].max()
    ground = flight.after(last, strict=False).assign(
        groundspeed=np.nan, track=np.nan, vertical_rate=np.nan
    )
    local = ground.projection()  # centred on Zurich
    snapped = (
        ground.resample("1s", how=None)
        .compute_xy(local)
        .filter(KalmanTaxiway(airport="LSZH", projection=local), strategy=None)
        .compute_latlon_from_xy(local)
    )
    save_tracks(
        "interpolation-taxiway",
        [
            {"name": "KalmanTaxiway()", "color": RED, "flight": snapped},
            {
                "name": "measured positions",
                "color": BLUE,
                "markers": True,
                "flight": ground,
            },
        ],
        # the track on the left, away from the control
        view={"center": [47.4655, 8.5620], "zoom": 15},
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    simplification_map()
    simplification_bands()
    save(simplification_altitude(), "simplification-altitude")
    save(resampling_altitude(), "resampling-altitude")
    resampling_map()
    save(resampling_landing(), "iteration-landing")
    save(resampling_gap(), "resampling-gap")
    interpolation_gap()
    resampling_great_circle()
    interpolation_grid()
    interpolation_taxiway()


if __name__ == "__main__":
    main()
