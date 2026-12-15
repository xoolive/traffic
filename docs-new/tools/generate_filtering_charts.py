"""Generate the Altair charts used by the trajectory filtering guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_filtering_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt
from cartes.crs import EuroPP
from chart_style import (
    BLUE,
    GREEN,
    GREY,
    ORANGE,
    RED,
    TEAL,
    WIDTH,
    YELLOW,
    code,
    code_legend,
    save,
    save_tracks,
)

import numpy as np
import pandas as pd
from traffic.algorithms.filters import FilterBase, FilterMean, FilterMedian
from traffic.algorithms.filters.aggressive import (
    FilterClustering,
    FilterDerivative,
)
from traffic.algorithms.filters.consistency import FilterConsistency
from traffic.algorithms.filters.kalman import (
    KalmanFilter6D,
    KalmanSmoother6D,
    grid_convergence,
)
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway
from traffic.core import Flight
from traffic.data.samples import (
    full_flight_short,
    noisy_landing,
    noisy_takeoff,
    noisy_time_issue,
)

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"

DOMAIN = [
    "raw data",
    "default",
    "aggressive",
    "consistency",
    "Kalman filter",
    "Kalman smoother",
]
FEATURES = [
    ("altitude", "altitude (in ft)"),
    ("track", "track angle (in deg)"),
    ("vertical_rate", "vertical_rate (in ft/min)"),
    ("groundspeed", "groundspeed (in kts)"),
]
COLUMNS = ["timestamp", *(feature for feature, _ in FEATURES)]


def frame(flight: Flight, type_: str) -> pd.DataFrame:
    data = flight.data[COLUMNS].copy()
    for feature, _ in FEATURES:
        data[feature] = data[feature].astype(float).round(1)
    return data.assign(type=type_)


def comparison(raw: Flight, filtered: Flight, type_: str) -> alt.VConcatChart:
    """Raw and filtered features, as on the former Sphinx documentation."""
    data = pd.concat([frame(raw, "raw data"), frame(filtered, type_)])
    color = alt.Color(
        "type:N",
        scale=alt.Scale(domain=DOMAIN),
        legend=alt.Legend(title=None),
    )
    base = alt.Chart(data).encode(
        alt.X(
            "utcyearmonthdatehoursminutesseconds(timestamp)",
            axis=alt.Axis(format="%H:%M", title=None),
        ),
        color,
    )

    def panel(feature: str, title: str) -> alt.LayerChart:
        y = alt.Y(feature, scale=alt.Scale(zero=False), title=None)
        return (
            base.mark_line()
            .encode(y)
            .properties(width=(WIDTH - 40) // 2, height=150, title=title)
        )

    return alt.vconcat(
        alt.concat(panel(*FEATURES[0]), panel(*FEATURES[1])),
        alt.concat(panel(*FEATURES[2]), panel(*FEATURES[3])),
    ).configure_axisX(format="%H:%M", title=None)


def airborne() -> Flight:
    flight = (
        full_flight_short.compute_xy(EuroPP())
        .query('bds in ["05", "09"]')
        .resample("1s")
    )
    columns = ["x", "y", "altitude", "groundspeed", "track", "vertical_rate"]
    return flight.assign(
        **{column: flight.data[column].astype(float) for column in columns}
    )


def outliers() -> alt.LayerChart:
    flight = airborne()
    rng = np.random.default_rng(1)
    altitude = flight.data.altitude.to_numpy().copy()
    spikes = rng.choice(len(altitude), 30, replace=False)
    altitude[spikes] += 5000
    noisy = flight.assign(altitude=altitude)

    raw = noisy.data[["timestamp", "altitude"]].assign(type="raw data")
    lines = pd.concat(
        noisy.filter(filter_)
        .data[["timestamp", "altitude"]]
        .iloc[::5]
        .assign(type=name)
        for name, filter_ in [
            ("Kalman filter", KalmanFilter6D()),
            ("Kalman smoother", KalmanSmoother6D()),
        ]
    )
    color = alt.Color(
        "type:N",
        # same colours as in the comparison charts
        scale=alt.Scale(
            domain=["raw data", "Kalman filter", "Kalman smoother"],
            range=[BLUE, GREEN, YELLOW],
        ),
        legend=alt.Legend(title=None),
    )
    x = alt.X("timestamp:T", title=None, axis=alt.Axis(format="%H:%M"))
    y = alt.Y("altitude:Q", title="altitude (in ft)")
    zoom = alt.selection_interval(encodings=["x"], bind="scales")
    return (
        alt.layer(
            alt.Chart(raw).mark_circle(size=20).encode(x, y, color),
            alt.Chart(lines).mark_line().encode(x, y, color),
        )
        .add_params(zoom)
        .properties(width=WIDTH, height=250)
    )


def convergence() -> alt.LayerChart:
    flight = airborne()
    data = flight.data
    dx = np.gradient(data.x.to_numpy(), 1.0)
    dy = np.gradient(data.y.to_numpy(), 1.0)
    gap = (np.degrees(np.arctan2(dx, dy)) - data.track + 180) % 360 - 180
    chart_data = pd.DataFrame(
        {
            "timestamp": data.timestamp,
            "positions": gap.rolling(15, center=True).median().round(2),
            "estimated": np.round(grid_convergence(data), 2),
        }
    ).iloc[::3]
    x = alt.X("timestamp:T", title=None, axis=alt.Axis(format="%H:%M"))
    color = alt.Color(
        "variable:N",
        title=None,
        legend=alt.Legend(orient="bottom"),
        scale=alt.Scale(
            domain=["positions", "estimated"],
            range=[GREY, BLUE],
        ),
    )
    y = alt.Y(
        "angle:Q", title="angle (in deg)", scale=alt.Scale(domain=[0, 10])
    )
    base = alt.Chart(chart_data).transform_fold(
        ["positions", "estimated"], as_=["variable", "angle"]
    )
    return alt.layer(
        base.transform_filter("datum.variable == 'positions'")
        .mark_circle(size=20)
        .encode(x, y, color),
        base.transform_filter("datum.variable == 'estimated'")
        .mark_line()
        .encode(x, y, color),
    ).properties(width=WIDTH, height=200)


# -- Rolling windows, derivative and clustering filters --

UNFILTERED = "unfiltered"


def altitude_frame(data: pd.DataFrame, name: str) -> pd.DataFrame:
    return data[["timestamp", "altitude"]].assign(
        altitude=lambda df: df.altitude.astype(float), name=name
    )


FILTER_COLORS = {
    UNFILTERED: BLUE,
    "FilterMean(altitude=11)": ORANGE,
    "FilterMedian(altitude=11)": GREEN,
    "FilterDerivative()": ORANGE,
    "FilterClustering()": RED,
}


def filter_chart(
    raw: pd.DataFrame,
    filtered: dict[str, pd.DataFrame],
    domain: list[str],
    height: int = 220,
) -> alt.LayerChart:
    """Raw altitude as points, filtered altitudes as lines.

    `domain` lists all the names of the chart, so that panels of the same
    chart share their colours.
    """
    color = alt.Color(
        "name:N",
        title=None,
        scale=alt.Scale(
            domain=domain, range=[FILTER_COLORS[name] for name in domain]
        ),
        legend=code_legend(),
    )
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M:%S", title=None),
    )
    y = alt.Y("altitude:Q", title="altitude (in ft)")
    lines = pd.concat(
        altitude_frame(data, name) for name, data in filtered.items()
    )
    return alt.layer(
        alt.Chart(altitude_frame(raw, UNFILTERED))
        .mark_circle(size=25, opacity=0.8)
        .encode(x, y, color),
        alt.Chart(lines).mark_line(strokeWidth=2).encode(x, y, color),
    ).properties(width=WIDTH, height=height)


def apply(filter_: FilterBase, data: pd.DataFrame) -> pd.DataFrame:
    return filter_.apply(data.copy())


def landing_altitude() -> alt.LayerChart:
    """The raw altitude of noisy_landing."""
    data = altitude_frame(noisy_landing.data, UNFILTERED)
    return (
        alt.Chart(data)
        .mark_circle(size=12, color=BLUE)
        .encode(
            alt.X(
                "timestamp:T",
                scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%H:%M", title=None),
            ),
            alt.Y("altitude:Q", title="altitude (in ft)"),
        )
        .properties(width=WIDTH, height=220)
    )


def rolling() -> alt.LayerChart:
    """Moving mean and moving median, kernel 11, on noisy_landing."""
    data = noisy_landing.data[["timestamp", "altitude"]]
    data = data.assign(altitude=data.altitude.astype(float))
    start = pd.Timestamp("2019-11-11 17:56:30Z")
    stop = pd.Timestamp("2019-11-11 17:58:30Z")

    def cut(df: pd.DataFrame) -> pd.DataFrame:
        return df[df.timestamp.between(start, stop)]

    return filter_chart(
        cut(data),
        {
            "FilterMean(altitude=11)": cut(
                apply(FilterMean(altitude=11), data)
            ),
            "FilterMedian(altitude=11)": cut(
                apply(FilterMedian(altitude=11), data)
            ),
        },
        [UNFILTERED, "FilterMean(altitude=11)", "FilterMedian(altitude=11)"],
    )


def clean_altitude() -> pd.DataFrame:
    """The altitude of full_flight_short, a clean signal, every second."""
    flight = full_flight_short.query('bds in ["05", "09"]').resample("1s")
    data = flight.data[["timestamp", "altitude"]]
    return data.assign(altitude=data.altitude.astype(float)).reset_index(
        drop=True
    )


def inject(data: pd.DataFrame, groups: list[tuple[int, int]]) -> pd.DataFrame:
    """Add 20,000 ft to groups of consecutive altitudes (start, length)."""
    altitude = data.altitude.to_numpy().copy()
    for start, length in groups:
        altitude[start : start + length] += 20000
    return data.assign(altitude=altitude)


def derivative() -> alt.VConcatChart:
    """Groups of 4 and 10 consecutive outliers: median vs derivative."""
    data = inject(clean_altitude(), [(600, 4), (640, 10)])
    window = slice(580, 670)
    raw = data.iloc[window]
    median = apply(FilterMedian(altitude=11), data).iloc[window]
    deriv = apply(FilterDerivative(), data).iloc[window]
    domain = [UNFILTERED, "FilterMedian(altitude=11)", "FilterDerivative()"]
    return alt.vconcat(
        filter_chart(raw, {"FilterMedian(altitude=11)": median}, domain, 160),
        filter_chart(raw, {"FilterDerivative()": deriv}, domain, 160),
    )


def clustering() -> alt.VConcatChart:
    """15 outliers at the start: derivative vs clustering."""
    data = inject(clean_altitude(), [(0, 15)])
    window = slice(0, 60)
    raw = data.iloc[window]
    deriv = apply(FilterDerivative(), data).iloc[window]
    clusters = apply(FilterClustering(), data).iloc[window]
    domain = [UNFILTERED, "FilterDerivative()", "FilterClustering()"]
    return alt.vconcat(
        filter_chart(raw, {"FilterDerivative()": deriv}, domain, 160),
        filter_chart(raw, {"FilterClustering()": clusters}, domain, 160),
    )


# The noisy samples of the cleaning page

NOISY_FILTERS = {
    "unfiltered": BLUE,
    '"default"': ORANGE,
    '"aggressive"': RED,
    "FilterConsistency()": TEAL,
    "KalmanSmoother6D()": YELLOW,
}


def takeoff_filtered() -> dict[str, pd.DataFrame]:
    """noisy_takeoff as it comes, before any cleaning."""
    flight = noisy_takeoff.compute_xy()
    return {
        "unfiltered": flight.data,
        '"default"': flight.filter().data,
        '"aggressive"': flight.filter("aggressive").data,
        "FilterConsistency()": flight.filter(FilterConsistency()).data,
        "KalmanSmoother6D()": flight.filter(KalmanSmoother6D()).data,
    }


def takeoff_panels(
    filtered: dict[str, pd.DataFrame], feature: str, title: str, top: int
) -> alt.VConcatChart:
    """One small panel per filter, with the taxi shaded."""
    ground = noisy_takeoff.data.query("onground").timestamp
    band = pd.DataFrame({"start": [ground.min()], "stop": [ground.max()]})
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M", title=None),
    )
    panels = []
    for name, data in filtered.items():
        frame = data[["timestamp", feature]].assign(
            value=lambda df: df[feature].astype(float).clip(upper=top)
        )
        y = alt.Y(
            "value:Q",
            title=title if not panels else None,
            scale=alt.Scale(domain=[0, top]),
            axis=alt.Axis(tickCount=3),
        )
        mark = (
            alt.Chart(frame).mark_circle(size=6, color=NOISY_FILTERS[name])
            if name == "unfiltered"
            else alt.Chart(frame).mark_line(
                strokeWidth=1.5, color=NOISY_FILTERS[name]
            )
        )
        panels.append(
            alt.layer(
                alt.Chart(band)
                .mark_rect(opacity=0.12, color="#888")
                .encode(
                    alt.X("start:T", scale=alt.Scale(type="utc")),
                    alt.X2("stop:T"),
                ),
                mark.encode(x, y),
            ).properties(width=WIDTH, height=70, title=code(name, fontSize=15))
        )
    return alt.vconcat(*panels, spacing=8)


def mask_after_landing(flight: Flight) -> Flight:
    """The velocity is not updated anymore after the last change of
    groundspeed (on the ground in Zurich)."""
    data = flight.data
    last = data.timestamp[data.groundspeed.diff() != 0].max()
    return flight.assign(
        **{
            column: data[column].where(data.timestamp < last)
            for column in ["groundspeed", "track", "vertical_rate"]
        }
    )


def distance_to_positions(flight: Flight) -> pd.DataFrame:
    smoothed = flight.filter(KalmanSmoother6D()).data.reset_index(drop=True)
    data = flight.data.reset_index(drop=True)
    distance = np.hypot(
        smoothed.x.astype(float) - data.x.astype(float),
        smoothed.y.astype(float) - data.y.astype(float),
    )
    return (
        pd.DataFrame({"timestamp": data.timestamp, "distance": distance})
        .set_index("timestamp")
        .resample("30s")
        .max()
        .dropna()
        .reset_index()
    )


def time_issue_map() -> None:
    """Measured and smoothed positions of noisy_time_issue, for Leaflet."""
    deduplicated = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    masked = mask_after_landing(deduplicated)
    projection = masked.projection()
    euro = EuroPP()
    save_tracks(
        "filtering-noisy-time-issue",
        [
            {
                "name": "measured positions",
                "color": BLUE,
                "markers": True,
                "flight": masked,
            },
            {
                "name": "KalmanSmoother6D(), centred projection",
                "color": ORANGE,
                "flight": masked.compute_xy(projection)
                .filter(KalmanSmoother6D())
                .compute_latlon_from_xy(projection),
            },
            {
                "name": "KalmanSmoother6D(), EuroPP()",
                "color": ORANGE,
                "dashed": True,
                "flight": masked.compute_xy(euro)
                .filter(KalmanSmoother6D())
                .compute_latlon_from_xy(euro),
            },
        ],
        view={"center": [41.95, -5.45], "zoom": 9},
    )


def time_issue_zurich() -> None:
    """On the ground in Zurich: KalmanTaxiway on the landing roll only."""
    deduplicated = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    masked = mask_after_landing(deduplicated)
    data = deduplicated.data
    last = data.timestamp[data.groundspeed.diff() != 0].max()
    projection = masked.projection()
    smoothed = (
        masked.compute_xy(projection)
        .filter(KalmanSmoother6D())
        .compute_latlon_from_xy(projection)
    )
    ground = masked.after(last, strict=False)
    local = ground.projection()  # centred on Zurich
    snapped = (
        ground.resample("1s", how=None)
        .compute_xy(local)
        .filter(KalmanTaxiway(airport="LSZH", projection=local), strategy=None)
        .compute_latlon_from_xy(local)
    )
    window = masked.data.timestamp >= last
    save_tracks(
        "filtering-noisy-time-issue-zurich",
        [
            {
                "name": "KalmanSmoother6D(), centred projection",
                "color": ORANGE,
                "flight": Flight(smoothed.data[window.to_numpy()]),
            },
            {
                "name": "KalmanTaxiway(), on the ground",
                "color": RED,
                "flight": snapped,
            },
            {
                "name": "measured positions",
                "color": BLUE,
                "markers": True,
                "flight": Flight(masked.data[window]),
            },
        ],
        # the track on the left, away from the control
        view={"center": [47.4655, 8.5620], "zoom": 15},
    )


def time_issue_distance() -> alt.Chart:
    """Distance between the smoothed and the measured positions."""
    deduplicated = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
    masked = mask_after_landing(deduplicated)
    cases = {
        "EuroPP()": masked.compute_xy(EuroPP()),
        "centred projection": deduplicated.compute_xy(),
        "centred projection, stale velocity removed": masked.compute_xy(),
    }
    data = pd.concat(
        distance_to_positions(flight).assign(name=name)
        for name, flight in cases.items()
    )
    return (
        alt.Chart(data)
        .mark_line(strokeWidth=2)
        .encode(
            alt.X(
                "timestamp:T",
                scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%H:%M", title=None),
            ),
            alt.Y(
                "distance:Q",
                title="distance to the measured positions (in m, log scale)",
                scale=alt.Scale(type="log", domain=[10, 10000]),
            ),
            alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=list(cases), range=[YELLOW, GREY, YELLOW]
                ),
            ),
            alt.StrokeDash(
                "name:N",
                scale=alt.Scale(
                    domain=list(cases), range=[[6, 4], [2, 2], [1, 0]]
                ),
            ),
        )
        .properties(width=WIDTH, height=200)
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    flight = noisy_landing
    flight_xy = noisy_landing.compute_xy(EuroPP())
    filters = {
        "default": flight.filter(),
        "aggressive": flight.filter("aggressive"),
        "consistency": flight.filter(FilterConsistency()),
        "kalman": flight_xy.filter(KalmanFilter6D()),
        "smoother": flight_xy.filter(KalmanSmoother6D()),
    }
    types = {
        "kalman": "Kalman filter",
        "smoother": "Kalman smoother",
    }
    for name, filtered in filters.items():
        chart = comparison(flight, filtered, types.get(name, name))
        save(chart, f"filtering-{name}")
    save(landing_altitude(), "filtering-landing-altitude")
    save(rolling(), "filtering-rolling")
    save(derivative(), "filtering-derivative")
    save(clustering(), "filtering-clustering")
    save(outliers(), "filtering-outliers")
    save(convergence(), "filtering-convergence")
    takeoff = takeoff_filtered()
    save(
        takeoff_panels(takeoff, "altitude", "altitude (in ft)", 40000),
        "filtering-noisy-takeoff-altitude",
    )
    save(
        takeoff_panels(takeoff, "groundspeed", "groundspeed (in kts)", 400),
        "filtering-noisy-takeoff-groundspeed",
    )
    save(time_issue_distance(), "filtering-noisy-time-issue")
    time_issue_map()
    time_issue_zurich()


if __name__ == "__main__":
    main()
