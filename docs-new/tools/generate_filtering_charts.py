"""Generate the Altair charts used by the trajectory filtering guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_filtering_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt
from cartes.crs import EuroPP

import numpy as np
import pandas as pd
from traffic.algorithms.filters.consistency import FilterConsistency
from traffic.algorithms.filters.kalman import (
    KalmanFilter6D,
    KalmanSmoother6D,
    grid_convergence,
)
from traffic.core import Flight
from traffic.data.samples import full_flight_short, noisy_landing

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
        legend=alt.Legend(title="Filter type"),
    )
    base = alt.Chart(data).encode(
        alt.X("utcyearmonthdatehoursminutesseconds(timestamp)"), color
    )

    def panel(feature: str, title: str) -> alt.LayerChart:
        y = alt.Y(feature, scale=alt.Scale(zero=False), title=None)
        return (
            base.mark_line()
            .encode(y)
            .properties(width=300, height=150, title=title)
        )

    return (
        alt.vconcat(
            alt.concat(panel(*FEATURES[0]), panel(*FEATURES[1])),
            alt.concat(panel(*FEATURES[2]), panel(*FEATURES[3])),
        )
        .configure_axisX(format="%H:%M", title=None, labelFontSize=12)
        .configure_axisY(labelFontSize=12)
        .configure_legend(orient="bottom", labelFontSize=14, titleFontSize=14)
        .configure_title(anchor="start", fontSize=16)
    )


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
            range=["#4c78a8", "#54a24b", "#eeca3b"],
        ),
        legend=alt.Legend(title="Filter type", orient="bottom"),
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
        .properties(width=650, height=250)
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
            range=["#9e9e9e", "#1f77b4"],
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
    ).properties(width=650, height=200)


def save(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a compact Vega-Lite specification."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(chart.to_json(indent=None) + "\n")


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
    save(outliers(), "filtering-outliers")
    save(convergence(), "filtering-convergence")


if __name__ == "__main__":
    main()
