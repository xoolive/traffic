"""Generate the Altair charts used by the trajectory cleaning guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_cleaning_charts.py

Each chart is saved as a Vega-Lite specification with inlined data.
"""

import json

import altair as alt
from chart_style import (
    BLUE,
    ORANGE,
    OUTPUT_DIR,
    RED,
    WIDTH,
    code,
    code_legend,
    save,
)

import pandas as pd
from traffic.core import Flight
from traffic.data.samples import noisy_takeoff, noisy_time_issue

DOMAIN = ["groundspeed", "compute_gs"]
RANGE = [ORANGE, BLUE]

TIME = alt.X(
    "timestamp:T",
    scale=alt.Scale(type="utc"),
    axis=alt.Axis(format="%H:%M", title=None),
)


def iso(timestamp: pd.Series) -> pd.Series:
    return pd.to_datetime(timestamp, utc=True).dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def speeds(flight: Flight) -> pd.DataFrame:
    data = flight.cumulative_distance().data
    return pd.concat(
        pd.DataFrame(
            {
                "timestamp": iso(data.timestamp),
                "speed": data[column].astype(float),
                "source": column,
            }
        )
        for column in DOMAIN
    ).dropna()


def speed_panel(
    flight: Flight, title: str | alt.Title, top: float
) -> alt.LayerChart:
    data = speeds(flight)
    data = data.assign(speed=data.speed.clip(upper=top))
    y = alt.Y(
        "speed:Q", scale=alt.Scale(domain=[0, top]), title="speed (in kts)"
    )
    color = alt.Color(
        "source:N",
        title=None,
        scale=alt.Scale(domain=DOMAIN, range=RANGE),
        legend=code_legend(),
    )
    base = alt.Chart(data).encode(TIME, y, color)
    return alt.layer(
        base.transform_filter("datum.source == 'compute_gs'").mark_line(
            strokeWidth=1, clip=True
        ),
        base.transform_filter("datum.source == 'groundspeed'").mark_line(
            strokeWidth=2, strokeDash=[4, 2]
        ),
    ).properties(width=WIDTH, height=180, title=title)


def received() -> Flight:
    """noisy_takeoff, with one point per received position."""
    return noisy_takeoff.drop_duplicates("last_position").assign(
        timestamp=lambda df: df.last_position
    )


def repeated_raw() -> alt.LayerChart:
    """The computed speed of the raw data."""
    return speed_panel(noisy_takeoff, code("noisy_takeoff"), 800)


def repeated_cleaned() -> alt.LayerChart:
    """The computed speed, with one point per received position."""
    return speed_panel(received(), "one point per received position", 800)


def repeated_zoom() -> alt.LayerChart:
    """The distance flown over 30 seconds: stairs vs a straight line."""
    start = pd.Timestamp("2019-11-11 17:45:30Z")
    stop = pd.Timestamp("2019-11-11 17:46:00Z")
    data = noisy_takeoff.cumulative_distance(compute_gs=False).data
    data = data[data.timestamp.between(start, stop)]
    distance = (data.cumdist - data.cumdist.iloc[0]).astype(float).values
    names = ["timestamp", "last_position"]
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "time": iso(data.timestamp).values,
                    "distance": distance,
                    "name": names[0],
                }
            ),
            pd.DataFrame(
                {
                    "time": iso(data.last_position).values,
                    "distance": distance,
                    "name": names[1],
                }
            ).drop_duplicates("time"),
        ]
    )
    x = alt.X(
        "time:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M:%S", title=None),
    )
    y = alt.Y("distance:Q", title="distance flown (in nm)")
    color = alt.Color(
        "name:N",
        title=None,
        scale=alt.Scale(domain=names, range=[RED, BLUE]),
        legend=code_legend(),
    )
    base = alt.Chart(frame).encode(x, y, color)
    return alt.layer(
        base.mark_line(strokeWidth=1, opacity=0.6),
        base.mark_circle(size=40, opacity=0.9),
    ).properties(width=WIDTH, height=260)


def time_issue() -> alt.VConcatChart:
    flight = noisy_time_issue.between("2022-07-13 12:30", "2022-07-13 12:45")
    return alt.vconcat(
        speed_panel(flight, code("noisy_time_issue"), 1500),
        speed_panel(
            flight.drop_duplicates(["latitude", "longitude"]),
            code('drop_duplicates(["latitude", "longitude"])'),
            1500,
        ),
    )


def takeoff_map() -> None:
    """A GeoJSON file for the Leaflet map of noisy_takeoff.

    Consecutive lines with the same position are grouped in one point.
    """
    data = noisy_takeoff.data
    position = data[["latitude", "longitude"]].astype(float)
    run = position.diff().abs().sum(axis=1).ne(0).astype(int).cumsum()
    features = []
    for _, group in data.groupby(run.values, sort=True):
        first, last = group.iloc[0], group.iloc[-1]
        received = pd.Timestamp(first.last_position)
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        round(float(first.longitude), 6),
                        round(float(first.latitude), 6),
                    ],
                },
                "properties": {
                    "count": len(group),
                    "first": f"{first.timestamp:%H:%M:%S}",
                    "last": f"{last.timestamp:%H:%M:%S}",
                    "received": f"{received:%H:%M:%S.%f}"[:-3],
                },
            }
        )
    collection = {"type": "FeatureCollection", "features": features}
    path = OUTPUT_DIR.parent / "maps" / "cleaning-takeoff.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, separators=(",", ":")) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


def altitude() -> alt.VConcatChart:
    """The altitude of noisy_takeoff, and a zoom on 90 seconds of climb."""
    data = noisy_takeoff.data[["timestamp", "altitude"]].dropna()
    data = data.assign(
        timestamp=iso(data.timestamp), altitude=data.altitude.astype(float)
    )
    y = alt.Y(
        "altitude:Q", title="altitude (in ft)", scale=alt.Scale(zero=False)
    )
    full = (
        alt.Chart(data)
        .mark_line(color=BLUE, strokeWidth=1)
        .encode(TIME, y)
        .properties(width=WIDTH, height=180, title=code("noisy_takeoff"))
    )
    start, stop = "2019-11-11T17:44:00", "2019-11-11T17:45:30"
    zoomed = data[(data.timestamp >= start) & (data.timestamp <= stop)]
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M:%S", title=None),
    )
    zoom = (
        alt.Chart(zoomed)
        .mark_line(color=BLUE, strokeWidth=1, point=alt.OverlayMarkDef(size=20))
        .encode(x, y)
        .properties(width=WIDTH, height=180, title="from 17:44:00 to 17:45:30")
    )
    return alt.vconcat(full, zoom)


def main() -> None:
    takeoff_map()
    save(altitude(), "cleaning-altitude")
    save(repeated_raw(), "cleaning-repeated-raw")
    save(repeated_zoom(), "cleaning-repeated-zoom")
    save(repeated_cleaned(), "cleaning-repeated-cleaned")
    save(time_issue(), "cleaning-time-issue")


if __name__ == "__main__":
    main()
