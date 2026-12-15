"""Generate the Altair charts used by the trajectory cleaning guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_cleaning_charts.py

Each chart is saved as a Vega-Lite specification with inlined data.
"""

import json

import altair as alt
from chart_style import (
    BLUE,
    CODE_FONT,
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
    flight: Flight,
    title: str | alt.Title,
    top: float,
    log: bool = False,
) -> alt.LayerChart:
    """The computed speed against the groundspeed.

    With `log`, the y-axis has a symmetric log scale, which shows both the
    zeros and the very large values.
    """
    data = speeds(flight)
    data = data.assign(speed=data.speed.clip(upper=top))
    if log:
        scale = alt.Scale(type="symlog", constant=30, domain=[0, top])
        axis = alt.Axis(values=[0, 30, 100, 300, 1000, 3000, 10000, 30000])
        y = alt.Y(
            "speed:Q",
            scale=scale,
            axis=axis,
            title="speed (in kts, log scale)",
        )
    else:
        y = alt.Y(
            "speed:Q",
            scale=alt.Scale(domain=[0, top]),
            title="speed (in kts)",
        )
    color = alt.Color(
        "source:N",
        title=None,
        scale=alt.Scale(domain=DOMAIN, range=RANGE),
        legend=code_legend(),
    )
    base = alt.Chart(data).encode(TIME, y, color)
    layers = [
        base.transform_filter("datum.source == 'compute_gs'").mark_line(
            strokeWidth=1, clip=True
        ),
        base.transform_filter("datum.source == 'groundspeed'").mark_line(
            strokeWidth=2, strokeDash=[4, 2]
        ),
    ]
    if "onground" in flight.data.columns and flight.data.onground.any():
        layers.insert(0, on_ground_band(flight))
    return alt.layer(*layers).properties(width=WIDTH, height=180, title=title)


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
        speed_panel(flight, code("noisy_time_issue"), 32000, log=True),
        speed_panel(
            flight.drop_duplicates(["latitude", "longitude"]),
            code('drop_duplicates(["latitude", "longitude"])'),
            1500,
        ),
    )


def position_map(flight: Flight, name: str) -> None:
    """A JSON file for a Leaflet map of the positions of a flight.

    Consecutive lines with the same position are grouped in one point, a
    row of `points`, with the fields listed in `columns`.
    """
    data = flight.data
    position = data[["latitude", "longitude"]].astype(float)
    run = position.diff().abs().sum(axis=1).ne(0).astype(int).cumsum()
    has_received = "last_position" in data.columns
    points = []
    for _, group in data.groupby(run.values, sort=True):
        first, last = group.iloc[0], group.iloc[-1]
        point = [
            round(float(first.longitude), 5),
            round(float(first.latitude), 5),
            len(group),
            f"{first.timestamp:%H:%M:%S}",
            f"{last.timestamp:%H:%M:%S}",
        ]
        if has_received:
            received = pd.Timestamp(first.last_position)
            point.append(f"{received:%H:%M:%S.%f}"[:-3])
        points.append(point)
    columns = ["longitude", "latitude", "count", "first", "last"]
    if has_received:
        columns.append("received")
    collection = {"columns": columns, "points": points}
    path = OUTPUT_DIR.parent / "maps" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, separators=(",", ":")) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


def altitude() -> alt.Chart:
    """The altitude of noisy_takeoff."""
    data = noisy_takeoff.data[["timestamp", "altitude"]].dropna()
    data = data.assign(
        timestamp=iso(data.timestamp), altitude=data.altitude.astype(float)
    )
    return (
        alt.Chart(data)
        .mark_line(color=BLUE, strokeWidth=1)
        .encode(TIME, alt.Y("altitude:Q", title="altitude (in ft)"))
        .properties(width=WIDTH, height=200)
    )


def on_ground_band(flight: Flight) -> alt.Chart:
    """A grey band over the period with onground == True."""
    ground = flight.data.query("onground")
    band = pd.DataFrame(
        {
            "start": [iso(ground.timestamp).iloc[0]],
            "stop": [iso(ground.timestamp).iloc[-1]],
            "label": ["on ground"],
        }
    )
    return (
        alt.Chart(band)
        .mark_rect(opacity=0.12, color="#888")
        .encode(
            alt.X("start:T", scale=alt.Scale(type="utc")),
            alt.X2("stop:T"),
        )
    )


def groundspeed() -> alt.LayerChart:
    """The decoded groundspeed of noisy_takeoff, missing on the ground."""
    data = noisy_takeoff.data[["timestamp", "groundspeed"]].dropna()
    data = data.assign(
        timestamp=iso(data.timestamp),
        groundspeed=data.groundspeed.astype(float),
    )
    full = noisy_takeoff.data[["timestamp"]].assign(
        timestamp=lambda df: iso(df.timestamp)
    )
    line = (
        alt.Chart(data)
        .mark_line(color=ORANGE, strokeWidth=1.5)
        .encode(TIME, alt.Y("groundspeed:Q", title="groundspeed (in kts)"))
    )
    # an invisible layer, so that the time axis covers the whole flight
    domain = alt.Chart(full).mark_tick(opacity=0).encode(TIME)
    band = on_ground_band(noisy_takeoff)
    label = (
        alt.Chart(pd.DataFrame({"t": ["2019-11-11T17:37:30Z"], "y": [300]}))
        .mark_text(text="onground", font=CODE_FONT, fontSize=14, color="#888")
        .encode(alt.X("t:T", scale=alt.Scale(type="utc")), alt.Y("y:Q"))
    )
    return alt.layer(band, domain, line, label).properties(
        width=WIDTH, height=200
    )


def main() -> None:
    position_map(noisy_takeoff, "cleaning-takeoff")
    position_map(noisy_time_issue, "cleaning-batches")
    save(groundspeed(), "cleaning-groundspeed")
    save(altitude(), "cleaning-altitude")
    save(repeated_raw(), "cleaning-repeated-raw")
    save(repeated_zoom(), "cleaning-repeated-zoom")
    save(repeated_cleaned(), "cleaning-repeated-cleaned")
    save(time_issue(), "cleaning-time-issue")


if __name__ == "__main__":
    main()
