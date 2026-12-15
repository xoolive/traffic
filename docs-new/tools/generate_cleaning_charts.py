"""Generate the Altair charts used by the trajectory cleaning guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_cleaning_charts.py

Each chart is saved as a Vega-Lite specification with inlined data.
"""

import altair as alt
from chart_style import save

import pandas as pd
from traffic.core import Flight
from traffic.data.samples import noisy_takeoff, noisy_time_issue

WIDTH = 640
DOMAIN = ["groundspeed", "compute_gs"]
RANGE = ["#f58518", "#4c78a8"]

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


def speed_panel(flight: Flight, title: str, top: float) -> alt.LayerChart:
    data = speeds(flight)
    data = data.assign(speed=data.speed.clip(upper=top))
    y = alt.Y(
        "speed:Q", scale=alt.Scale(domain=[0, top]), title="speed (in kts)"
    )
    color = alt.Color(
        "source:N", title=None, scale=alt.Scale(domain=DOMAIN, range=RANGE)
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
    return speed_panel(noisy_takeoff, "noisy_takeoff", 800)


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
    names = ["timestamp (every second)", "last_position (when received)"]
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
        scale=alt.Scale(domain=names, range=["#e45756", "#4c78a8"]),
    )
    base = alt.Chart(frame).encode(x, y, color)
    return alt.layer(
        base.mark_line(strokeWidth=1, opacity=0.6),
        base.mark_circle(size=40, opacity=0.9),
    ).properties(width=WIDTH, height=260)


def time_issue() -> alt.VConcatChart:
    flight = noisy_time_issue.between("2022-07-13 12:30", "2022-07-13 12:45")
    return alt.vconcat(
        speed_panel(flight, "noisy_time_issue", 1500),
        speed_panel(
            flight.drop_duplicates(["latitude", "longitude"]),
            'drop_duplicates(["latitude", "longitude"])',
            1500,
        ),
    )


def main() -> None:
    save(repeated_raw(), "cleaning-repeated-raw")
    save(repeated_zoom(), "cleaning-repeated-zoom")
    save(repeated_cleaned(), "cleaning-repeated-cleaned")
    save(time_issue(), "cleaning-time-issue")


if __name__ == "__main__":
    main()
