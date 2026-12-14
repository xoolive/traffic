"""Generate the Altair charts used by the trajectory cleaning guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_cleaning_charts.py

Each chart is saved as a Vega-Lite specification with inlined data.
"""

from pathlib import Path

import altair as alt

import pandas as pd
from traffic.core import Flight
from traffic.data.samples import noisy_takeoff, noisy_time_issue

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"
WIDTH = 640
DOMAIN = ["groundspeed", "compute_gs (raw)", "compute_gs (cleaned)"]
RANGE = ["#9e9e9e", "#e8710a", "#1a73e8"]


def speeds(flight: Flight, label: str, with_groundspeed: bool) -> pd.DataFrame:
    data = flight.cumulative_distance().data
    frames = [
        pd.DataFrame(
            {
                "timestamp": data.timestamp,
                "speed": data.compute_gs.astype(float),
                "source": label,
            }
        )
    ]
    if with_groundspeed:
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": data.timestamp,
                    "speed": data.groundspeed.astype(float),
                    "source": "groundspeed",
                }
            )
        )
    return pd.concat(frames).dropna()


def chart(data: pd.DataFrame, title: str, top: float) -> alt.Chart:
    data = data.assign(
        timestamp=pd.to_datetime(data.timestamp, utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        ),
        speed=data.speed.clip(upper=top),
    )
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M", title=None),
    )
    y = alt.Y(
        "speed:Q", scale=alt.Scale(domain=[0, top]), title="speed (in kts)"
    )
    color = alt.Color(
        "source:N",
        scale=alt.Scale(domain=DOMAIN, range=RANGE),
        legend=alt.Legend(title=None, orient="bottom"),
    )
    base = alt.Chart(data).encode(x, y, color)
    computed = base.transform_filter("datum.source != 'groundspeed'")
    reference = base.transform_filter("datum.source == 'groundspeed'")
    return (
        alt.layer(
            computed.mark_line(strokeWidth=1, clip=True, opacity=0.8),
            reference.mark_line(strokeWidth=2, strokeDash=[4, 2]),
            title=title,
        )
        .properties(width=WIDTH, height=220)
        .configure_title(anchor="start", fontSize=14)
    )


def repeated_positions() -> alt.Chart:
    cleaned = noisy_takeoff.drop_duplicates("last_position").assign(
        timestamp=lambda df: df.last_position
    )
    data = pd.concat(
        [
            speeds(noisy_takeoff, "compute_gs (raw)", True),
            speeds(cleaned, "compute_gs (cleaned)", False),
        ]
    )
    return chart(data, "noisy_takeoff", 800)


def time_issue() -> alt.Chart:
    flight = noisy_time_issue.between("2022-07-13 12:30", "2022-07-13 12:45")
    cleaned = flight.drop_duplicates(["latitude", "longitude"])
    data = pd.concat(
        [
            speeds(flight, "compute_gs (raw)", True),
            speeds(cleaned, "compute_gs (cleaned)", False),
        ]
    )
    return chart(data, "noisy_time_issue", 1500)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in [
        ("repeated-positions", repeated_positions),
        ("time-issue", time_issue),
    ]:
        path = OUTPUT_DIR / f"cleaning-{name}.json"
        path.write_text(build().to_json(indent=None) + "\n")
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
