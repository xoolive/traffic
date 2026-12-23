"""Generate the charts and maps used by the trajectory iteration guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_iteration_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt
from chart_style import BLUE, GREEN, GREY, ORANGE, RED, WIDTH, save, save_tracks

import pandas as pd
from pyproj import Geod
from traffic.core import Flight, Traffic
from traffic.data import airports
from traffic.data.samples import belevingsvlucht, quickstart

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"


def runway_change() -> None:
    """One flight, two landing segments: a runway change at LFPG."""
    flight = quickstart["AFR17YC"]
    first, second = list(flight.landing("LFPG"))
    # the axis of runway 08R, from the threshold back along the approach,
    # as far as the start of the first alignment
    runways = airports["LFPG"].runways.data.set_index("name")
    threshold = runways.loc[first.ILS_max]
    geod = Geod(ellps="WGS84")
    start = first.data.iloc[0]
    *_, length = geod.inv(
        threshold.longitude, threshold.latitude, start.longitude, start.latitude
    )
    lon, lat, _ = geod.fwd(
        threshold.longitude, threshold.latitude, threshold.bearing + 180, length
    )
    extended = Flight(
        pd.DataFrame(
            {
                "timestamp": [start.timestamp, first.stop],
                "latitude": [lat, threshold.latitude],
                "longitude": [lon, threshold.longitude],
                "icao24": flight.icao24,
                "callsign": flight.callsign,
            }
        )
    )
    save_tracks(
        "iteration-runway-change",
        [
            {"name": "AFR17YC", "color": BLUE, "flight": flight},
            {"name": "0: runway 08R", "color": ORANGE, "flight": first},
            {
                "name": "axis of runway 08R",
                "color": ORANGE,
                "dashed": True,
                "flight": extended,
            },
            {"name": "1: runway 08L", "color": GREEN, "flight": second},
        ],
        # the final approach, down to the runways
        view={"center": [48.985, 2.40], "zoom": 11},
    )


def landings() -> None:
    """The first landing segment at LFPG of all flights in quickstart."""
    landed = quickstart.next('landing("LFPG")').assign_id().eval()
    assert isinstance(landed, Traffic)
    # one point in four on the map
    result = Traffic(landed.data.groupby("flight_id").nth(slice(None, None, 4)))
    runways = sorted(result.data.ILS.dropna().unique())
    colors = [BLUE, ORANGE, GREEN, RED]
    save_tracks(
        "iteration-landings",
        [
            {
                "name": f"runway {runway}",
                "color": color,
                "flight": result.query(f"ILS == '{runway}'"),
            }
            for runway, color in zip(runways, colors)
        ],
    )


def split() -> alt.LayerChart:
    """belevingsvlucht above 2,000 ft, split into parts at each gap."""
    flight = belevingsvlucht.resample("10s")
    above = belevingsvlucht.query("altitude > 2000")
    parts = pd.concat(
        part.data[["timestamp", "altitude"]].iloc[::10].assign(part=f"part {i}")
        for i, part in enumerate(above.split("1 min"))
    )
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M", title=None),
    )
    y = alt.Y("altitude:Q", title="altitude (in ft)")
    full = (
        alt.Chart(flight.data[["timestamp", "altitude"]])
        .mark_line(color=GREY, strokeWidth=1)
        .encode(x, y)
    )
    rule = (
        alt.Chart(pd.DataFrame({"altitude": [2000]}))
        .mark_rule(strokeDash=[4, 2], color="#888")
        .encode(y="altitude:Q")
    )
    colored = (
        alt.Chart(parts)
        .mark_line(strokeWidth=2)
        .encode(
            x,
            y,
            alt.Color("part:N", title=None, legend=alt.Legend(columns=7)),
            detail="part:N",
        )
    )
    return alt.layer(full, rule, colored).properties(width=WIDTH, height=240)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runway_change()
    landings()
    save(split(), "iteration-split")


if __name__ == "__main__":
    main()
