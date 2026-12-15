"""Generate the Altair charts used by the trajectory iteration guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_iteration_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt
from chart_style import BLUE, GREY, ORANGE, WIDTH, save

import pandas as pd
from traffic.core import Traffic
from traffic.data.samples import belevingsvlucht, quickstart

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"


def runway_change() -> alt.Chart:
    """One flight, two landing segments: a runway change at LFPG."""
    flight = quickstart["AFR17YC"]
    labelled = flight.label(
        'landing("LFPG")', segment=lambda i, s: f"{i}: runway {s.ILS_max}"
    )
    data = labelled.data[["timestamp", "longitude", "latitude", "segment"]]
    data = data.assign(segment=data.segment.fillna("not a landing segment"))
    return (
        alt.Chart(data)
        .mark_circle(size=12)
        .encode(
            longitude="longitude",
            latitude="latitude",
            color=alt.Color(
                "segment:N",
                title=None,
                legend=alt.Legend(),
                scale=alt.Scale(
                    domain=[
                        "not a landing segment",
                        "0: runway 08R",
                        "1: runway 08L",
                    ],
                    range=[GREY, BLUE, ORANGE],
                ),
            ),
            tooltip=["timestamp:T", "segment:N"],
        )
        .project("mercator")
        .properties(width=WIDTH, height=350)
    )


def landings() -> alt.Chart:
    """The first landing segment at LFPG of all flights in quickstart."""
    result = quickstart.next('landing("LFPG")').eval()
    assert isinstance(result, Traffic)
    data = pd.concat(
        segment.data[["longitude", "latitude", "ILS"]]
        .iloc[::4]
        .round(4)
        .assign(callsign=segment.callsign)
        for segment in result
    )
    return (
        alt.Chart(data)
        .mark_line(opacity=0.6)
        .encode(
            longitude="longitude",
            latitude="latitude",
            detail="callsign:N",
            color=alt.Color(
                "ILS:N",
                title=None,
                legend=alt.Legend(labelExpr="'runway ' + datum.label"),
            ),
            tooltip=["callsign:N", "ILS:N"],
        )
        .project("mercator")
        .properties(width=WIDTH, height=350)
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
    save(runway_change(), "iteration-runway-change")
    save(landings(), "iteration-landings")
    save(split(), "iteration-split")


if __name__ == "__main__":
    main()
