"""Generate the Altair charts used by the trajectory iteration guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_iteration_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt

import pandas as pd
from traffic.core import Traffic
from traffic.data.samples import quickstart

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"


def save(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a compact Vega-Lite specification."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(chart.to_json(indent=None) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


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
                legend=alt.Legend(orient="bottom"),
                scale=alt.Scale(
                    domain=[
                        "not a landing segment",
                        "0: runway 08R",
                        "1: runway 08L",
                    ],
                    range=["#bab0ac", "#4c78a8", "#f58518"],
                ),
            ),
            tooltip=["timestamp:T", "segment:N"],
        )
        .project("mercator")
        .properties(width=600, height=350)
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
                "ILS:N", title="runway", legend=alt.Legend(orient="bottom")
            ),
            tooltip=["callsign:N", "ILS:N"],
        )
        .project("mercator")
        .properties(width=600, height=350)
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save(runway_change(), "iteration-runway-change")
    save(landings(), "iteration-landings")


if __name__ == "__main__":
    main()
