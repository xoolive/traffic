"""Generate the Altair charts used by the trajectory arithmetic guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_arithmetic_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt

import pandas as pd
from traffic.data.samples import belevingsvlucht, dreamliner_airfrance

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"
X = alt.X(
    "timestamp:T",
    title=None,
    axis=alt.Axis(format="%H:%M"),
    scale=alt.Scale(type="utc"),
)
Y = alt.Y("altitude:Q", title="altitude (in ft)")


def save(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a compact Vega-Lite specification."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(chart.to_json(indent=None) + "\n")


def difference() -> alt.LayerChart:
    """The segments left after removing the go-arounds."""
    flight = belevingsvlucht.resample("10s")
    columns = ["timestamp", "altitude"]
    removed = flight.data[columns].assign(segment="removed (go-arounds)")
    kept = pd.concat(
        part.data[columns].assign(segment=f"kept, part {i}")
        for i, part in enumerate(flight - flight.go_around("EHLE"), 1)
    )
    color = alt.Color(
        "segment:N",
        title=None,
        legend=alt.Legend(orient="bottom"),
        scale=alt.Scale(
            domain=["removed (go-arounds)", "kept, part 1", "kept, part 2"],
            range=["#bab0ac", "#4c78a8", "#f58518"],
        ),
    )
    return alt.layer(
        alt.Chart(removed).mark_line().encode(X, Y, color),
        alt.Chart(kept).mark_line(strokeWidth=2.5).encode(X, Y, color),
    ).properties(width=600, height=220)


def overlap() -> alt.LayerChart:
    """Two flights and the period during which both are flying."""
    video, dreamliner = dreamliner_airfrance
    data = pd.concat(
        flight.resample("10s").data[["timestamp", "altitude", "callsign"]]
        for flight in (video, dreamliner)
    )
    both = video & dreamliner
    assert both is not None
    band = pd.DataFrame(
        {
            "start": [both.start],
            "stop": [both.stop],
            "label": ["video & dreamliner"],
        }
    )
    return alt.layer(
        alt.Chart(band)
        .mark_rect(opacity=0.15, color="#4c78a8")
        .encode(
            alt.X("start:T", scale=alt.Scale(type="utc")), alt.X2("stop:T")
        ),
        alt.Chart(data)
        .mark_line()
        .encode(
            X,
            Y,
            alt.Color(
                "callsign:N", title=None, legend=alt.Legend(orient="bottom")
            ),
        ),
    ).properties(width=600, height=220)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save(difference(), "arithmetic-difference")
    save(overlap(), "arithmetic-overlap")


if __name__ == "__main__":
    main()
