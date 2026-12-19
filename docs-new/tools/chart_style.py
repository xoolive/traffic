"""Common style for the Altair charts of the documentation.

All charts share the same fonts, sizes and colours: titles on the left,
horizontal y-axis titles above the axis, legends at the bottom without a
title. Text is set in Inter, the font of the documentation; code (method
calls, column names, sample names) is set in Inconsolata.
"""

import json
from pathlib import Path
from typing import Any

import altair as alt

import pandas as pd

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"

FONT = "Inter"
CODE_FONT = "Inconsolata"

#: Width of a full-width chart, in pixels
WIDTH = 640

# Colours (Tableau 10), the reference data is always grey
GREY = "#bab0ac"
BLUE = "#4c78a8"
ORANGE = "#f58518"
RED = "#e45756"
TEAL = "#72b7b2"
GREEN = "#54a24b"
YELLOW = "#eeca3b"


def code(text: str, **kwargs: Any) -> alt.Title:
    """A chart title set in the code font."""
    return alt.Title(text, **{"font": CODE_FONT, "fontSize": 18, **kwargs})


def code_legend(**kwargs: Any) -> alt.Legend:
    """A legend whose labels are code."""
    return alt.Legend(labelFont=CODE_FONT, labelFontSize=15, **kwargs)


def style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (
        chart.configure(font=FONT)
        .configure_axis(labelFontSize=12, titleFontSize=12)
        .configure_axisY(
            # horizontal title, above the axis
            titleAngle=0,
            titleAlign="left",
            titleAnchor="end",
            titleBaseline="bottom",
            titleX=0,
            titleY=-8,
            titleFontSize=14,
        )
        .configure_legend(
            orient="bottom",
            title=None,
            labelFontSize=14,
            labelLimit=0,
            symbolStrokeWidth=3,
        )
        .configure_title(anchor="start", fontSize=16, offset=12)
    )


def save(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a compact Vega-Lite specification, with the common style."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(style(chart).to_json(indent=None) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


def save_tracks(
    name: str,
    tracks: list[dict[str, Any]],
    view: None | dict[str, Any] = None,
) -> None:
    """Save trajectories for a Leaflet map (see leaflet-maps.js).

    Each track is a dict with a name, a color, markers (True to draw a circle
    per point), optionally the radius of the circles (in pixels), optionally
    dashed, optionally the weight and opacity of the line, optionally max_points
    (the points are thinned to this budget), a flight (with
    latitude, longitude and timestamp; a Traffic with
    a flight_id gives one line per flight), and optionally
    a gap (e.g. "10 min"): the line is cut where no point was received for
    longer. The view is an optional initial {center, zoom}.
    """
    content: dict[str, Any] = {"tracks": []}
    for track in tracks:
        gap = pd.Timedelta(track.get("gap", "1000D"))
        points: list[Any] = []
        # a Traffic gives one line per flight, under the same name
        flights = getattr(track["flight"], "flight_ids", None)
        # thin the points to the budget of the track, if any
        total = len(track["flight"].data)
        step = max(1, -(-total // track.get("max_points", total or 1)))
        for flight in (
            track["flight"] if flights is not None else [track["flight"]]
        ):
            if points:
                points.append(None)
            data = flight.data.dropna(subset=["latitude", "longitude"])
            data = data.iloc[::step]
            previous = None
            for lon, lat, t in zip(
                data.longitude, data.latitude, data.timestamp
            ):
                if previous is not None and t - previous > gap:
                    points.append(None)  # cut the line
                points.append(
                    [
                        round(float(lon), 5),
                        round(float(lat), 5),
                        f"{t:%H:%M:%S}",
                    ]
                )
                previous = t
        content["tracks"].append(
            {
                "name": track["name"],
                "color": track["color"],
                "markers": track.get("markers", False),
                "dashed": track.get("dashed", False),
                **({"radius": track["radius"]} if "radius" in track else {}),
                **{k: track[k] for k in ("weight", "opacity") if k in track},
                "points": points,
            }
        )
    if view is not None:
        content["view"] = view
    path = OUTPUT_DIR.parent / "maps" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, separators=(",", ":")) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
