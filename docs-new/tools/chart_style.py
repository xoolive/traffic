"""Common style for the Altair charts of the documentation.

The style follows the charts of the trajectory filtering guide: titles on
the left, horizontal y-axis titles above the axis, legends at the bottom.
"""

from pathlib import Path

import altair as alt

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"


def style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (
        chart.configure_axis(labelFontSize=12, titleFontSize=12)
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
            orient="bottom", labelFontSize=14, titleFontSize=14, labelLimit=0
        )
        .configure_title(anchor="start", fontSize=16, offset=12)
    )


def save(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a compact Vega-Lite specification, with the common style."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(style(chart).to_json(indent=None) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
