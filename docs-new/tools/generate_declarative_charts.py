"""Generate the outputs of the declarative processing tutorial.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_declarative_charts.py

The code blocks of the tutorial are executed as they are written: the
Matplotlib figures are saved as PNG images, the Altair chart as a Vega-Lite
specification, and the selected landings as a Leaflet map.
"""

import re
from pathlib import Path
from typing import Any

import matplotlib
from chart_style import FONT, ORANGE, save_tracks

matplotlib.use("Agg")

import matplotlib.pyplot as plt

DOCS = Path(__file__).parents[1] / "docs"
TUTORIAL = DOCS / "tutorials" / "declarative.md"
IMAGES = DOCS / "assets" / "images"
CHARTS = DOCS / "assets" / "charts"


def main() -> None:
    blocks = re.findall(r"```python\n(.*?)```", TUTORIAL.read_text(), re.S)
    ns: dict[str, Any] = {}
    figures = 0
    for block in blocks:
        exec(block, ns)
        if "Traffic.from_flights(select_landing" in block:
            landing = ns["Traffic"].from_flights(
                ns["select_landing"](ns["airports"]["LFPO"])
            )
            save_tracks(
                "declarative-landing",
                [
                    {
                        "name": "last 10 minutes before landing at LFPO",
                        "color": ORANGE,
                        "flight": landing.assign_id().eval(),
                    }
                ],
            )
        if plt.get_fignums():
            figures += 1
            path = IMAGES / f"declarative-{figures}.png"
            plt.gcf().savefig(
                path, dpi=100, bbox_inches="tight", facecolor="white"
            )
            plt.close("all")
            print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
        if "chart" in ns and "alt.layer" in block:
            path = CHARTS / "declarative-runway-change.json"
            # the font of the documentation (the default is a serif font)
            chart = ns["chart"]
            chart.config.font = FONT
            path.write_text(chart.to_json(indent=None) + "\n")
            print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
