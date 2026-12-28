"""Execute the code blocks of documentation pages and show their output.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_page_outputs.py [page ...]

where each page is a path relative to docs-new/docs, e.g.
tutorials/visualization.md (all the pages below by default).

The code blocks of a page are executed in order, as they are written. After
each block, the output is written between two markers, replaced at each run:

    <!-- output -->
    ...
    <!-- /output -->

- what the block prints, as text;
- a Matplotlib figure is saved as a PNG image (white background);
- an Altair chart (the value of the last line) as a Vega-Lite specification,
  in the font of the documentation;
- a DataFrame (the value of the last line) as a Markdown table;
- a Traffic or a Flight (the value of the last line) as a Leaflet map; a
  dict {name: Flight or Traffic} as a map with one track per entry;
- `something.leaflet(...)` or `something.map_leaflet(...)` (the last line)
  as a Leaflet map of `something` (ipyleaflet is not needed): trajectories,
  or an Airport, a Navaid or a Route (an airway) as points, lines and shapes,
  with an information card on hover; a dict {name: ...} of them (the value
  of the last line, or with `.leaflet()`) as layers; a Procedure (a SID or
  a STAR) as its path and its points, their constraints on hover;
- other objects of traffic as in a notebook: their HTML representation if
  any, the table of their data for collections, their text representation
  otherwise.

A block followed by `<!-- no output -->` is executed, but its output is not
shown. A block followed by `<!-- style {...} -->` passes options (JSON) to
its map: "layers" is a list of {"color", "weight", "opacity"}, one per entry
of the dict, "exclusive" shows one layer at a time (buttons above the
map), "rows" is the number of rows of a table (12), "scroll" puts it in a
scrollable box, and "max_rows" the
number of rows kept in the data of a chart (3000). Blocks marked
```py (instead of ```python) are not executed: use them for code that
needs data which is not public. In ```pycon
blocks, the `>>>` statements are run as in an interactive session, each
followed by what it prints or by the representation of its value. Code
in a comment starting with `<!-- run` is executed, but not shown: use it
with a ```py block, e.g. to load stored data where the page shows how to
fetch them. With `<!-- run with output`, the output of this code is
shown, e.g. after a ```py block showing an abridged version of it.
"""

import ast
import contextlib
import io
import json
import os
import re
import sys
import types
from html import unescape
from pathlib import Path
from typing import Any

import matplotlib
from chart_style import BLUE, FONT, GREEN, ORANGE, RED, save_tracks
from chart_style import style as chart_style

matplotlib.use("Agg")

import altair as alt
import matplotlib.pyplot as plt

import pandas as pd
from shapely import set_precision
from shapely.geometry import LineString, mapping, shape
from traffic.visualize.symbols import navaid_info

if endpoint := os.environ.get("OVERPASS_ENDPOINT"):
    # when the main Overpass server is down, use a mirror
    from cartes.osm import Overpass

    Overpass.endpoint = endpoint

DOCS = Path(__file__).parents[1] / "docs"
IMAGES = DOCS / "assets" / "images"
CHARTS = DOCS / "assets" / "charts"

COLORS = [BLUE, ORANGE, GREEN, RED]
MAX_ROWS = 3000  # in a Vega-Lite specification, all datasets together
MAX_POINTS = 10_000  # in each track of a Leaflet map

PAGES = [
    "tutorials/visualization.md",
    "tutorials/patterns.md",
    "tutorials/declarative.md",
    "user-guide/holding-patterns.md",
    "user-guide/airports.md",
    "user-guide/navigation.md",
    "user-guide/flight-plans.md",
]

BLOCK = re.compile(
    r"(?P<shown><!-- run with output\n(?P<shown_code>.*?)-->\n)"
    r"(?P<shown_output>\n<!-- output -->\n.*?<!-- /output -->\n)?|"
    r"(?P<hidden><!-- run\n(?P<hidden_code>.*?)-->\n)|"
    r"(?P<pycon>```pycon\n(?P<session>.*?)```\n)|"
    r"(?P<block>```python\n(?P<code>.*?)```\n"
    r"(?:\n<!-- style (?P<style>\{.*?\}) -->\n)?)"
    r"(?P<output>\n<!-- output -->\n.*?<!-- /output -->\n)?"
    r"(?P<skip>\n<!-- no output -->\n)?",
    re.S,
)


def run(code: str, ns: dict[str, Any]) -> tuple[Any, None | dict[str, Any]]:
    """Execute a block; return the value of its last line if an expression,
    and the keyword arguments of `leaflet()` or `map_leaflet()` if this last
    line asks for a Leaflet map (None otherwise)."""
    tree = ast.parse(code)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, "<block>", "exec"), ns)
        if is_leaflet(last):
            # the map is drawn with Leaflet: only evaluate what is drawn,
            # and the keyword arguments (zoom, highlight, etc.)
            call: ast.Call = last.body  # type: ignore
            kwargs = {
                kw.arg: eval(
                    compile(ast.Expression(kw.value), "<block>", "eval"), ns
                )
                for kw in call.keywords
                if kw.arg is not None
            }
            receiver = ast.Expression(call.func.value)  # type: ignore
            return eval(compile(receiver, "<block>", "eval"), ns), kwargs
        return eval(compile(last, "<block>", "eval"), ns), None
    exec(compile(tree, "<block>", "exec"), ns)
    return None, None


def feet(value: Any) -> str:
    return "" if value is None or pd.isna(value) else f"{value:,.0f} ft"


def parse_card(html: str) -> None | dict[str, Any]:
    """The content of an information card from traffic.visualize.symbols."""
    kind = re.search(r'data-kind="([^"]+)"', html)
    if kind is None:
        return None
    card: dict[str, Any] = {"kind": unescape(kind[1])}
    for field in ("title", "extra", "subtitle", "caption"):
        # the whole element, without inner tags (e.g. the icao24 <span>)
        pattern = rf'<(\w+) class="{field}"[^>]*>(.*?)</\1>'
        match = re.search(pattern, html, re.S)
        if match:
            prefix = r'<span class="prefix"[^>]*>[^<]*</span>'  # "0x"
            text = re.sub(prefix, "", match[2])
            card[field] = unescape(re.sub(r"<[^>]+>", "", text))
    rows = re.findall(
        r'<div class="row"[^>]*><span class="key"[^>]*>(.*?)</span>'
        r'<span class="value"[^>]*>(.*?)</span></div>',
        html,
    )
    if rows:
        card["rows"] = [[unescape(k), unescape(v.strip())] for k, v in rows]
    return card


def geo_layer(value: Any, label: str, color: str) -> None | dict[str, Any]:
    """A Leaflet layer for navigation data, or None."""
    kind = type(value).__name__
    if kind == "Navaid":
        card = navaid_info(value)
        return {
            "name": label,
            "color": color,
            "labels": True,
            "points": [
                [
                    value.latitude,
                    value.longitude,
                    f"{value.name} {card['extra'].split()[0]}"
                    if card["extra"]
                    else value.name,
                    card,
                ]
            ],
        }
    if kind == "GeoDataFrame":
        # segments of a route: lines, and a point at each named end
        lines, points, seen = [], [], set()
        for row in value.itertuples():
            coords = [[lat, lon] for lon, lat, *_ in row.geometry.coords]
            lines.append(coords)
            for name, (lat, lon) in [
                (getattr(row, "start", ""), coords[0]),
                (getattr(row, "end", ""), coords[-1]),
            ]:
                if name and name not in seen:
                    seen.add(name)
                    card = {
                        "kind": "FIX",
                        "title": name,
                        "subtitle": getattr(row, "name", ""),
                    }
                    points.append([lat, lon, name, card])
        return {
            "name": label,
            "color": color,
            "labels": len(points) <= 30,
            "lines": lines,
            "points": points,
        }
    if kind == "Route":
        points = [
            [n.latitude, n.longitude, n.name, navaid_info(n)]
            for n in value.navaids
        ]
        return {
            "name": label,
            "color": color,
            "labels": len(points) <= 30,
            "lines": [[p[:2] for p in points]],
            "points": points,
        }
    return None


def map_layers(
    m: Any, style: None | dict[str, Any] = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The layers of an ipyleaflet Map (as built by traffic), and its view.

    Polylines of the same color make one layer; the elements of a
    LayerGroup (e.g. an airport) make one layer; markers are points. The
    style ({"layers": [{"name", "color", "weight", "opacity"}, ...]}) names
    and styles the layers, in their order of appearance.
    """
    groups: dict[Any, dict[str, Any]] = {}

    def visit(layer: Any, parent: Any = None) -> None:
        kind = type(layer).__name__
        if kind == "TileLayer" or getattr(layer, "base", False):
            return
        if kind == "LayerGroup":
            key = parent if parent is not None else ("group", id(layer))
            groups.setdefault(key, {"name": layer.name, "color": BLUE})
            for sublayer in layer.layers:
                visit(sublayer, key)
            return
        if kind == "Polygon" and getattr(layer, "fill", True):
            # a filled shape (e.g. a cell, a zone): a feature with its own
            # colours, labelled on hover with its name or its popup
            key = parent if parent is not None else ("polygon", None)
            group = groups.setdefault(key, {"name": "shapes", "color": BLUE})
            features = group.setdefault(
                "geojson", {"type": "FeatureCollection", "features": []}
            )["features"]
            locations = layer.locations
            nested = locations and isinstance(locations[0][0], (list, tuple))
            rings = locations if nested else [locations]
            popup = getattr(layer, "popup", None)
            html = getattr(popup, "value", "") or ""
            label = unescape(re.sub(r"<[^>]+>", "", html)) or layer.name
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [round(lon, 5), round(lat, 5)]
                                for lat, lon in [*ring, ring[0]]
                            ]
                            for ring in rings
                        ],
                    },
                    "properties": {
                        "style": {
                            "color": layer.color,
                            "weight": layer.weight,
                            "opacity": layer.opacity,
                            "fillColor": layer.fill_color or layer.color,
                            "fillOpacity": layer.fill_opacity,
                        },
                        **({"label": label} if label else {}),
                    },
                }
            )
        elif kind in ("Polyline", "Polygon"):
            key = parent if parent is not None else ("line", layer.color)
            group = groups.setdefault(
                key, {"name": layer.name or layer.color, "color": layer.color}
            )
            if parent is not None and "lines" not in group:
                group["color"] = layer.color  # a group takes its lines' color
            if getattr(layer, "dash_array", None):
                group["dashed"] = True
            locations = layer.locations
            nested = locations and isinstance(locations[0][0], (list, tuple))
            lines = locations if nested else [locations]
            group.setdefault("lines", []).extend(lines)
            # the popup of a line (e.g. the airway of a segment), on hover
            popup = getattr(layer, "popup", None)
            html = getattr(popup, "value", "") or ""
            text = unescape(re.sub(r"<[^>]+>", "", html))
            # what a segment is aligned on: a permanent label
            label = text if 'class="segment-label"' in html else ""
            tooltip: Any = "" if label else (parse_card(html) or text)
            group.setdefault("tooltips", []).extend([tooltip] * len(lines))
            group.setdefault("line_labels", []).extend([label] * len(lines))
        elif kind in ("GeoData", "GeoJSON"):
            key = parent if parent is not None else ("geo", id(layer))
            group = groups.setdefault(
                key, {"name": layer.name or "shapes", "color": BLUE}
            )
            features = group.setdefault(
                "geojson", {"type": "FeatureCollection", "features": []}
            )["features"]
            for feature in layer.data.get("features", []):
                if not feature.get("geometry"):
                    continue
                properties = feature.get("properties", {})
                # the card of the element (e.g. a taxiway on its sign), or a
                # label: its designator or its name
                card = parse_card(properties.get("card") or "")
                label = properties.get("ref") or properties.get("name")
                if label and layer.name:
                    label = f"{layer.name.replace('_', ' ')} {label}"
                features.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(
                            set_precision(shape(feature["geometry"]), 1e-6)
                        ),
                        "properties": {
                            "style": {**layer.style},
                            **({"card": card} if card else {}),
                            **({"label": label} if label and not card else {}),
                        },
                    }
                )
        elif kind == "Marker":
            key = parent if parent is not None else ("marker", None)
            group = groups.setdefault(key, {"name": "", "color": BLUE})
            lat, lon = layer.location
            popup = getattr(layer, "popup", None)
            card = parse_card(getattr(popup, "value", "") or "")
            group["labels"] = True
            group.setdefault("points", []).append(
                [lat, lon, layer.title, card]
                if card is not None
                else [lat, lon, layer.title]
            )

    for layer in m.layers:
        visit(layer)

    layers = [group for group in groups.values() if len(group) > 2]
    for layer in layers:
        if not layer["name"]:
            points = layer.get("points", [])
            layer["name"] = ", ".join(p[2] for p in points[:3]) or "shapes"
    for layer, options in zip(layers, (style or {}).get("layers", [])):
        layer.update(options)

    def simplify(line: list[Any], tolerance: float) -> list[Any]:
        if len(line) <= 2:
            return line
        shape = LineString([(lon, lat) for lat, lon in line])
        return [[lat, lon] for lon, lat in shape.simplify(tolerance).coords]

    # the same tolerance for all the layers, so that the segments of a
    # trajectory follow its line: about 10 m, more if needed to stay within
    # the budget of points of each layer
    tolerance = 1e-4
    while tolerance < 0.05 and any(
        sum(len(simplify(line, tolerance)) for line in layer.get("lines", []))
        > MAX_POINTS
        for layer in layers
    ):
        tolerance *= 2
    for layer in layers:
        lines = [simplify(line, tolerance) for line in layer.get("lines", [])]
        tooltips = layer.pop("tooltips", None) or [""] * len(lines)
        labels = layer.pop("line_labels", None) or [""] * len(lines)
        kept = [
            (line, tip, label)
            for line, tip, label in zip(lines, tooltips, labels)
            if len(line) > 1
        ]
        layer["lines"] = [
            [[round(lat, 5), round(lon, 5)] for lat, lon in line]
            for line, _, _ in kept
        ]
        if any(tip for _, tip, _ in kept):
            layer["tooltips"] = [tip for _, tip, _ in kept]
        if any(label for _, _, label in kept):
            layer["line_labels"] = [label for _, _, label in kept]
        if not layer["lines"]:
            del layer["lines"]  # points only
    view = {"center": list(m.center), "zoom": m.zoom}
    return layers, view


def save_layers(
    name: str,
    layers: list[dict[str, Any]],
    view: None | dict[str, Any] = None,
    exclusive: bool = False,
    legend: bool = True,
    colorbar: None | dict[str, Any] = None,
) -> Path:
    path = DOCS / "assets" / "maps" / f"{name}.json"
    content: dict[str, Any] = {"layers": layers}
    if not legend:
        content["legend"] = False  # e.g. a single trajectory
    if colorbar is not None:
        # {"title", "colors", "labels"}: the scale of filled shapes
        content["colorbar"] = colorbar
    if view is not None:
        content["view"] = view
    if exclusive:
        # one layer at a time, chosen with buttons above the map
        content["exclusive"] = True
    path.write_text(json.dumps(content, separators=(",", ":")) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
    return path


def highlighted(value: Any, method: Any) -> Any:
    """The segments selected by `method` (a method name or a function), as
    in Flight.map_leaflet(highlight=...): a Flight, or a Traffic."""
    from traffic.core import Flight, Traffic

    def select(flight: Flight) -> list[Flight]:
        fun = getattr(Flight, method) if isinstance(method, str) else method
        result = fun(flight)
        if result is None:
            return []
        if isinstance(result, Flight):
            return [result]
        return list(result)  # a FlightIterator

    flights = [value] if isinstance(value, Flight) else list(value)
    segments = [
        segment.assign(flight_id=f"{i}_{j}")
        for i, flight in enumerate(flights)
        for j, segment in enumerate(select(flight))
    ]
    if not segments:
        return None
    return Traffic.from_flights(segments)


def drawable(value: Any) -> bool:
    return type(value).__name__ in ("Traffic", "Flight")


def is_leaflet(last: ast.Expression) -> bool:
    return (
        isinstance(last.body, ast.Call)
        and isinstance(last.body.func, ast.Attribute)
        and last.body.func.attr in ("leaflet", "map_leaflet", "explore")
    )


def fields(spec: Any) -> set[str]:
    """The fields used by a Vega-Lite specification."""
    found: set[str] = set()
    if isinstance(spec, dict):
        for key, value in spec.items():
            if key == "field" and isinstance(value, str):
                found.add(value)
            elif key == "shorthand" and isinstance(value, str):
                found.add(re.sub(r"^\w+\((.*)\)$", r"\1", value.split(":")[0]))
            else:
                found |= fields(value)
    elif isinstance(spec, list):
        for value in spec:
            found |= fields(value)
    return found


def compact(chart: alt.TopLevelMixin, max_rows: int = MAX_ROWS) -> str:
    """The specification, with only the columns the chart uses."""
    spec = chart.to_dict()
    # a nested field (e.g. "properties.share" in a GeoJSON feature) is in a
    # column named after its first part; features keep their geometry
    used = {field.split(".")[0] for field in fields(spec)}
    used |= {"type", "geometry"}
    datasets = spec.get("datasets", {})
    total = sum(len(rows) for rows in datasets.values())
    step = -(-total // max_rows)  # thin long time series
    for name, rows in datasets.items():
        spec["datasets"][name] = [
            {k: null_nan(v) for k, v in row.items() if k in used}
            for row in rows[::step]
        ]
    return json.dumps(spec, separators=(",", ":"))


def null_nan(value: Any) -> Any:
    """NaN is not valid JSON: missing values are null; other numbers keep
    six significant digits, enough for a chart."""
    if isinstance(value, float):
        return None if value != value else float(f"{value:.6g}")
    return value


def relative(page: str, path: Path) -> str:
    """The link from the Markdown file: Zensical rewrites it for the rendered
    page (one directory per page), Markdown images and the `data-src` of the
    charts and maps alike. A link written from the rendered page would climb
    one level too many, above the site's root (/traffic/) once published."""
    depth = page.count("/")
    return "../" * depth + str(path.relative_to(DOCS))


def cell(v: Any) -> str:
    """A table cell: lists as space-separated values, NaN as empty."""
    if isinstance(v, (list, tuple)):
        return " ".join(map(str, v))
    if pd.isna(v) or v == "":
        return ""
    if isinstance(v, (str, pd.Timestamp)):
        return f"`{v}`"
    return str(v)


def table(df: pd.DataFrame, rows: int = 12, scroll: bool = False) -> str:
    """A Markdown table; with scroll, in a box of fixed height, with a
    sticky header (as the tables of Observable)."""
    df = df.head(rows)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    align = "| " + " | ".join(
        "---:" if pd.api.types.is_numeric_dtype(df[c]) else "---"
        for c in df.columns
    )
    rows = [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(
        [
            f'<div class="dataframe{" scroll" if scroll else ""}" markdown>',
            "",
            header,
            align + " |",
            *rows,
            "",
            "</div>",
        ]
    )


def traceback_text(error: Exception, code: str) -> str:
    """A traceback as Python prints it, with the frames of the block only:
    the frames inside the library are replaced by an ellipsis."""
    lines = code.splitlines()
    out = ["Traceback (most recent call last):"]
    frame = error.__traceback__
    # the frames of the generator first, then the block, then the library
    while frame is not None and frame.tb_frame.f_code.co_filename != "<block>":
        frame = frame.tb_next
    elided = False
    while frame is not None:
        if frame.tb_frame.f_code.co_filename == "<block>":
            line = lines[frame.tb_lineno - 1].strip()
            out.append(f'  File "<stdin>", line {frame.tb_lineno}, in <module>')
            out.append(f"    {line}")
        elif not elided:
            out.append("  ...")
            elided = True
        frame = frame.tb_next
    out.append(f"{type(error).__name__}: {error}")
    return "\n".join(out)


def output(
    page: str,
    name: str,
    value: Any,
    leaflet: None | dict[str, Any],
    printed: str = "",
    style: None | dict[str, Any] = None,
) -> str:
    """The Markdown shown after a block, or an empty string."""
    parts = []
    if printed.strip():
        parts.append("```text\n" + printed.rstrip() + "\n```")
    if plt.get_fignums():
        path = IMAGES / f"{name}.png"
        plt.gcf().savefig(path, dpi=100, bbox_inches="tight", facecolor="white")
        plt.close("all")
        parts.append(f"![Output of the code above]({relative(page, path)})")
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
    if isinstance(value, alt.TopLevelMixin):
        if isinstance(value.config, alt.Config):
            value.config.font = FONT
        else:  # the style of all the charts of the documentation
            value = chart_style(value)
        path = CHARTS / f"{name}.json"
        max_rows = (style or {}).get("max_rows", MAX_ROWS)
        path.write_text(compact(value, max_rows) + "\n")
        parts.append(
            f'<div class="vega-chart" data-src="{relative(page, path)}"></div>'
        )
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
    elif leaflet is not None and type(value).__name__ == "ResolvedRoute":
        # ResolvedRoute.leaflet(**kwargs), drawn by traffic: the map fits
        # the route
        from ipyleaflet import Map

        m = Map()
        m.add(value.leaflet(**leaflet))
        layers, _ = map_layers(m, style)
        path = save_layers(name, layers)
        parts.append(
            f'<div class="leaflet-map" data-src="{relative(page, path)}"></div>'
        )
    elif leaflet is not None and type(value).__name__ == "Procedure":
        # Procedure.map_leaflet(**kwargs), drawn by traffic: the map fits
        # the procedure, the constraints on its points show on hover
        layers, _ = map_layers(value.map_leaflet(**leaflet), style)
        path = save_layers(name, layers)
        parts.append(
            f'<div class="leaflet-map" data-src="{relative(page, path)}"></div>'
        )
    elif leaflet is not None and type(value).__name__ == "Airport":
        # Airport.leaflet(**kwargs), drawn by traffic on an ipyleaflet Map
        from ipyleaflet import Map

        m = Map(center=value.latlon, zoom=14)
        m.add(value.leaflet(**leaflet))
        layers, view = map_layers(m, style)
        path = save_layers(
            name, layers, view, legend=(style or {}).get("legend", True)
        )
        parts.append(
            f'<div class="leaflet-map" data-src="{relative(page, path)}"></div>'
        )
    elif type(value).__module__.startswith("ipyleaflet"):
        # an ipyleaflet Map, as built by traffic
        layers, view = map_layers(value, style)
        path = save_layers(
            name,
            layers,
            view,
            legend=(style or {}).get("legend", True),
            colorbar=(style or {}).get("colorbar"),
        )
        parts.append(
            f'<div class="leaflet-map" data-src="{relative(page, path)}"></div>'
        )
    elif drawable(value) or (
        isinstance(value, dict)
        and value
        and all(drawable(v) for v in value.values())
    ):
        # a dict {name: Flight or Traffic} gives one track per entry;
        # map_leaflet(highlight={color: method}) adds the selected segments
        kwargs = leaflet or {}
        if isinstance(value, dict):
            items = value
        else:
            single = type(value).__name__ == "Flight"
            items = {"trajectory" if single else "trajectories": value}
        highlight = {
            str(method if isinstance(method, str) else method.__name__): (
                color,
                highlighted(value, method),
            )
            for color, method in kwargs.get("highlight", {}).items()
        }
        tracks = []
        styles = (style or {}).get("layers", [{}] * len(items))
        for (label, obj), color, options in zip(items.items(), COLORS, styles):
            if type(obj).__name__ == "Traffic" and obj.flight_ids is None:
                obj = obj.assign_id().eval()
            tracks.append(
                {
                    "name": label,
                    "color": color,
                    "flight": obj,
                    "max_points": MAX_POINTS,
                    **options,
                }
            )
        for (label, (color, obj)), options in zip(
            highlight.items(), styles[len(tracks) :] or [{}] * len(highlight)
        ):
            if obj is not None:
                tracks.append(
                    {
                        "name": label,
                        "color": color,
                        "flight": obj,
                        "max_points": MAX_POINTS,
                        **options,
                    }
                )
        view = None
        if "zoom" in kwargs and not isinstance(value, dict):
            # as in traffic: centred on the mean position, unless given
            center = kwargs.get("center") or (
                value.data.latitude.mean(),
                value.data.longitude.mean(),
            )
            view = {
                "center": [float(center[0]), float(center[1])],
                "zoom": kwargs["zoom"],
            }
        save_tracks(name, tracks, view)
        path = DOCS / "assets" / "maps" / f"{name}.json"
        parts.append(
            f'<div class="leaflet-map" data-src="{relative(page, path)}"></div>'
        )
    elif isinstance(value, pd.DataFrame) and leaflet is None:
        options = style or {}
        parts.append(
            table(value, options.get("rows", 12), options.get("scroll", False))
        )
    elif (leaflet is not None and geo_layer(value, "", BLUE)) or (
        # a dict {name: Navaid or Route}: one layer per entry
        isinstance(value, dict)
        and value
        and all(geo_layer(v, "", BLUE) for v in value.values())
    ):
        items = value if isinstance(value, dict) else {None: value}
        layers = [
            geo_layer(v, str(k) if k is not None else type(v).__name__, c)
            for (k, v), c in zip(items.items(), COLORS)
        ]
        path = save_layers(
            name,
            [x for x in layers if x],
            exclusive=bool((style or {}).get("exclusive")),
        )
        parts.append(
            f'<div class="leaflet-map" data-src="{relative(page, path)}"></div>'
        )
    elif type(value).__module__.startswith("traffic") and not parts:
        # as in a notebook
        data = getattr(value, "data", None)
        if type(value).__name__ == "Procedure":
            # its name and number of legs; its legs with ``.data``
            parts.append("```text\n" + repr(value) + "\n```")
        elif isinstance(data, pd.DataFrame):
            parts.append(table(data))
        elif callable(getattr(value, "_repr_html_", None)):
            html = value._repr_html_().replace("\n", " ")
            parts.append(f'<div class="notebook-output">{html}</div>')
        else:
            parts.append("```text\n" + repr(value) + "\n```")
    if not parts:
        return ""
    return "\n<!-- output -->\n" + "\n\n".join(parts) + "\n<!-- /output -->\n"


def session(text: str, ns: dict[str, Any]) -> str:
    """Run the statements of a ```pycon block (``>>>`` and ``...`` lines),
    and write after each one what it prints, or the representation of its
    value, as in an interactive session."""
    statements: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith(">>> ") or line == ">>>":
            statements.append([line[4:]])
        elif (line.startswith("... ") or line == "...") and statements:
            statements[-1].append(line[4:])
        # other lines are the former outputs
    lines = []
    for statement in statements:
        code = "\n".join(statement)
        lines.extend(
            [f">>> {statement[0]}", *(f"... {s}" for s in statement[1:])]
        )
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            tree = ast.parse(code)
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                value = eval(compile(code, "<pycon>", "eval"), ns)
                if value is not None:
                    print(repr(value))
            else:
                exec(compile(code, "<pycon>", "exec"), ns)
        lines.extend(printed.getvalue().rstrip("\n").splitlines())
    return "```pycon\n" + "\n".join(lines) + "\n```\n"


def process(page: str) -> None:
    path = DOCS / page
    text = path.read_text()
    stem = page.split("/")[-1].removesuffix(".md")
    # blocks run in a fresh __main__ module, as in a notebook: functions they
    # define can then be pickled and sent to worker processes
    module = types.ModuleType("__main__")
    sys.modules["__main__"] = module
    ns: dict[str, Any] = module.__dict__
    counter = iter(range(1, 1000))

    def replace(match: re.Match) -> str:
        if match["hidden"]:
            # executed, not shown (e.g. data loaded for the next blocks)
            with contextlib.chdir(path.parent):
                exec(compile(match["hidden_code"], "<block>", "exec"), ns)
            return match[0]
        if match["shown"]:
            # executed, not shown, but its output is (the code of a ```py
            # block above, abridged, e.g. with an annotation)
            i = next(counter)
            printed = io.StringIO()
            with (
                contextlib.redirect_stdout(printed),
                contextlib.chdir(path.parent),
            ):
                value, leaflet = run(match["shown_code"], ns)
            return match["shown"] + output(
                page, f"{stem}-{i}", value, leaflet, printed.getvalue(), None
            )
        if match["pycon"]:
            with contextlib.chdir(path.parent):
                return session(match["session"], ns)
        i = next(counter)
        printed = io.StringIO()
        style = json.loads(match["style"]) if match["style"] else None
        # relative paths in the blocks are relative to the page
        with (
            contextlib.redirect_stdout(printed),
            contextlib.chdir(path.parent),
        ):
            try:
                value, leaflet = run(match["code"], ns)
            except Exception as error:
                # an exception the block shows ({"raises": "ValueError"})
                if type(error).__name__ != (style or {}).get("raises"):
                    raise
                # shown as a traceback (in red), not as printed text
                text = traceback_text(error, match["code"])
                return match["block"] + (
                    "\n<!-- output -->\n"
                    '<div class="traceback" markdown>\n\n'
                    f"```text\n{text}\n```\n\n</div>\n"
                    "<!-- /output -->\n"
                )
        if match["skip"]:
            plt.close("all")
            return match["block"] + match["skip"]
        return match["block"] + output(
            page, f"{stem}-{i}", value, leaflet, printed.getvalue(), style
        )

    path.write_text(BLOCK.sub(replace, text))


def main() -> None:
    for page in sys.argv[1:] or PAGES:
        print(f"== {page}")
        process(page)


if __name__ == "__main__":
    main()
