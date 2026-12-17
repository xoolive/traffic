"""Chart symbols and information cards for navigation data on maps.

The symbols are drawn as on ICAO charts: a hexagon with a dot for a VOR,
boxed for a VOR-DME, with three tabs for a VORTAC; a box for a DME, tabs
alone for a TACAN; dotted circles for an NDB; a triangle for a fix; a circle
crossed by a runway for an airport.
"""

from __future__ import annotations

import base64
import math
from html import escape
from typing import Any

SYMBOL = "#59adfa"
SHADE = "rgba(0, 0, 0, 0.35)"

KINDS = ["VOR-DME", "VOR/DME", "VORTAC", "TACAN", "VOR", "DME", "NDB"]


def symbol_svg(kind: str, size: int = 22) -> str:
    """The chart symbol of a navaid kind (or "airport") as SVG."""
    c, r = 11.0, 6.5
    parts = []
    hexagon = " ".join(
        f"{c + r * math.cos(k * math.pi / 3):.2f},"
        f"{c + r * math.sin(k * math.pi / 3):.2f}"
        for k in range(6)
    )
    stroke = f'stroke="{SYMBOL}"'
    if kind in ("DME", "VOR-DME"):
        h = r * 0.87 + 1.5
        parts.append(
            f'<rect x="{c - r - 1.5:.2f}" y="{c - h:.2f}" '
            f'width="{2 * r + 3:.2f}" height="{2 * h:.2f}" '
            f'fill="{SHADE}" {stroke} stroke-width="1.3"/>'
        )
    if kind in ("TACAN", "VORTAC"):
        for k in (0, 2, 4):
            a = (k + 0.5) * math.pi / 3
            mx, my = c + r * 0.87 * math.cos(a), c + r * 0.87 * math.sin(a)
            ax, ay = -math.sin(a) * r / 2, math.cos(a) * r / 2
            ox, oy = math.cos(a) * 3.5, math.sin(a) * 3.5
            points = [
                (mx - ax, my - ay),
                (mx + ax, my + ay),
                (mx + ax + ox, my + ay + oy),
                (mx - ax + ox, my - ay + oy),
            ]
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            parts.append(f'<polygon points="{coords}" fill="{SYMBOL}"/>')
    if kind in ("VOR", "VOR-DME", "VORTAC"):
        parts.append(
            f'<polygon points="{hexagon}" fill="{SHADE}" {stroke} '
            'stroke-width="1.4"/>'
        )
    if kind == "NDB":
        for radius, dash in ((4, "1 1.4"), (7, "1 1.6")):
            parts.append(
                f'<circle cx="{c}" cy="{c}" r="{radius}" fill="none" '
                f'{stroke} stroke-width="1.2" stroke-dasharray="{dash}"/>'
            )
    if kind == "FIX":
        parts.append(
            f'<polygon points="{c},{c - 5} {c + 4.5},{c + 3} {c - 4.5},{c + 3}"'
            f' fill="{SHADE}" {stroke} stroke-width="1.3"/>'
        )
    elif kind == "airport":
        parts.append(
            f'<circle cx="{c}" cy="{c}" r="6.5" fill="{SHADE}" {stroke} '
            'stroke-width="1.4"/>'
            f'<rect x="{c - 1.3}" y="{c - 8}" width="2.6" height="16" '
            f'fill="{SYMBOL}" transform="rotate(-40 {c} {c})"/>'
        )
    elif kind == "route":  # a segment of a route (airway, procedure)
        parts.append(
            f'<line x1="3" y1="{c}" x2="19" y2="{c}" {stroke} '
            'stroke-width="2.5" stroke-linecap="round"/>'
        )
    else:
        parts.append(f'<circle cx="{c}" cy="{c}" r="1.5" fill="{SYMBOL}"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
        f'height="{size}" viewBox="0 0 22 22">{"".join(parts)}</svg>'
    )


def symbol_url(kind: str) -> str:
    """The chart symbol as a data URI, e.g. for a Leaflet icon."""
    svg = base64.b64encode(symbol_svg(kind).encode()).decode()
    return f"data:image/svg+xml;base64,{svg}"


def navaid_kind(navaid: Any) -> str:
    """VOR, VOR-DME, VORTAC, TACAN, DME, NDB or FIX, from the description."""
    description = getattr(navaid, "description", None)
    description = description.upper() if isinstance(description, str) else ""
    for kind in KINDS:
        if description.endswith(kind):
            return kind.replace("/", "-")
    return str(navaid.type).upper()


def card_html(
    kind: str,
    title: str,
    extra: str = "",
    subtitle: str = "",
    caption: str = "",
) -> str:
    """An information card: the symbol, a title and an extra information
    (e.g. a frequency), a subtitle (e.g. a name), and a caption."""
    mono = "font-family: ui-monospace, monospace; font-size: 1.15em"
    lines = [
        '<div class="head" style="display: flex; align-items: center; '
        f'gap: 6px">{symbol_svg(kind)}'
        f'<b class="title" style="{mono}">{escape(title)}</b>'
        + (
            f'<span class="extra" style="{mono}; opacity: 0.6">'
            f"{escape(extra)}</span>"
            if extra
            else ""
        )
        + "</div>"
    ]
    if subtitle:
        lines.append(
            f'<div class="subtitle" style="font-weight: 600">'
            f"{escape(subtitle)}</div>"
        )
    if caption:
        lines.append(
            f'<div class="caption" style="font-size: 0.9em; opacity: 0.65">'
            f"{escape(caption)}</div>"
        )
    return (
        f'<div class="traffic-card" data-kind="{escape(kind)}" '
        'style="line-height: 1.35">' + "".join(lines) + "</div>"
    )


def navaid_info(navaid: Any) -> dict[str, str]:
    """The content of the card of a navaid: identifier, frequency, name,
    kind."""
    kind = navaid_kind(navaid)
    frequency = getattr(navaid, "frequency", None)
    extra = ""
    if frequency and frequency == frequency:  # not NaN
        extra = (
            f"{frequency:.0f} kHz" if kind == "NDB" else f"{frequency:.2f} MHz"
        )
    name = getattr(navaid, "description", None)
    name = name.strip() if isinstance(name, str) else ""
    for suffix in (kind, kind.replace("-", "/")):
        if name.upper().endswith(suffix):
            name = name[: -len(suffix)].strip()
    return dict(
        kind=kind,
        title=navaid.name,
        extra=extra,
        subtitle=name.title(),
        caption=kind,
    )


def airport_info(airport: Any) -> dict[str, str]:
    """The content of the card of an airport: codes, name, country,
    altitude."""
    iata = airport.iata if isinstance(airport.iata, str) else ""
    details = ["airport", airport.country]
    if airport.altitude == airport.altitude:  # not NaN
        details.append(f"{airport.altitude:,.0f} ft")
    caption = " · ".join(str(x) for x in details if x)
    return dict(
        kind="airport",
        title=airport.icao,
        extra=iata,
        subtitle=airport.name,
        caption=caption,
    )


def navaid_card(navaid: Any) -> str:
    """The information card of a navaid, as HTML."""
    return card_html(**navaid_info(navaid))


def airport_card(airport: Any) -> str:
    """The information card of an airport, as HTML."""
    return card_html(**airport_info(airport))
