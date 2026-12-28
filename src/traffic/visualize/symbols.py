"""Chart symbols and information cards for navigation data on maps.

The symbols are drawn as on ICAO charts: a hexagon with a dot for a VOR,
boxed for a VOR-DME, with three tabs for a VORTAC; a box for a DME, tabs
alone for a TACAN; dotted circles for an NDB; a triangle for a fix; a circle
crossed by a runway for an airport.
"""

from __future__ import annotations

import base64
import math
import re
from collections.abc import Sequence
from html import escape
from typing import Any

SYMBOL = "#59adfa"
SHADE = "rgba(0, 0, 0, 0.35)"

KINDS = ["VOR-DME", "VOR/DME", "VORTAC", "TACAN", "VOR", "DME", "NDB"]


# an aircraft seen from above, in the 22 x 22 box of the symbols
PLANE = (
    "M11 2.5c.8 0 1.3.7 1.3 1.6v4.6l6.7 4v1.8l-6.7-2.1v3.9l1.9 1.4v1.4"
    "L11 18.3l-3.2.8v-1.4l1.9-1.4v-3.9L3 14.5v-1.8l6.7-4V4.1"
    "c0-.9.5-1.6 1.3-1.6z"
)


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
    elif kind == "flight":  # a trajectory: an aircraft seen from above
        parts.append(
            f'<path d="{PLANE}" '
            f'fill="{SHADE}" {stroke} stroke-width="1.2" '
            'stroke-linejoin="round"/>'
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


# Airport signs, as painted on the ground or on boards: the background, the
# border (inside the frame) and the text colours
SIGNS = {
    "taxiway": ("#111111", "#FFDA00", "#FFDA00"),
    "apron": ("#111111", "#FFDA00", "#FFDA00"),
    "parking_position": ("#141414", None, "#111111"),
    "terminal": ("#12275D", None, "#FFFFFF"),
    "runway": ("#C8102E", None, "#FFFFFF"),
}
YELLOW = "#FFDA00"


def sign_svg(kind: str, text: str, height: int = 26) -> str:
    """The sign of an element of an airport, with its designator, as SVG:
    yellow on black for taxiways and aprons, black on yellow for parking
    positions, white on blue for terminals and on red for runways."""
    background, border, color = SIGNS[kind]
    width = 60 + 34 * len(text)
    parts = [
        f'<rect x="4" y="4" width="{width - 8}" height="80" rx="2" '
        f'fill="{background}"/>'
    ]
    if kind == "parking_position":
        parts.append(
            f'<rect x="8" y="8" width="{width - 16}" height="72" '
            f'fill="{YELLOW}"/>'
        )
    if border is not None:
        parts.append(
            f'<rect x="10" y="10" width="{width - 20}" height="68" '
            f'fill="none" stroke="{border}" stroke-width="4"/>'
        )
    parts.append(
        f'<text class="title" x="{width / 2:g}" y="62" font-size="50" '
        'font-weight="bold" font-family="Arial, Helvetica, sans-serif" '
        f'text-anchor="middle" fill="{color}">{escape(text)}</text>'
    )
    return (
        f'<svg class="sign" xmlns="http://www.w3.org/2000/svg" '
        f'width="{width * height / 88:.0f}" height="{height}" '
        f'viewBox="0 0 {width} 88">' + "".join(parts) + "</svg>"
    )


def aeroway_info(aeroway: str, ref: Any, name: Any) -> dict[str, str]:
    """The content of the card of an element of an airport (from
    OpenStreetMap): its designator on a sign, its name, its kind."""
    ref = ref.strip() if isinstance(ref, str) else ""
    name = name.strip() if isinstance(name, str) else ""
    return dict(
        kind=aeroway,
        title=ref or name,
        subtitle=name if ref and name != ref else "",
        caption=aeroway.replace("_", " "),
    )


def card_html(
    kind: str,
    title: str,
    extra: str = "",
    subtitle: str = "",
    caption: str = "",
    rows: Sequence[Sequence[str]] = (),
) -> str:
    """An information card: the symbol, a title and an extra information
    (e.g. a frequency), a subtitle (e.g. a name), rows of attributes (e.g.
    the constraints of a leg of a procedure), and a caption. The title of
    an element of an airport (e.g. a taxiway) is drawn on its sign."""
    mono = (
        "font-family: Inconsolata, ui-monospace, monospace; font-size: 1.15em"
    )
    if kind in SIGNS:
        head = sign_svg(kind, title) if title else ""
    else:
        head = (
            f"{symbol_svg(kind)}"
            f'<b class="title" style="{mono}">{escape(title)}</b>'
        )
    lines = []
    if head:
        lines.append(
            '<div class="head" style="display: flex; align-items: center; '
            f'gap: 6px">{head}'
            + (
                f'<span class="extra" style="{mono}; opacity: 0.6">'
                f"{escape(extra)}</span>"
                if extra
                else ""
            )
            + "</div>"
        )
    if subtitle:
        text = escape(subtitle)
        if kind == "flight":  # the icao24 address, in a monospace font
            text = re.sub(
                r"\b[0-9a-f]{6}\b",
                lambda m: (
                    f'<span style="{mono}">'
                    f'<span class="prefix" style="opacity: 0.5">0x</span>'
                    f"{m[0]}</span>"
                ),
                text,
            )
        lines.append(
            f'<div class="subtitle" style="font-weight: 600">{text}</div>'
        )
    for key, value in rows:
        lines.append(
            '<div class="row" style="display: flex; '
            'justify-content: space-between; gap: 12px">'
            f'<span class="key" style="opacity: 0.65">{escape(key)}</span>'
            f'<span class="value">{escape(value)}</span></div>'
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


def flight_info(flight: Any) -> dict[str, str]:
    """The content of the card of a trajectory: callsign, aircraft, times."""
    aircraft = getattr(flight, "aircraft", None)
    typecode = getattr(aircraft, "typecode", None) if aircraft else None
    registration = getattr(aircraft, "registration", None) if aircraft else None
    icao24 = flight.icao24 if isinstance(flight.icao24, str) else ""
    flag = getattr(aircraft, "flag", None) if aircraft else None
    if not isinstance(flag, str) and icao24:  # not in the aircraft database
        from ..data.basic.aircraft import country

        flag = country({"icao24": icao24}).get("flag")
    flag = flag if isinstance(flag, str) and flag != "🏳" else ""
    subtitle = " · ".join(
        str(x) for x in (registration, icao24) if isinstance(x, str) and x
    )
    start, stop = flight.start, flight.stop
    caption = (
        f"{start:%d %b %Y} · {start:%H:%M}-{stop:%H:%M} UTC"
        if start.date() == stop.date()
        else f"{start:%d %b %H:%M} - {stop:%d %b %H:%M} UTC"
    )
    callsign = flight.callsign if isinstance(flight.callsign, str) else ""
    if not callsign:  # the icao24 address is the title
        subtitle = registration if isinstance(registration, str) else ""
    if flag and subtitle:  # before the registration or the icao24 address
        subtitle = f"{flag} {subtitle}"
    return dict(
        kind="flight",
        title=callsign or icao24,
        extra=typecode if isinstance(typecode, str) else "",
        subtitle=subtitle,
        caption=caption,
    )


def flight_card(flight: Any) -> str:
    """The information card of a trajectory, as HTML."""
    return card_html(**flight_info(flight))


def navaid_card(navaid: Any) -> str:
    """The information card of a navaid, as HTML."""
    return card_html(**navaid_info(navaid))


def airport_card(airport: Any) -> str:
    """The information card of an airport, as HTML."""
    return card_html(**airport_info(airport))
