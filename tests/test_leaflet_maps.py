"""Leaflet maps (map_leaflet) are framed without the browser."""

from __future__ import annotations

import pytest

pytest.importorskip("ipyleaflet")

from traffic.data import navaids
from traffic.visualize.leaflet import fit


def test_fit_frames_the_positions() -> None:
    view = fit([43.6, 49.0], [1.4, 2.5])
    lat, lon = view["center"]
    assert 46.0 < lat < 46.7  # Mercator middle, north of 46.3
    assert lon == pytest.approx(1.95)
    assert view["zoom"] == 6
    # a single point is not zoomed in endlessly
    assert fit([43.6], [1.4])["zoom"] == 18


def test_navaid_map_leaflet() -> None:
    navaid = navaids["TOU"]
    assert navaid is not None
    m = navaid.map_leaflet()
    assert type(m).__name__ == "Map"
    assert tuple(m.center) == pytest.approx(navaid.latlon)


def test_aeroway_cards() -> None:
    from traffic.visualize.symbols import aeroway_info, card_html

    info = aeroway_info("parking_position", "E18", None)
    assert info == dict(
        kind="parking_position",
        title="E18",
        subtitle="",
        caption="parking position",
    )
    card = card_html(**info)
    assert 'data-kind="parking_position"' in card
    assert 'class="title"' in card and ">E18</text>" in card
    assert "#FFDA00" in card  # black on yellow

    card = card_html(**aeroway_info("terminal", "B", "Hall B"))
    assert "#12275D" in card and "Hall B" in card
    # no designator: no sign, only the kind
    assert "<svg" not in card_html(**aeroway_info("taxiway", None, None))
