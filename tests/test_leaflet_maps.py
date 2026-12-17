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
