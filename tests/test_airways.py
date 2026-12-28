import pickle
from typing import Any

import pytest

from traffic.data import airways


def test_basic() -> None:
    with pytest.raises(AttributeError):
        _foo = airways["FOO"]

    l888 = airways["L888"]
    assert l888 is not None
    l888_shape = l888.project_shape()
    assert l888_shape is not None
    assert 2.8e6 < l888_shape.length < 3e6


def test_search() -> None:
    narak_airways = set(
        route
        for route in airways.search("NARAK").data.route
        if route.startswith("U")
    )
    assert narak_airways == {"UN859", "UN869", "UT122", "UY155", "UZ365"}


def test_extent(fir: Any) -> None:
    LSAS = fir("LSAS")
    assert LSAS is not None
    air_ext = airways.extent(LSAS)
    assert air_ext is not None
    swiss_length = max(
        air_ext_shape.length
        for route in air_ext.search("DITON").data.route
        for air_ext_shape in [air_ext[route].project_shape()]
        if air_ext_shape is not None
    )
    full_length = max(
        airway_shape.length
        for route in air_ext.search("DITON").data.route
        for airway_shape in [airways[route].project_shape()]
        if airway_shape is not None
    )
    assert swiss_length < 1e6 < full_length

    LFBB = fir("LFBB")
    air_ext = airways.extent(LFBB)
    assert air_ext is not None

    short_un871 = air_ext["UN871"]
    assert list(navaid.name for navaid in short_un871.navaids) == [
        "LARDA",
        "RONNY",
        "TOPTU",
        "GONUP",
        "TOU",
        "GAI",
        "MAKIL",
        "DITEV",
        "MEN",
    ]

    assert len(short_un871["LARDA", "TOPTU"].shape.coords) == 3
    assert len(short_un871["TOPTU", "LARDA"].shape.coords) == 3

    with pytest.raises(RuntimeError):
        short_un871["LARDA", "LARDA"]
    with pytest.raises(ValueError):
        short_un871["ERROR", "LARDA"]
    with pytest.raises(ValueError):
        short_un871["LARDA", "ERROR"]


def test_pickling() -> None:
    original = airways["L888"]
    p = pickle.dumps(original)
    restored = pickle.loads(p)
    assert restored is not None
