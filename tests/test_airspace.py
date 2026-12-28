import pickle
from typing import Any

import pytest

from traffic.core import Airspace

#: the DDR cycle tested, in $AIRAC_DATA
DDR_CYCLE = (
    "eurocontrol_ddr/ENV_PostOPS_AIRAC_2111_04NOV2021_With_Airspace_Closure.zip"
)


def test_airspace(fir: Any) -> None:
    EBBU = fir("EBBU")
    EHAA = fir("EHAA")

    summed = EBBU + EHAA
    lon1, lon2, lat1, lat2 = summed.extent
    lat, lon = summed.point.latlon

    assert lat1 < lat < lat2
    assert lon1 < lon < lon2
    assert summed.area > EBBU.area
    assert summed.area > EHAA.area
    # Brussels FIR up to FL195, Amsterdam FIR without upper limit
    assert summed.above(300).area == EHAA.area
    assert (summed.below(190).area - summed.area) / summed.area < 1e-12

    json = summed.export_json()
    assert json["name"] == "BRUSSELS FIR, AMSTERDAM FIR"
    assert Airspace.from_json(json).area == summed.area


def test_area(fir: Any) -> None:
    for designator in ["EBBU", "EDGG", "EDMM", "EHAA", "EKDK", "LFBB", "LSAS"]:
        assert fir(designator).area > 1e6


@pytest.fixture
def ddr(airac_data: Any) -> Any:
    """The airspaces of the DDR (AIRAC 2111), through the resolver."""
    from traffic.data import airspaces, resolver

    path = airac_data(DDR_CYCLE)
    default = resolver._DEFAULT_RESOLVER  # type: ignore[attr-defined]
    resolver._DEFAULT_RESOLVER = resolver.Resolver(  # type: ignore[attr-defined]
        providers=[]
    ).eurocontrol(ddr=path)
    try:
        yield airspaces.source("eurocontrol_ddr")
    finally:
        resolver._DEFAULT_RESOLVER = default  # type: ignore[attr-defined]


def test_nm(ddr: Any) -> None:
    maastricht = ddr["EDYYUAC"]
    assert maastricht.area > 1e11
    assert [(e.lower, e.upper) for e in maastricht] == [
        (245.0, 255.0),
        (255.0, 285.0),
        (285.0, 325.0),
        (325.0, float("inf")),
    ]


def test_nm_collapsed_sectors(ddr: Any) -> None:
    # the baselines of the former Python parser of the DDR
    assert ddr["EDYYUTAX"].area > 1e11
    assert [(e.lower, e.upper) for e in ddr["LFBBBDX"]] == [
        (145.0, 195.0),
        (195.0, 265.0),
        (265.0, float("inf")),
    ]


def test_pickling(fir: Any) -> None:
    original = fir("EHAA")
    p = pickle.dumps(original)
    restored = pickle.loads(p)
    assert restored is not None
