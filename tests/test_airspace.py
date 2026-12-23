import pickle

import pytest

from traffic.core import Airspace
from traffic.data import eurofirs

try:
    from traffic.data import ddr_airspaces
except RuntimeError:
    ddr_data = False
else:
    ddr_data = True


def test_airspace() -> None:
    EBBU = eurofirs["EBBU"]
    EHAA = eurofirs["EHAA"]

    summed = EBBU + EHAA
    lon1, lon2, lat1, lat2 = summed.extent
    lat, lon = summed.point.latlon

    assert lat1 < lat < lat2
    assert lon1 < lon < lon2
    assert summed.area > EBBU.area
    assert summed.area > EHAA.area
    assert summed.above(300).area == EHAA.area
    assert (summed.below(190).area - summed.area) / summed.area < 1e-12

    json = summed.export_json()
    assert json["name"] == "BRUSSELS FIR, AMSTERDAM FIR"
    assert Airspace.from_json(json).area == summed.area


def test_area() -> None:
    for fir in eurofirs:
        assert fir.area > 1e6


@pytest.mark.skipif(not ddr_data, reason="No DDR data available")
def test_nm() -> None:
    maastricht = ddr_airspaces["EDYYUTAX"]
    assert maastricht.area > 1e11


def test_pickling() -> None:
    original = eurofirs["EHAA"]
    p = pickle.dumps(original)
    restored = pickle.loads(p)
    assert restored is not None
