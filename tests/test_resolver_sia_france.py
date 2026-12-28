# ruff: noqa: E501
from __future__ import annotations

import configparser
import zipfile
from pathlib import Path
from typing import Any

import pytest

from shapely.geometry import Point
from traffic.data.resolver import Resolver

pytest.importorskip("thrust.airspaces", exc_type=ImportError)
from thrust import airspaces

if not hasattr(airspaces, "SiaFranceAirspacesSource"):
    pytest.skip("thrust without the SIA source", allow_module_level=True)

XML = """<?xml version="1.0" encoding="UTF-8"?>
<AIXM-Snapshot origin="Sia-France" version="4.5" effective="{date}T00:00:00.000+01:00">
  <Ase><AseUid mid="1"><codeType>CTR</codeType><codeId>LFZZ</codeId></AseUid><txtName>TESTVILLE</txtName>
    <codeDistVerUpper>ALT</codeDistVerUpper><valDistVerUpper>2000</valDistVerUpper><uomDistVerUpper>FT</uomDistVerUpper></Ase>
  <Ase><AseUid mid="2"><codeType>TMA</codeType><codeId>LFZZ</codeId></AseUid><txtName>TESTVILLE</txtName>
    <codeDistVerLower>ALT</codeDistVerLower><valDistVerLower>2000</valDistVerLower><uomDistVerLower>FT</uomDistVerLower>
    <codeDistVerUpper>STD</codeDistVerUpper><valDistVerUpper>65</valDistVerUpper><uomDistVerUpper>FL</uomDistVerUpper></Ase>
  <Ase><AseUid mid="3"><codeType>D-OTHER</codeType><codeId>LF9999</codeId></AseUid><txtLocalType>AER</txtLocalType><txtName>9999</txtName></Ase>
  <Abd><AbdUid><AseUid mid="1"/></AbdUid><Circle><geoLatCen>440000.00N</geoLatCen><geoLongCen>0010000.00E</geoLongCen><valRadius>5</valRadius><uomRadius>NM</uomRadius></Circle></Abd>
  <Abd><AbdUid><AseUid mid="2"/></AbdUid>
    <Avx><codeType>GRC</codeType><geoLat>{lat}N</geoLat><geoLong>0003000.00E</geoLong></Avx>
    <Avx><codeType>GRC</codeType><geoLat>443000.00N</geoLat><geoLong>0013000.00E</geoLong></Avx>
    <Avx><codeType>GRC</codeType><geoLat>433000.00N</geoLat><geoLong>0013000.00E</geoLong></Avx>
    <Avx><codeType>GRC</codeType><geoLat>433000.00N</geoLat><geoLong>0003000.00E</geoLong></Avx></Abd>
  <Abd><AbdUid><AseUid mid="3"/></AbdUid><Avx><codeType>GRC</codeType><geoLat>440440.00N</geoLat><geoLong>0010137.00E</geoLong></Avx></Abd>
  <Ahp><AhpUid mid="40"><codeId>LFZZ</codeId></AhpUid><txtName>TESTVILLE</txtName><geoLat>440000.00N</geoLat><geoLong>0010000.00E</geoLong></Ahp>
  <Dpn><DpnUid mid="50"><codeId>AAAAA</codeId><geoLat>441743.00N</geoLat><geoLong>0014456.00E</geoLong></DpnUid><codeType>ICAO</codeType></Dpn>
  <Dpn><DpnUid mid="51"><codeId>BBBBB</codeId><geoLat>450000.00N</geoLat><geoLong>0020000.00E</geoLong></DpnUid><codeType>ICAO</codeType></Dpn>
  <Vor><VorUid mid="60"><codeId>ZZZ</codeId><geoLat>443050.00N</geoLat><geoLong>0011820.00E</geoLong></VorUid><txtName>TESTVILLE</txtName></Vor>
  <Rte><RteUid mid="70"><txtDesig>UZ999</txtDesig></RteUid></Rte>
  <Rsg><RsgUid mid="71"><RteUid mid="70"/><DpnUidSta mid="50"/><VorUidEnd mid="60"/></RsgUid></Rsg>
  <Rsg><RsgUid mid="72"><RteUid mid="70"/><VorUidSta mid="60"/><DpnUidEnd mid="51"/></RsgUid></Rsg>
</AIXM-Snapshot>"""


def write_export(folder: Path, date: str, version: int, lat: str) -> Path:
    """An export of the SIA, in its sub-folder (20261126/)."""
    path = (
        folder
        / date.replace("-", "")
        / f"export_xml_bd_sia_{date}-v{version:02d}.zip"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"AIXM4.5_all_FR_OM_{date}.xml", XML.format(date=date, lat=lat)
        )
        archive.writestr("Lisez_moi.txt", "readme")
    return path


@pytest.fixture
def exports(tmp_path: Path) -> Path:
    write_export(tmp_path, "2026-10-29", 1, "450000.00")
    write_export(tmp_path, "2026-11-26", 1, "450000.00")
    write_export(tmp_path, "2026-11-26", 3, "443000.00")
    return tmp_path


def test_sia_france_cycles(exports: Path) -> None:
    resolver = Resolver([]).sia_france(exports)
    sources = [s for s in resolver.sources if s.label == "aixm_france"]
    # one source per cycle, its highest version
    assert [s.airac for s in sources] == ["2611", "2612"]
    assert sources[-1].path.endswith("2026-11-26-v03.zip")

    fix = resolver.resolve(fix="AAAAA", when="2026-12-01").selected
    assert fix is not None and fix.source == "aixm_france"
    assert fix.payload["latitude"] == pytest.approx(44.2953, abs=1e-4)
    navaid = resolver.resolve(navaid="ZZZ").selected
    assert navaid is not None and navaid.payload["point_type"] == "VOR"
    airport = resolver.resolve(airport="LFZZ").selected
    assert airport is not None and airport.source == "aixm_france"

    # the cycle in effect at a date only
    one = Resolver([]).sia_france(exports, when="2026-11-01")
    assert [s.airac for s in one.sources if s.label == "aixm_france"] == [
        "2611"
    ]
    with pytest.raises(FileNotFoundError):
        Resolver([]).sia_france(exports / "nothing")


def test_sia_france_airspaces(exports: Path) -> None:
    resolver = Resolver([]).sia_france(exports)
    # the CTR and the TMA share their designator
    result = resolver.resolve(airspace="LFZZ")
    candidates = [result.selected, *result.alternatives]
    assert sorted(c.payload["type"] for c in candidates) == ["CTR", "TMA"]
    tma = next(c for c in candidates if c.payload["type"] == "TMA")
    # the highest version of the latest export: its first vertex
    assert tma.payload["coordinates"][0] == pytest.approx((0.5, 44.5))
    assert (tma.payload["lower"], tma.payload["upper"]) == (20.0, 65.0)

    # an airspace defined by a point only
    model = resolver.resolve(airspace="LF9999").selected
    assert model is not None
    assert model.payload["coordinates"] == []
    assert model.payload["point"] == pytest.approx((1.0269444, 44.0777778))
    assert model.payload["radius"] is None

    frame = resolver.data(source="aixm_france", kind="airspace")
    assert {"point", "radius"} <= set(frame.columns)
    assert frame["point"].notna().sum() == 1


def test_sia_france_routes(exports: Path) -> None:
    resolver = Resolver([]).sia_france(exports)
    segments = resolver.parse_route("AAAAA UZ999 BBBBB", when="2026-12-01")
    assert segments.data["name"].tolist() == ["UZ999", "UZ999"]


def test_sia_france_configuration(
    exports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import traffic

    config = configparser.ConfigParser()
    config.read_string(f"[airac.sia_france]\nroot = {exports}\n")
    monkeypatch.setattr(traffic, "config", config)
    resolver = Resolver([]).from_config()
    assert [s.airac for s in resolver.sources if s.label == "aixm_france"] == [
        "2611",
        "2612",
    ]


def test_sia_france_export_of_the_sia(
    airac_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The export of the SIA in ``$AIRAC_DATA/sia_france``, if any."""
    import traffic.data.resolver as module
    from traffic.data.basic.airspaces import Airspaces

    folder = airac_data("sia_france")
    resolver = Resolver([]).sia_france(folder)
    narak = resolver.resolve(fix="NARAK").selected
    assert narak is not None
    assert narak.payload["latitude"] == pytest.approx(44.2953, abs=1e-3)
    assert narak.payload["longitude"] == pytest.approx(1.7489, abs=1e-3)

    monkeypatch.setattr(module, "_DEFAULT_RESOLVER", resolver)
    ctr = Airspaces().get("LFBO", type_="CTR")
    tma = Airspaces().get("LFBO", type_="TMA")
    assert ctr.shape.area > 0 and tma.shape.area > ctr.shape.area
    assert ctr.elements[0].lower == 0


def test_sia_france_siv_toulouse(
    airac_data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SIV of Toulouse, found by its type and its name in the export of
    the SIA in ``$AIRAC_DATA/sia_france``."""
    import traffic.data.resolver as module
    from traffic.data.basic.airspaces import Airspaces

    folder = airac_data("sia_france")
    monkeypatch.setattr(
        module, "_DEFAULT_RESOLVER", Resolver([]).sia_france(folder)
    )
    siv = Airspaces().get("SIV TOULOUSE", source="aixm_france")
    assert siv.designator == "LFBOFS1"
    assert siv.type == "SIV"
    assert [(e.lower, e.upper) for e in siv] == [(0.0, 115.0)]
    # around Toulouse-Blagnac
    assert siv.shape.contains(Point(1.37, 43.63))
