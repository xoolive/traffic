"""The limits of the airspaces of all the sources, in flight levels: 0 for
the ground or a missing lower limit, inf for no (or a missing) upper limit."""

from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from traffic.data.resolver.providers import (
    AIXMAirspacesProvider,
    DDRAirspacesProvider,
    FaaArcgisAirspacesProvider,
    NasrAirspacesProvider,
)
from traffic.data.resolver.providers.airspaces import lower_level, upper_level
from traffic.data.resolver.providers.faa import ARCGIS_DATASETS

pytest.importorskip("thrust.airspaces", exc_type=ImportError)

SQUARE = [(1.0, 43.0), (2.0, 43.0), (2.0, 44.0), (1.0, 44.0), (1.0, 43.0)]


def test_levels() -> None:
    assert lower_level(None) == 0 and lower_level(float("nan")) == 0
    assert lower_level(45) == 45
    assert upper_level(None) == math.inf and upper_level(999) == math.inf
    assert upper_level(float("nan")) == math.inf
    assert upper_level(195) == 195


@dataclass
class Record:
    """An AirspaceRecord of thrust."""

    designator: str
    lower: None | float
    upper: None | float
    name: None | str = "TEST"
    type_: None | str = "CTA"
    coordinates: list[tuple[float, float]] = field(
        default_factory=lambda: SQUARE
    )

    def to_dict(self) -> dict[str, Any]:
        # as thrust: no key for the missing values
        d = {
            "designator": self.designator,
            "name": self.name,
            "type": self.type_,
            "lower": self.lower,
            "upper": self.upper,
            "coordinates": self.coordinates,
        }
        return {k: v for k, v in d.items() if v is not None}


class Source:
    def __init__(self, records: list[Record]) -> None:
        self.records = records

    def list_airspaces(self) -> list[Record]:
        return self.records

    def resolve_airspace(self, code: str) -> list[Record]:
        return [r for r in self.records if r.designator == code]


RECORDS = [
    Record("XXCTA", 0.0, 195.0),
    Record("XXUNL", 195.0, None),  # UNL in AIXM
    Record("XXDDR", 245.0, 999.0, name=None, type_=None),  # FL999 in DDR
    Record("XXGND", None, 65.0),
]
EXPECTED = {
    "XXCTA": (0, 195),
    "XXUNL": (195, math.inf),
    "XXDDR": (245, math.inf),
    "XXGND": (0, 65),
}


@pytest.mark.parametrize(
    "cls, source",
    [
        (AIXMAirspacesProvider, "eurocontrol_aixm"),
        (AIXMAirspacesProvider, "eaipchina_aixm"),
        (DDRAirspacesProvider, "eurocontrol_ddr"),
    ],
)
def test_aixm_ddr_limits(cls: Any, source: str) -> None:
    # the provider, with records instead of the files of a cycle
    provider = object.__new__(cls)
    provider.source = source
    provider._source = Source(RECORDS)
    provider._fra_source = Source([])
    for code, levels in EXPECTED.items():
        (candidate,) = provider.resolve(code)
        assert candidate.source == source
        assert (
            candidate.payload["lower"],
            candidate.payload["upper"],
        ) == levels
    frame = provider.to_dataframe().set_index("designator")
    for code, levels in EXPECTED.items():
        assert tuple(frame.loc[code, ["lower", "upper"]]) == levels
    assert {"name", "type", "coordinates"} <= set(frame.columns)


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _volume(operation: str, lower: str, upper: str, ring: str) -> str:
    return (
        f"<AirspaceGeometryComponent><operation>{operation}</operation>"
        f"<theAirspaceVolume><AirspaceVolume>{upper}{lower}"
        "<horizontalProjection><Surface><patches><PolygonPatch><exterior>"
        f"{ring}</exterior></PolygonPatch></patches></Surface>"
        "</horizontalProjection></AirspaceVolume></theAirspaceVolume>"
        "</AirspaceGeometryComponent>"
    )


def _airspace(designator: str, name: str, sua: str, volumes: str) -> str:
    return (
        "<hasMember><Airspace><timeSlice><AirspaceTimeSlice>"
        f"<designator>{designator}</designator><name>{name}</name>"
        f"<geometryComponent>{volumes}</geometryComponent>"
        f"<extension><AirspaceExtension><suaType>{sua}</suaType>"
        "</AirspaceExtension></extension>"
        "</AirspaceTimeSlice></timeSlice></Airspace></hasMember>"
    )


def test_nasr_limits(tmp_path: Path) -> None:
    """A NASR subscription file with two special use airspaces (AIXM 5.0,
    positions as longitude, latitude)."""
    ring = (
        "<LinearRing><pos>-117.0 33.0</pos><pos>-116.0 33.0</pos>"
        "<pos>-116.0 34.0</pos><pos>-117.0 33.0</pos></LinearRing>"
    )
    circle = (
        "<Ring><curveMember><Curve><segments><CircleByCenterPoint>"
        "<pointProperty><Point><pos>-116.5 33.5</pos></Point></pointProperty>"
        '<radius uom="NM">5</radius></CircleByCenterPoint></segments>'
        "</Curve></curveMember></Ring>"
    )
    restricted = _airspace(
        "R9999",
        "R-9999 TEST, CA",
        "RA",
        _volume(
            "BASE",
            '<lowerLimit uom="FT">15000</lowerLimit>',
            '<upperLimit uom="FL">270</upperLimit>',
            ring,
        ),
    )
    moa = _airspace(
        "MTEST",
        "TEST MOA, CA",
        "MOA",
        _volume(
            "BASE",
            '<lowerLimit uom="FT">GND</lowerLimit>',
            '<upperLimit uom="OTHER">UNL</upperLimit>',
            circle,
        ),
    )
    xml = f"<SaaMessage>{restricted}{moa}</SaaMessage>".encode()
    saa = _zip({"Saa_Sub_File.zip": _zip({"R-9999 TEST, CA.xml": xml})})
    path = tmp_path / "28DaySubscription_Effective_2026-11-26.zip"
    inner = "Additional_Data/AIXM/SAA-AIXM_5_Schema/SaaSubscriberFile.zip"
    path.write_bytes(_zip({inner: saa}))
    provider = NasrAirspacesProvider(path)

    (r9999,) = provider.resolve("R9999")
    assert r9999.payload["type"] == "R"
    assert (r9999.payload["lower"], r9999.payload["upper"]) == (150, 270)
    lon, lat = r9999.payload["coordinates"][1]
    assert (lon, lat) == (-116.0, 33.0)

    (moa_volume,) = provider.resolve("MTEST")
    assert moa_volume.payload["type"] == "MOA"
    assert (moa_volume.payload["lower"], moa_volume.payload["upper"]) == (
        0,
        math.inf,
    )

    frame = provider.to_dataframe().set_index("designator")
    assert tuple(frame.loc["R9999", ["lower", "upper"]]) == (150, 270)
    assert tuple(frame.loc["MTEST", ["lower", "upper"]]) == (0, math.inf)


def _feature(name: str, **limits: Any) -> dict[str, Any]:
    ring = [[-122.0, 37.0], [-121.0, 37.0], [-121.0, 38.0], [-122.0, 37.0]]
    return {
        "type": "Feature",
        "properties": {"NAME": name, "TYPE_CODE": "R", **limits},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def test_arcgis_limits(tmp_path: Path) -> None:
    """The layers of the open data of the FAA, cached: limits in feet or
    flight levels, as numbers or text."""
    features = [
        _feature("R-1", UPPER_VAL="4500", UPPER_UOM="FT", UPPER_CODE="MSL",
                 LOWER_VAL="0", LOWER_UOM="FT", LOWER_CODE="SFC"),
        _feature("R-2", UPPER_VAL=270, UPPER_UOM="FL", UPPER_CODE="STD",
                 LOWER_VAL=15000, LOWER_UOM="FT", LOWER_CODE="MSL"),
        _feature("R-3", UPPER_CODE="UNLTD", LOWER_VAL=180, LOWER_UOM="FL"),
        _feature("R-4", UPPER_VAL=-9998, LOWER_VAL=-9998),
        _feature("R-5"),
    ]  # fmt: skip
    for filename in ARCGIS_DATASETS:
        content = (
            features if filename == "faa_special_use_airspace.json" else []
        )
        (tmp_path / filename).write_text(
            json.dumps({"type": "FeatureCollection", "features": content})
        )
    provider = FaaArcgisAirspacesProvider(tmp_path)
    expected = {
        "R-1": (0, 45),
        "R-2": (150, 270),
        "R-3": (180, math.inf),
        "R-4": (0, math.inf),
        "R-5": (0, math.inf),
    }
    for code, levels in expected.items():
        (candidate,) = provider.resolve(code)
        assert (
            candidate.payload["lower"],
            candidate.payload["upper"],
        ) == levels
    frame = provider.to_dataframe().set_index("designator")
    for code, levels in expected.items():
        assert tuple(frame.loc[code, ["lower", "upper"]]) == levels
