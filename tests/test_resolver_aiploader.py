from __future__ import annotations

import importlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from traffic.data.resolver import Resolver

pytest.importorskip("thrust.navpoints", exc_type=ImportError)
from thrust import navpoints

if not hasattr(navpoints, "AiploaderNavpointsSource"):
    pytest.skip("thrust without aiploader sources", allow_module_level=True)

try:
    from compression import zstd  # ty: ignore[unresolved-import]  # 3.14

    compress = zstd.compress
except ImportError:
    zstandard = pytest.importorskip("zstandard")
    compress = zstandard.ZstdCompressor().compress


def write_archive(path: Path, tables: dict[str, object]) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in tables.items():
            data = json.dumps(content).encode()
            info = tarfile.TarInfo(f"{name}.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(compress(buffer.getvalue()))


def write_edition(root: Path, effective: str, latitude: float) -> None:
    """An edition of testland, with the fix AAAAA at a latitude."""
    points = [
        {"id": "AAAAA", "ident": "AAAAA", "kind": "waypoint",
         "latitude": latitude, "longitude": 139.0},
        {"id": "XYZ@VOR/DME", "ident": "XYZ", "kind": "VOR/DME",
         "latitude": 35.5, "longitude": 139.5},
        {"id": "BBBBB", "ident": "BBBBB", "kind": "waypoint",
         "latitude": 36.0, "longitude": 140.0},
        {"id": "ZZZZ", "ident": "ZZZZ", "kind": "airport",
         "latitude": 35.2, "longitude": 139.2},
    ]  # fmt: skip
    airport = dict(icao="ZZZZ", iata="ZZZ", latitude=35.2, longitude=139.2)
    route = ["AAAAA", "XYZ@VOR/DME", "BBBBB"]
    write_archive(
        root / "asia" / "testland" / f"{effective}.tar.zst",
        {
            "manifest": {
                "format": 1,
                "country": "testland",
                "effective": effective,
                "tables": {"points": 4, "airports": 1, "routes": 1},
            },
            "points": points,
            "airports": [airport],
            "routes": [{"designator": "Y999", "points": route}],
        },
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write_edition(tmp_path, "2026-11-26", 35.0)
    return tmp_path


def test_aiploader_airports_points_airways(root: Path) -> None:
    resolver = Resolver(providers=[]).aiploader(root, when="2026-12-19")

    airport = resolver.resolve(airport="ZZZ").selected
    assert airport is not None and airport.source == "aiploader_testland"
    assert airport.code == "ZZZZ"
    assert airport.payload["country"] == "testland"

    navaid = resolver.resolve("XYZ").selected
    assert navaid is not None and navaid.kind == "navaid"
    assert navaid.payload["point_type"] == "VOR/DME"

    fix = resolver.resolve("AAAAA", kind="fix").selected
    assert fix is not None and fix.payload["latitude"] == 35.0

    airway = resolver.resolve("Y999", kind="airway").selected
    assert airway is not None
    codes = [p["code"] for p in airway.payload["points"]]
    assert codes == ["AAAAA", "XYZ", "BBBBB"]


def test_aiploader_sources_by_country(root: Path) -> None:
    resolver = Resolver(providers=[]).aiploader(root, when="2026-12-19")
    frame = resolver.sources_frame().query("family == 'aiploader'")
    assert frame.label.tolist() == ["aiploader_testland"]
    # an edition published at an AIRAC date
    assert frame.airac.tolist() == ["2612"]
    assert frame.effective.tolist() == ["2026-11-26"]
    # the columns empty for all the candidates are dropped
    columns = resolver.resolve(airport="ZZZZ").to_frame().columns
    assert "altitude" not in columns and "country" in columns


def test_editions_in_effect(root: Path) -> None:
    # in the next edition, AAAAA moves
    write_edition(root, "2027-01-21", 35.1)
    resolver = (
        Resolver(providers=[])
        .aiploader(root, when="2026-12-19")
        .aiploader(root, when="2027-02-01")
    )
    frame = resolver.sources_frame().query("family == 'aiploader'")
    assert frame.effective.tolist() == [
        "2026-11-26",
        "2027-01-21",
    ]

    def resolve(when: str) -> list[float]:
        result = resolver.resolve("AAAAA", kind="fix", when=when)
        return [
            c.payload["latitude"]
            for c in (result.selected, *result.alternatives)
        ]

    # one candidate, from the edition in effect at the date
    assert resolve("2026-12-19") == [35.0]
    assert resolve("2027-02-01") == [35.1]
    # before them all, the earliest one
    assert resolve("2020-01-01") == [35.0]


def limit(value: float, unit: str, reference: str) -> dict[str, object]:
    return {"text": f"{value} {unit}", "value": value, "unit": unit,
            "reference": reference}  # fmt: skip


def square(lon: float, lat: float) -> list[list[float]]:
    return [[lon, lat], [lon + 1, lat], [lon + 1, lat + 1], [lon, lat + 1],
            [lon, lat]]  # fmt: skip


def write_airspaces(root: Path, effective: str) -> None:
    """An edition of airspaces of testland: a SIV, a TMA of two volumes
    (the upper one up to UNL), a CTR with the same designator as the TMA
    (as in the export of the French AIP), a degenerate volume, and a site
    defined by a point only."""
    airspaces = [
        {"id": "1001", "type": "SIV", "name": "TESTVILLE",
         "designator": "XXTVFS1",
         "volumes": [{"lower": limit(0, "FT", "SFC"),
                      "upper": limit(115, "FL", "STD"),
                      "polygon": square(1, 43)}]},
        {"id": "1002", "type": "TMA", "name": "TESTVILLE",
         "designator": "XXTV",
         "volumes": [{"part": "1", "class": "D",
                      "lower": limit(1500, "FT", "MSL"),
                      "upper": {**limit(3000, "FT", "MSL"),
                                "alternatives": [limit(65, "FL", "STD")]},
                      "polygon": square(1, 43)},
                     {"part": "2", "class": "E",
                      "lower": limit(65, "FL", "STD"),
                      "upper": {"text": "UNL", "reference": "UNL"},
                      "polygon": square(2, 43)}]},
        {"id": "1003", "type": "CTR", "name": "TESTVILLE",
         "designator": "XXTV",
         "volumes": [{"lower": limit(0, "FT", "SFC"),
                      "upper": limit(1500, "FT", "MSL"),
                      "polygon": square(1.2, 43.2)}]},
        {"id": "1005", "type": "AER", "name": "2 A", "designator": "XXAER2",
         "volumes": [{"lower": limit(0, "FT", "SFC"),
                      "upper": limit(65, "FL", "STD"),
                      "polygon": square(3, 43)}]},
        {"id": "1006", "type": "AER", "name": "2 B", "designator": "XXAER2",
         "volumes": [{"lower": limit(65, "FL", "STD"),
                      "upper": limit(95, "FL", "STD"),
                      "polygon": square(4, 43)}]},
        {"id": "1004", "type": "AER", "name": "1", "designator": "XXAER1",
         "volumes": [{"lower": limit(0, "FT", "SFC"),
                      "upper": limit(300, "FT", "MSL"),
                      "polygon": [[1.0, 43.0], [1.0, 43.0]]}]},
        # a site defined by a point only (model flying, in France)
        {"id": "1007", "type": "VOL", "name": "6105",
         "designator": "XXV6105",
         "volumes": [{"lower": limit(500, "FT", "SFC"),
                      "upper": limit(55, "FL", "STD"),
                      "boundary": [{"kind": "point", "latitude": 43.5,
                                    "longitude": 1.5}],
                      "point": [1.5, 43.5]}]},
    ]  # fmt: skip
    write_archive(
        root / "testland" / f"{effective}.tar.zst",
        {
            "manifest": {
                "format": 1,
                "country": "testland",
                "effective": effective,
                "tables": {"airspaces": len(airspaces)},
            },
            "airspaces": airspaces,
        },
    )


@pytest.fixture
def airspaces_root(root: Path) -> Path:
    if not hasattr(
        importlib.import_module("thrust.airspaces"),
        "AiploaderAirspacesSource",
    ):
        pytest.skip("thrust without aiploader airspaces")
    # the airspaces in an edition of their own, before the other one
    write_airspaces(root, "2026-10-30")
    return root


def test_aiploader_airspaces(airspaces_root: Path) -> None:
    resolver = Resolver(providers=[]).aiploader(
        airspaces_root, when="2026-12-19"
    )

    # by designator, or by type and name (the ids of the archive are those
    # of the SIA)
    for code in ("XXTVFS1", "SIV TESTVILLE", "siv testville"):
        result = resolver.resolve(airspace=code)
        assert result.selected is not None, code
        assert result.alternatives == ()
        siv = result.selected
        assert siv.source == "aiploader_testland"
        assert siv.code == "XXTVFS1"
        assert siv.payload["type"] == "SIV"
        assert siv.payload["lower"] == 0 and siv.payload["upper"] == 115

    # one candidate per volume; UNL as inf, the higher of two limits,
    # the altitudes in flight levels
    result = resolver.resolve(airspace="TMA TESTVILLE")
    volumes = [result.selected, *result.alternatives]
    assert {c.payload["type"] for c in volumes if c is not None} == {"TMA"}
    limits = sorted(
        (c.payload["lower"], c.payload["upper"])
        for c in volumes
        if c is not None
    )
    assert limits == [(15, 65), (65, float("inf"))]

    # a designator shared by several airspaces: all their volumes
    result = resolver.resolve(airspace="XXTV")
    types = sorted(
        c.payload["type"]
        for c in (result.selected, *result.alternatives)
        if c is not None
    )
    assert types == ["CTR", "TMA", "TMA"]

    # not for the other kinds
    assert resolver.resolve("XXTVFS1", kind="fix").selected is None

    # a volume defined by a point only: no coordinates, its point
    result = resolver.resolve(airspace="XXV6105")
    site = result.selected
    assert site is not None and result.alternatives == ()
    assert not site.payload["coordinates"]
    assert tuple(site.payload["point"]) == (1.5, 43.5)
    assert site.payload["lower"] == 5 and site.payload["upper"] == 55

    frame = resolver.data(source="aiploader_testland", kind="airspace")
    assert len(frame) == 8
    assert {"designator", "name", "type", "lower", "upper", "point"} <= set(
        frame.columns
    )
    (point,) = frame.query("designator == 'XXV6105'").point
    assert tuple(point) == (1.5, 43.5)


def test_aiploader_airspace_objects(
    airspaces_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traffic.data import airspaces
    from traffic.data import resolver as default

    resolver = Resolver(providers=[]).aiploader(
        airspaces_root, when="2026-12-19"
    )
    monkeypatch.setattr(default, "_DEFAULT_RESOLVER", resolver)

    siv = airspaces.get("SIV TESTVILLE")
    assert siv.designator == "XXTVFS1" and siv.type == "SIV"
    assert [(e.lower, e.upper) for e in siv.elements] == [(0, 115)]

    tma = airspaces.get("TMA TESTVILLE", source="aiploader_testland")
    assert len(tma.elements) == 2
    assert {(e.lower, e.upper) for e in tma.elements} == {
        (15, 65),
        (65, float("inf")),
    }

    # the volumes of a degenerate polygon are left aside
    with pytest.raises(AttributeError, match="no polygon"):
        airspaces.get("XXAER1")

    # a site defined by a point only, without radius: no airspace
    with pytest.raises(AttributeError, match="point only"):
        airspaces.get("XXV6105")

    # airspaces of the same type sharing a designator: one airspace
    aer = airspaces.get("XXAER2")
    assert aer.type == "AER" and len(aer.elements) == 2

    # airspaces of different types: one of them, or their union
    with pytest.raises(LookupError, match=r"CTR .* TMA"):
        airspaces.get("XXTV")
    assert airspaces.get("XXTV", type_="CTR").type == "CTR"
    assert airspaces.type("TMA")["XXTV"].type == "TMA"
    union = airspaces.get("XXTV", union=True)
    assert union.type == "CTR+TMA"
    assert union.flatten().area > tma.flatten().area


@pytest.mark.parametrize(
    ("country", "edition", "codes"),
    [
        # Tianjin Binhai (ZBTJ), in the eAIP of China
        (
            "china",
            "2026-12-23",
            ["CTR ZBTJ", "ZBTJAPP", "ZBTJAP01N", "ZBTJAP02S", "ZBTJAP03"],
        ),
        # Tokyo Haneda (RJTT), and the approach of Tokyo
        ("japan", "2026-12-24", ["CTR TOKYO", "APP Tokyo"]),
    ],
)
def test_aiploader_airspaces_of_the_archives(
    airac_data: Any,
    monkeypatch: pytest.MonkeyPatch,
    country: str,
    edition: str,
    codes: list[str],
) -> None:
    """The airspaces of the archives in ``$AIRAC_DATA/aiploader``, if any."""
    from traffic.data import airspaces
    from traffic.data import resolver as default

    root = airac_data("aiploader")
    if not list(root.glob(f"*/{country}/{edition}.tar.zst")):
        pytest.skip(f"No archive of {country} for {edition}")
    resolver = Resolver(providers=[]).aiploader(root, when=edition)
    monkeypatch.setattr(default, "_DEFAULT_RESOLVER", resolver)
    for code in codes:
        airspace = airspaces.get(code, source=f"aiploader_{country}")
        assert airspace.shape.area > 0, code
        assert all((e.lower or 0) < (e.upper or 0) for e in airspace), code
