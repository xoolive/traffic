from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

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
        root / "testland" / f"{effective}.tar.zst",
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
