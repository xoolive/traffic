"""The cycle used by each query (``when=``), on the AIRAC data of the
configuration file: each test is skipped when the cycles it needs are not
there (nothing is ever downloaded by the resolver)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import pandas as pd
from traffic.data.resolver import Resolver
from traffic.data.resolver.airac import read_config

pytest.importorskip("thrust")


def configured(provider: str) -> Any:
    """The section ``[airac.<provider>]`` of the configuration file."""
    import traffic

    entry = read_config(traffic.config).get(provider)
    if entry is None:
        pytest.skip(f"No [airac.{provider}] in the configuration file")
    return entry


def utc(day: str) -> pd.Timestamp:
    moment = pd.Timestamp(day, tz="UTC")
    assert isinstance(moment, pd.Timestamp)
    return moment


def test_eurocontrol_cycle_in_effect() -> None:
    cycles = configured("eurocontrol.aixm").all()
    if not {"2202", "2404"} <= set(cycles):
        pytest.skip("AIRAC 2202 and 2404 of EUROCONTROL are needed")
    # the points are read with the whole data set (traffic_data only holds
    # the navaids of these cycles, for the tests of thrust)
    features = ["AirportHeliport", "DesignatedPoint", "Navaid", "Route"]
    features.append("RouteSegment")
    if not all(
        (Path(cycles[c]) / f"{f}.BASELINE.zip").exists()
        for c in ["2202", "2404"]
        for f in features
    ):
        pytest.skip(
            "The whole AIXM data sets of AIRAC 2202 and 2404 are needed"
        )
    resolver = Resolver(providers=[])
    for cycle in ["2202", "2404"]:
        resolver.eurocontrol(aixm=cycles[cycle], airac=cycle)

    def point_types(when: None | str) -> list[str]:
        result = resolver.resolve(navaid="AGN", when=when)
        # the candidates of the cycle in effect only
        return [
            c.payload["point_type"]
            for c in (result.selected, *result.alternatives)
            if c is not None
        ]

    # the VOR-DME of Agen is a DME since the cycle 2404
    assert point_types("2022-03-01") == ["VOR_DME"]
    assert point_types("2024-05-01") == ["DME"]
    # without a date, the most recent cycle
    assert point_types(None) == ["DME"]
    # before the first cycle, the earliest one
    assert point_types("2020-01-01") == ["VOR_DME"]


def test_eurocontrol_all_cycles_of_a_folder() -> None:
    entry = configured("eurocontrol.aixm")
    if entry.root is None or len(entry.all()) < 2:
        pytest.skip("A folder of several AIRAC cycles is needed")
    # all the cycles of the folder are added (none is read yet)
    resolver = Resolver(providers=[]).eurocontrol(aixm=entry.root)
    added = sorted(
        str(s.airac) for s in resolver.sources if s.label == "eurocontrol_aixm"
    )
    in_folder = sorted(
        c
        for c, path in entry.all().items()
        if Path(path).parent == Path(entry.root)
    )
    assert added == in_folder
    # without a date, the providers of the most recent one
    names = {
        p.name
        for p in resolver._in_effect(None)
        if p.source == "eurocontrol_aixm"
    }
    assert names and all(name.endswith(f"AIRAC_{added[-1]}") for name in names)


def test_nasr_cycle_in_effect() -> None:
    entry = configured("faa.nasr")
    if entry.root is None:
        pytest.skip("No root folder for NASR")
    files = sorted(Path(entry.root).expanduser().glob("28DaySubscription_*"))
    if len(files) < 2:
        pytest.skip("Two NASR subscription files are needed")
    resolver = Resolver(providers=[]).faa(nasr=entry.root)
    frame = resolver.sources_frame().query("label == 'faa_nasr'")
    assert sorted(frame.path) == [f.as_posix() for f in files]

    def archive(when: None | str) -> str:
        moment = None if when is None else utc(when)
        (name,) = {
            p.name.split(":")[-1]
            for p in resolver._in_effect(moment)
            if p.source == "faa_nasr"
        }
        return Path(name).name

    first, last = (str(e) for e in sorted(frame.effective)[:: len(frame) - 1])
    assert archive(None) == files[-1].name
    assert archive(first) == files[0].name
    assert archive(last) == files[-1].name

    # with a date, the file in effect
    single = Resolver(providers=[]).faa(nasr=entry.root, when=first)
    (path,) = single.sources_frame().query("label == 'faa_nasr'").path
    assert Path(path).name == files[0].name


def test_aiploader_editions_in_effect() -> None:
    entry = configured("aiploader")
    if entry.root is None:
        pytest.skip("No root folder for aiploader")
    root = Path(entry.root).expanduser()
    countries = {
        country.name: sorted(p.name[:10] for p in country.glob("*.tar.zst"))
        for country in root.glob("*/*")
        if country.is_dir()
    }
    several = {c: d for c, d in countries.items() if len(d) >= 2}
    if not several:
        pytest.skip("A country with two editions is needed")
    country, editions = next(iter(sorted(several.items())))
    label = f"aiploader_{country}"

    resolver = Resolver(providers=[]).aiploader(root)
    frame = resolver.sources_frame().query("label == @label")
    assert sorted(frame.effective) == editions

    def edition(when: None | str) -> set[str]:
        moment = None if when is None else utc(when)
        return {
            p.name.split(":")[-1]
            for p in resolver._in_effect(moment)
            if p.source == label
        }

    assert edition(None) == {editions[-1]}
    assert edition(editions[0]) == {editions[0]}
    assert edition(editions[-1]) == {editions[-1]}


def test_nasr_files_and_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The NASR files of a folder: the one of the cycle asked for, downloaded
    into the folder when it is not there (mocked here); without any cycle
    asked for, all of them; a path without data is an error."""
    import thrust.airac

    from traffic.data.resolver.providers.faa import nasr_in_effect

    downloads: list[tuple[str, str]] = []
    failing: set[str] = {"2413"}  # a cycle no longer published

    def download_nasr(folder: str, airac: str) -> str:
        downloads.append((Path(folder).name, airac))
        if airac in failing:
            raise RuntimeError(f"HTTP 404 for AIRAC {airac}")
        effective = thrust.airac.effective_date_from_airac_code(airac)
        target = Path(folder) / f"28DaySubscription_Effective_{effective}.zip"
        target.write_bytes(b"")
        return target.as_posix()

    # thrust's download_nasr(folder, airac), whether its bindings have it
    monkeypatch.setattr(
        thrust.airac, "download_nasr", download_nasr, raising=False
    )

    for day in ["2026-11-26", "2026-12-24"]:
        (tmp_path / f"28DaySubscription_Effective_{day}.zip").write_bytes(b"")
    (tmp_path / "notes.zip").write_bytes(b"")

    def added(folder: Path = tmp_path, **kwargs: Any) -> list[str]:
        frame = Resolver(providers=[]).faa(nasr=folder, **kwargs)
        paths = frame.sources_frame().query("label == 'faa_nasr'").path
        return [Path(p).name[-14:-4] for p in paths]

    # the files there: nothing is downloaded
    assert added() == ["2026-11-26", "2026-12-24"]
    assert added(when="2026-12-01") == ["2026-11-26"]
    assert added(when="2027-01-01") == ["2026-12-24"]
    assert added(airac="2613") == ["2026-12-24"]
    assert downloads == []

    # a cycle missing in the folder: downloaded there
    assert added(airac="2701") == ["2027-01-21"]
    assert added(when="2027-02-20") == ["2027-02-18"]
    assert downloads == [(tmp_path.name, "2701"), (tmp_path.name, "2702")]
    # then found in the folder
    assert added(airac="2701") == ["2027-01-21"]
    assert len(downloads) == 2

    # not downloadable: the file in effect, else the earliest one
    assert added(when="2025-01-01") == ["2026-11-26"]
    assert downloads[-1] == (tmp_path.name, "2413")
    assert nasr_in_effect(tmp_path, utc("2025-01-01"))[1] is False

    # a missing file of the official name: its cycle, into its folder
    other = tmp_path / "other"
    assert added(other / "28DaySubscription_Effective_2026-11-26.zip") == [
        "2026-11-26"
    ]
    assert downloads[-1] == ("other", "2612")
    # an empty (or missing) folder: the current cycle
    assert len(added(tmp_path / "empty")) == 1
    assert downloads[-1][0] == "empty"

    # not downloadable, and nothing in the folder
    failing.add("2702")
    with pytest.raises(FileNotFoundError):
        Resolver(providers=[]).faa(nasr=tmp_path / "void", airac="2702")
    # not the name of a NASR file
    with pytest.raises(FileNotFoundError):
        Resolver(providers=[]).faa(nasr=tmp_path / "missing.zip")
    assert not any(p.suffix == ".part" for p in tmp_path.iterdir())


def test_download_faa_arcgis(tmp_path: Path, monkeypatch: Any) -> None:
    """The layers written as they come, compressed with Zstandard from
    Python 3.14 (the uncompressed file of a layer then removed), and read
    back by thrust."""
    import json
    import sys

    from traffic.data.resolver.providers import faa

    layer = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"IDENT": "BOSOX", "TYPE_CODE": "RPT"},
                "geometry": {"type": "Point", "coordinates": [-71.0, 42.3]},
            }
        ],
    }

    class Response:
        content = json.dumps(layer).encode()

        def raise_for_status(self) -> None:
            pass

    monkeypatch.setattr(faa.client, "get", lambda url: Response())
    (tmp_path / "faa_airports.json").write_text("{}")
    written = faa.download_faa_arcgis(tmp_path)
    assert len(written) == len(faa.ARCGIS_DATASETS)
    if sys.version_info >= (3, 14):
        from compression import zstd

        assert all(p.suffix == ".zst" for p in written)
        assert not (tmp_path / "faa_airports.json").exists()
        content = zstd.decompress(written[0].read_bytes())
    else:
        assert all(p.suffix == ".json" for p in written)
        content = written[0].read_bytes()
    assert json.loads(content) == layer
    assert not list(tmp_path.glob("*.part"))

    from thrust.navpoints import FaaArcgisNavpointsSource

    source = FaaArcgisNavpointsSource(tmp_path.as_posix())
    assert [p.code for p in source.resolve_point("BOSOX", "fix")] == ["BOSOX"]
