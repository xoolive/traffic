"""The cycle used by each query (``when=``), on the AIRAC data of the
configuration file: each test is skipped when the cycles it needs are not
there, and nothing is downloaded (``nasr_policy="latest_cached_only"``)."""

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


@pytest.fixture
def no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    from traffic.data.resolver.providers import faa

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no download in these tests")

    monkeypatch.setattr(faa, "_download_nasr_zip", refuse)
    monkeypatch.setattr(faa, "_download_exact_nasr_zip", refuse)


def test_eurocontrol_cycle_in_effect() -> None:
    cycles = configured("eurocontrol.aixm").all()
    if not {"2202", "2404"} <= set(cycles):
        pytest.skip("AIRAC 2202 and 2404 of EUROCONTROL are needed")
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


def test_nasr_cycle_in_effect(no_download: None) -> None:
    entry = configured("faa.nasr")
    if entry.root is None:
        pytest.skip("No root folder for NASR")
    files = sorted(Path(entry.root).expanduser().glob("28DaySubscription_*"))
    if len(files) < 2:
        pytest.skip("Two NASR subscription files are needed")
    resolver = Resolver(providers=[]).faa(
        nasr=entry.root, nasr_policy="latest_cached_only"
    )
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

    # with a date, the file in effect, without download
    single = Resolver(providers=[]).faa(
        nasr=entry.root, when=first, nasr_policy="latest_cached_only"
    )
    (path,) = single.sources_frame().query("label == 'faa_nasr'").path
    assert Path(path).name == files[0].name


def test_aiploader_editions_in_effect() -> None:
    entry = configured("aiploader")
    if entry.root is None:
        pytest.skip("No root folder for aiploader")
    root = Path(entry.root).expanduser()
    countries = {
        country.name: sorted(p.name[:10] for p in country.glob("*.tar.zst"))
        for country in root.iterdir()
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
