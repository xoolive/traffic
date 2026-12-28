"""AIXM data from any source in the resolver: archives laid out as the AIP
data set of China, merged with other data sets to resolve routes."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pytest

import pandas as pd
from traffic.data.resolver import Resolver

pytest.importorskip("thrust")

HEADER = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    "<message:AIXMBasicMessage"
    ' xmlns:message="http://www.aixm.aero/schema/5.1.1/message"'
    ' xmlns:aixm="http://www.aixm.aero/schema/5.1.1"'
    ' xmlns:gml="http://www.opengis.net/gml/3.2"'
    ' xmlns:xlink="http://www.w3.org/1999/xlink" gml:id="m">'
)


def message(*members: str) -> str:
    content = "".join(
        f"<message:hasMember>{m}</message:hasMember>" for m in members
    )
    return f"{HEADER}{content}</message:AIXMBasicMessage>"


def feature(kind: str, uuid: str, content: str) -> str:
    return (
        f'<aixm:{kind} gml:id="uuid.{uuid}">'
        f'<gml:identifier codeSpace="urn:uuid:">{uuid}</gml:identifier>'
        f'<aixm:timeSlice><aixm:{kind}TimeSlice gml:id="ts.{uuid}">'
        "<aixm:interpretation>BASELINE</aixm:interpretation>"
        f"{content}</aixm:{kind}TimeSlice></aixm:timeSlice></aixm:{kind}>"
    )


def point(uuid: str, name: str, lat: float, lon: float) -> str:
    return feature(
        "DesignatedPoint",
        uuid,
        f"<aixm:designator>{name}</aixm:designator>"
        f"<aixm:name>{name}</aixm:name><aixm:type>ICAO</aixm:type>"
        f'<aixm:location><aixm:Point gml:id="p.{uuid}">'
        f"<gml:pos>{lat} {lon}</gml:pos></aixm:Point></aixm:location>",
    )


def route(uuid: str, letter: str, number: str) -> str:
    return feature(
        "Route",
        uuid,
        f"<aixm:designatorSecondLetter>{letter}</aixm:designatorSecondLetter>"
        f"<aixm:designatorNumber>{number}</aixm:designatorNumber>",
    )


def segment(uuid: str, route: str, start: str, end: str) -> str:
    def end_point(tag: str, ref: str) -> str:
        return (
            f'<aixm:{tag}><aixm:EnRouteSegmentPoint gml:id="{tag}.{uuid}">'
            "<aixm:pointChoice_fixDesignatedPoint"
            f' xlink:href="urn:uuid:{ref}"/>'
            f"</aixm:EnRouteSegmentPoint></aixm:{tag}>"
        )

    return feature(
        "RouteSegment",
        uuid,
        end_point("start", start)
        + f'<aixm:routeFormed xlink:href="urn:uuid:{route}"/>'
        + end_point("end", end),
    )


AIRPORT = feature(
    "AirportHeliport",
    "ad1",
    "<aixm:designator>ZZZZ</aixm:designator>"
    "<aixm:name>TEST</aixm:name>"
    "<aixm:locationIndicatorICAO>ZZZZ</aixm:locationIndicatorICAO>"
    "<aixm:type>AD</aixm:type>"
    '<aixm:ARP><aixm:ElevatedPoint gml:id="e.ad1">'
    "<gml:pos>31.0 121.0</gml:pos></aixm:ElevatedPoint></aixm:ARP>",
)

# airway A999 from AAAAA to CCCCC
CHINA = {
    "DesignatedPoint": message(
        point("pa", "AAAAA", 30.0, 110.0),
        point("pb", "BBBBB", 30.0, 111.0),
        point("pc", "CCCCC", 30.0, 112.0),
    ),
    "Route": message(route("r1", "A", "999")),
    "RouteSegment": message(
        segment("s2", "r1", "pb", "pc"), segment("s1", "r1", "pa", "pb")
    ),
    "AirportHeliport": message(AIRPORT),
    "Navaid": message(),
}

# another data set: airway B111 from EEEEE to AAAAA, published there with
# its own identifier, 100 m away
OTHER = {
    "DesignatedPoint": message(
        point("qe", "EEEEE", 30.0, 108.0),
        point("qa", "AAAAA", 30.0009, 110.0),
    ),
    "Route": message(route("r2", "B", "111")),
    "RouteSegment": message(segment("t1", "r2", "qe", "qa")),
    "AirportHeliport": message(),
    "Navaid": message(),
    "Airspace": message(),
}


def write_archive(path: Path, documents: dict[str, str]) -> Path:
    eff = path.name.split("_EFF")[1][:12]
    with zipfile.ZipFile(path, "w") as archive:
        for kind, xml in documents.items():
            name = f"Baseline/CN_AIP-DS_{kind}_BASELINE_EFF{eff}_AIRAC_V0.xml"
            archive.writestr(name, xml)
    return path


def write_eurocontrol(path: Path, documents: dict[str, str]) -> Path:
    path.mkdir()
    for kind, xml in documents.items():
        with zipfile.ZipFile(path / f"{kind}.BASELINE.zip", "w") as archive:
            archive.writestr(f"{kind}.BASELINE", xml)
    return path


def test_china_archive_in_resolver(tmp_path: Path) -> None:
    archive = write_archive(
        tmp_path / "CN_AIP-DS_EFF202611251600_AIRAC2612_V0.zip", CHINA
    )
    resolver = Resolver().eaipchina(archive)

    source = resolver.sources[-1]
    assert (source.family, source.label) == ("aixm", "aixm_china")
    assert source.airac == "2612"

    result = resolver.resolve(fix="BBBBB")
    assert result.selected is not None
    assert result.selected.source == "aixm_china"

    segments = resolver.parse_route("AAAAA A999 CCCCC").data
    assert segments["name"].tolist() == ["A999", "A999"]


def test_archive_selected_by_date(tmp_path: Path) -> None:
    write_archive(
        tmp_path / "CN_AIP-DS_EFF202610281600_AIRAC2611_V0.zip", CHINA
    )
    write_archive(
        tmp_path / "CN_AIP-DS_EFF202611251600_AIRAC2612_V0.zip",
        {
            **CHINA,
            "DesignatedPoint": message(
                point("pa", "AAAAA", 30.0, 110.0),
                point("pc", "CCCCC", 30.0, 112.0),
            ),
        },
    )
    # in effect on 1 November 2026: AIRAC 2611, which has BBBBB
    resolver = Resolver().eaipchina(tmp_path, when="2026-11-01")
    assert resolver.sources[-1].airac == "2611"
    assert resolver.resolve(fix="BBBBB").selected is not None
    # the latest one without a date
    assert Resolver().eaipchina(tmp_path).sources[-1].airac == "2612"
    # before them all, the earliest one
    before = Resolver().eaipchina(tmp_path, when="2025-07-26")
    assert before.sources[-1].airac == "2611"


def test_eurocontrol_cycle_selected_by_date(tmp_path: Path) -> None:
    for cycle in ["2611", "2612"]:
        write_eurocontrol(tmp_path / f"AIRAC_{cycle}", OTHER)
    resolver = Resolver().eurocontrol(aixm=tmp_path, when="2026-11-01")
    source = resolver.sources[-1]
    assert source.airac == "2611"
    assert source.path == (tmp_path / "AIRAC_2611").as_posix()
    # the latest one without a date; the cycle of a single folder
    assert Resolver().eurocontrol(aixm=tmp_path).sources[-1].airac == "2612"
    single = Resolver().eurocontrol(aixm=tmp_path / "AIRAC_2611")
    assert single.sources[-1].airac == "2611"
    # a cycle missing: the latest one before it, else the earliest one
    later = Resolver().eurocontrol(aixm=tmp_path, when="2027-06-01")
    assert later.sources[-1].airac == "2612"
    earlier = Resolver().eurocontrol(aixm=tmp_path, airac="2501")
    assert earlier.sources[-1].airac == "2611"


def test_routes_across_merged_data_sets(tmp_path: Path) -> None:
    other = write_eurocontrol(tmp_path / "AIRAC_2612", OTHER)
    archive = write_archive(
        tmp_path / "CN_AIP-DS_EFF202611251600_AIRAC2612_V0.zip", CHINA
    )
    resolver = Resolver().eurocontrol(aixm=other).eaipchina(archive)

    segments = resolver.parse_route("EEEEE B111 AAAAA A999 CCCCC").data
    assert segments["name"].tolist() == ["B111", "A999", "A999"]
    assert segments["end"].tolist() == ["AAAAA", "BBBBB", "CCCCC"]


def test_airac_sections_of_the_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import configparser

    import traffic
    from traffic.data.resolver.airac import read_config

    aixm = tmp_path / "eurocontrol_aixm"
    aixm.mkdir()
    for cycle in ["2611", "2612"]:
        write_eurocontrol(aixm / f"AIRAC_{cycle}", OTHER)
    elsewhere = write_eurocontrol(tmp_path / "AIRAC_2613", OTHER)
    china = tmp_path / "eaipchina"
    china.mkdir()
    write_archive(china / "CN_AIP-DS_EFF202611251600_AIRAC2612_V0.zip", CHINA)

    config = configparser.ConfigParser()
    config.read_string(f"""
[airac.eurocontrol.aixm]
root = {aixm}

[[airac.eurocontrol.aixm]]
2613 = {elsewhere}

[airac.eaipchina]
root = {china}
""")
    entries = read_config(config)
    assert set(entries["eurocontrol.aixm"].all()) == {"2611", "2612", "2613"}

    monkeypatch.setattr(traffic, "config", config)
    # all the cycles are added
    resolver = Resolver().from_config()
    cycles = [
        str(s.airac) for s in resolver.sources if s.label == "eurocontrol_aixm"
    ]
    assert sorted(cycles) == ["2611", "2612", "2613"]
    assert [s.airac for s in resolver.sources if s.label == "aixm_china"] == [
        "2612"
    ]

    def in_effect(when: None | str) -> set[str]:
        moment = None
        if when is not None:
            moment = pd.Timestamp(when, tz="UTC")
            assert isinstance(moment, pd.Timestamp)
        return {
            p.name.split(":", 1)[-1]  # C:/... on Windows
            for p in resolver._in_effect(moment)
            if p.source in ("eurocontrol_aixm", "aixm_china")
        }

    # the cycle in effect at the date; without a date, the most recent one
    assert in_effect("2026-11-01") == {
        (aixm / "AIRAC_2611").as_posix(),
        (china / "CN_AIP-DS_EFF202611251600_AIRAC2612_V0.zip").as_posix(),
    }
    assert elsewhere.as_posix() in in_effect(None)
    # a route on both
    segments = resolver.parse_route(
        "EEEEE B111 AAAAA A999 CCCCC", when="2026-11-01"
    ).data
    assert segments["name"].tolist() == ["B111", "A999", "A999"]


def test_china_data_set(airac_data: Any) -> None:
    """The AIP data set of China (AIRAC 2613) in ``$AIRAC_DATA/eaipchina``."""
    archive = airac_data("eaipchina/CN_AIP-DS_EFF202612231600_AIRAC2613_V0.zip")
    resolver = Resolver(providers=[]).eaipchina(archive)
    assert [s.airac for s in resolver.sources] == ["2613"]

    tianjin = resolver.resolve(airport="ZBTJ").selected
    assert tianjin is not None and tianjin.source == "aixm_china"
    assert tianjin.payload["name"] == "BINHAI"
    assert tianjin.payload["latitude"] == pytest.approx(39.1233, abs=1e-3)
    assert tianjin.payload["longitude"] == pytest.approx(117.345, abs=1e-3)

    elkal = resolver.resolve(fix="ELKAL").selected
    assert elkal is not None
    assert elkal.payload["latitude"] == pytest.approx(26.0967, abs=1e-3)

    airway = resolver.resolve(airway="A461").selected
    assert airway is not None and airway.kind == "airway"


def test_aixm_of_states(airac_data: Any) -> None:
    """The AIXM data sets of states in ``$AIRAC_DATA/open_aixm``
    (``<country>/AIRAC_2613/``): one source per country."""
    root = airac_data("open_aixm")
    resolver = Resolver(providers=[]).aixm(root)
    labels = set(resolver.sources_frame()["label"])
    assert {"aixm_uk", "aixm_germany"} <= labels

    heathrow = resolver.resolve(airport="EGLL").selected
    assert heathrow is not None and heathrow.source == "aixm_uk"
    assert heathrow.payload["name"] == "LONDON HEATHROW"
    frankfurt = resolver.resolve(airport="EDDF").selected
    assert frankfurt is not None and frankfurt.source == "aixm_germany"

    big = resolver.resolve(navaid="BIG").selected
    assert big is not None and big.source == "aixm_uk"
    l9 = resolver.resolve(airway="L9").selected
    assert l9 is not None and l9.kind == "airway"
    if "aixm_georgia" in labels:
        fir = resolver.resolve(airspace="UGGG").selected
        assert fir is not None and fir.source == "aixm_georgia"

    # a route across the data set of the United Kingdom
    segments = resolver.parse_route("DVR L9 KONAN", origin="EGLL")
    names = [s["start"]["name"] for s in segments] + [
        segments[-1]["end"]["name"]
    ]
    assert names == ["EGLL", "DVR", "KONAN"]

    # the cycle in effect at a date
    cycles = Resolver(providers=[]).aixm(root, when="2027-01-10")
    assert set(cycles.sources_frame()["label"]) == labels


def test_aixm_china_and_france(airac_data: Any) -> None:
    """A folder of the data sets of China and France, ``other_aixm/``: each
    country read in its format."""
    root = airac_data("other_aixm")
    resolver = Resolver(providers=[]).aixm(root, when="2026-12-28")
    labels = set(resolver.sources_frame()["label"])
    assert {"aixm_china", "aixm_france"} <= labels
    tianjin = resolver.resolve(airport="ZBTJ").selected
    assert tianjin is not None and tianjin.source == "aixm_china"
    blagnac = resolver.resolve(airport="LFBO").selected
    assert blagnac is not None and blagnac.source == "aixm_france"
