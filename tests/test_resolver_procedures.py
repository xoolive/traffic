"""The SIDs and STARs: ``resolver.resolve(sid=...)``, the runway variants in
``parse_route()``; with the data of $AIRAC_DATA (skipped without them), and
with providers of examples."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from traffic.data.resolver import Resolver
from traffic.data.resolver.core import _endpoint
from traffic.data.resolver.models import ResolutionCandidate
from traffic.data.resolver.procedure import AmbiguousProcedureError, Procedure


class _Text:
    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return self.text


def _leg(sequence: int, fix: None | str, **kwargs: Any) -> Any:
    attributes = dict(
        sequence=sequence,
        path_terminator="TF",
        fix=fix,
        fix_kind="fix",
        latitude=None if fix is None else 39.0 + sequence / 10,
        longitude=None if fix is None else 117.0 + sequence / 10,
        altitude=None,
        speed=None,
        course=None,
        turn=None,
        fly_over=False,
        navigation=None,
        distance=None,
        center=None,
        radius=None,
        time=None,
        remarks=None,
    )
    attributes.update(kwargs)
    leg = SimpleNamespace(**attributes)
    leg.to_dict = lambda: attributes
    return leg


def _record(airport: str, runways: list[str], source: str) -> Any:
    legs = [
        _leg(1, None, path_terminator="CA", altitude=_Text("130 m")),
        _leg(
            2, "TJ896", path_terminator="DF", speed=_Text("≤ 230 kt"), turn="R"
        ),
        _leg(3, "BOTPU", altitude=_Text("4800 m")),
    ]
    label = f"BOTPU3T (SID {airport} RWY {'/'.join(runways)})"
    return SimpleNamespace(
        kind="SID",
        designator="BOTPU3T",
        database_designator=None,
        airport=airport,
        runways=runways,
        transition=None,
        source=source,
        legs=legs,
        label=lambda: label,
    )


class _Provider:
    """The procedures of an example, filtered as thrust does."""

    procedures = True
    kinds = ("sid", "star")

    def __init__(self, source: str, records: list[Any], priority: int) -> None:
        self.source = source
        self.name = f"{source}_procedures"
        self.priority = priority
        self.records = records

    def resolve(self, code: str, **kwargs: Any) -> list[ResolutionCandidate]:
        return []

    def resolve_procedure(
        self,
        designator: str,
        *,
        kind: None | str = None,
        airport: None | str = None,
        runway: None | str = None,
        transition: None | str = None,
    ) -> list[ResolutionCandidate]:
        from traffic.data.resolver.providers.procedures import (
            procedure_candidate,
        )

        return [
            procedure_candidate(r, self.source)
            for r in self.records
            if r.designator == designator.upper()
            and (kind is None or r.kind == kind.upper())
            and (airport is None or r.airport == airport)
            and (runway is None or not r.runways or runway in r.runways)
        ]


@pytest.fixture
def example() -> Resolver:
    return Resolver(
        providers=[
            _Provider(
                "national",
                [_record("ZBTJ", ["34L"], "n"), _record("ZBTJ", ["34R"], "n")],
                100,
            ),
            # the same procedure, without runway, from another source
            _Provider("other", [_record("ZBTJ", [], "o")], 90),
        ]
    )


def test_ambiguous_procedure(example: Resolver) -> None:
    with pytest.raises(AmbiguousProcedureError, match="runway=34R") as info:
        example.resolve(sid="BOTPU3T")
    assert isinstance(info.value, ValueError)
    assert len(info.value.candidates) == 2
    assert "airport=..." in str(info.value)


def test_procedure_of_a_runway(example: Resolver) -> None:
    result = example.resolve(sid="botpu3t", airport="ZBTJ", runway="34L")
    assert result.selected is not None
    assert result.selected.source == "national"
    assert result.kind == "sid"
    procedure = result.procedure
    assert isinstance(procedure, Procedure)
    assert procedure.runways == ["34L"]
    data = procedure.data
    assert data["altitude"].tolist()[0] == "130 m"
    assert "speed" in data.columns and "remarks" not in data.columns
    first, last = procedure.points
    assert first.name == "TJ896" and "turn right" in first.constraints()
    assert "4800 m" in repr(last)
    frame = result.to_frame()
    assert "record" not in frame.columns
    assert frame["legs"].tolist() == [3]
    # not a procedure
    assert example.resolve(star="BOTPU3T").selected is None


def test_endpoints() -> None:
    assert _endpoint(None) == (None, None)
    assert _endpoint("ZBTJ") == ("ZBTJ", None)
    assert _endpoint({"airport": "ZBTJ", "runway": "34L"}) == ("ZBTJ", "34L")
    with pytest.raises(ValueError, match="rwy"):
        wrong: Any = {"airport": "ZBTJ", "rwy": "34L"}
        _endpoint(wrong)


@pytest.fixture
def china(airac_data: Any) -> Resolver:
    airac_data("aiploader/asia/china/2026-12-23.tar.zst")
    root = airac_data("aiploader")
    return Resolver(providers=[]).aiploader(root, when="2026-12-24")


def test_botpu3t_of_tianjin(china: Resolver) -> None:
    with pytest.raises(AmbiguousProcedureError, match="34L") as info:
        china.resolve(sid="BOTPU3T")
    assert {c.payload["runways"] for c in info.value.candidates} == {
        "34L",
        "34R",
    }
    result = china.resolve(sid="BOTPU3T", airport="ZBTJ", runway="34L")
    procedure = result.procedure
    # the designator of the navigation databases, by the rule of ARINC 424
    assert procedure.label == "BOTPU3T/BOTP3T (SID ZBTJ RWY 34L)"
    assert procedure.database_designator == "BOTP3T"
    data = procedure.data
    assert data["path_terminator"].tolist()[:2] == ["CA", "DF"]
    assert data["altitude"].tolist()[0] == "130 m"
    assert data["speed"].tolist()[0] == "≤ 205 kt"
    assert procedure.points[-1].name == "BOTPU"
    assert procedure.points[-1].altitude_constraint == "4800 m"


def test_parse_route_with_a_runway(china: Resolver) -> None:
    route = china.parse_route(
        "BOTPU3T BOTPU",
        when="2026-12-24",
        origin={"airport": "ZBTJ", "runway": "34L"},
    )
    data = route.data
    assert data["start"].tolist()[:2] == ["ZBTJ", "TJ896"]
    assert set(data["name"]) == {"BOTPU3T"}


def test_short_and_long_names_of_beijing(china: Resolver) -> None:
    # IDKEX FIVE Y: IDKEX5Y as published, IDKE5Y in the databases
    with pytest.raises(AmbiguousProcedureError, match="IDKEX5Y/IDKE5Y") as info:
        china.resolve(sid="IDKE5Y")
    assert {c.code for c in info.value.candidates} == {"IDKEX5Y"}
    long = china.resolve(sid="IDKEX5Y", airport="ZBAA", runway="36L")
    short = china.resolve(sid="IDKE5Y", airport="ZBAA", runway="36L")
    assert long.procedure.data.equals(short.procedure.data)
    assert short.procedure.database_designator == "IDKE5Y"
    for name in ["IDKE5Y", "IDKEX5Y"]:
        route = china.parse_route(
            f"{name} IDKEX",
            when="2026-12-24",
            origin={"airport": "ZBAA", "runway": "36L"},
        )
        assert route.data["end"].tolist()[-1] == "IDKEX", name


@pytest.fixture
def japan(airac_data: Any) -> Resolver:
    airac_data("aiploader/asia/japan/2026-12-24.tar.zst")
    root = airac_data("aiploader")
    return Resolver(providers=[]).aiploader(root, when="2026-12-24")


def test_oshima_of_tokyo(japan: Resolver) -> None:
    # OSHIMA 1A ARRIVAL: OSHIMA1A as published, XAC1A (the VORTAC of
    # OSHIMA) in the databases and in the flight plans
    long = japan.resolve(star="OSHIMA1A").procedure
    short = japan.resolve(star="XAC1A").procedure
    assert long.label == short.label == "OSHIMA1A/XAC1A (STAR RJTT RWY 34R/34L)"
    assert short.points[0].name == "XAC"
    ends = set()
    for name in ["XAC1A", "OSHIMA1A"]:
        route = japan.parse_route(
            f"Y56 XAC {name}", when="2026-12-24", destination="RJTT"
        )
        data = route.data
        assert name in set(data["name"]), name
        ends.add(tuple(data["end"]))
    assert len(ends) == 1


def test_sid_of_eurocontrol(airac_data: Any) -> None:
    path = airac_data("eurocontrol_aixm/AIRAC_2508")
    resolver = Resolver(providers=[]).eurocontrol(aixm=path)
    # no runway in the data: OPALE6A for any runway (AIRAC 2508)
    result = resolver.resolve(sid="OPALE6A", runway="27L")
    procedure = result.procedure
    assert procedure.airport == "LFPG" and procedure.runways == []
    assert [p.name for p in procedure.points] == [
        "LFPG",
        "PG270",
        "PG276",
        "BOV",
        "OPALE",
    ]
    # FL115 to FL240
    assert procedure.points[-1].altitude_constraint == "FL115\u2013FL240"
    with pytest.raises(AmbiguousProcedureError, match="LFPV"):
        resolver.resolve(sid="OPALE2A")
    assert resolver.resolve(sid="OPALE2A", airport="LFPN").selected


def test_sid_of_nasr(airac_data: Any) -> None:
    files = sorted(airac_data("faa_nasr").glob("28DaySubscription_*.zip"))
    if not files:
        pytest.skip("No NASR subscription file in $AIRAC_DATA/faa_nasr")
    resolver = Resolver(providers=[]).faa(nasr=files[-1])
    with pytest.raises(AmbiguousProcedureError, match="runway=27"):
        resolver.resolve(sid="LBSTA8")
    procedure = resolver.resolve(sid="LBSTA8", runway="09").procedure
    assert [p.name for p in procedure.points] == [
        "CLAWW",
        "CLMPP",
        "SHAUN",
        "LBSTA",
    ]
    joined = resolver.resolve(
        sid="ACONY3", airport="TJSJ", runway="08", transition="SAPPO"
    ).procedure
    assert [p.name for p in joined.points] == ["ACONY", "PALDE", "SAPPO"]


def test_star_of_cifp(airac_data: Any) -> None:
    resolver = Resolver(providers=[]).faa(cifp=airac_data("faa_cifp"))
    result = resolver.resolve(
        star="ANJLL4",
        airport="KLAX",
        runway="25L",
        transition="CGNEY",
        when="2026-12-01",
    )
    assert result.selected.source == "faa_cifp"
    assert result.selected.airac == "2612"
    points = result.procedure.points
    assert points[0].name == "CGNEY"
    glesn = next(p for p in points if p.name == "GLESN")
    assert glesn.altitude_constraint == "FL240\u2013FL300"


def test_cifp_before_nasr(airac_data: Any) -> None:
    files = sorted(airac_data("faa_nasr").glob("28DaySubscription_*.zip"))
    if not files:
        pytest.skip("No NASR subscription file in $AIRAC_DATA/faa_nasr")
    resolver = (
        Resolver(providers=[])
        .faa(nasr=files[-1])
        .faa(cifp=airac_data("faa_cifp"))
    )
    # the same SID in both sources: the CIFP first, not ambiguous
    result = resolver.resolve(sid="LBSTA8", airport="KBOS", runway="09")
    assert result.selected.source == "faa_cifp"
    assert result.procedure.points[0].name == "CLAWW"


def test_sid_of_xplane(airac_data: Any) -> None:
    path = airac_data("xplane/xplane11_native_1901.zip")
    resolver = Resolver(providers=[]).xplane(path)
    result = resolver.resolve(sid="AFRI5A", airport="LFBO", runway="14R")
    assert result.selected.source == "xplane"
    assert result.procedure.points[-1].name == "AFRIC"
    # without airport: from the index of the files of X-Plane
    short = resolver.resolve(sid="AFRI5A", runway="14R")
    assert short.procedure.label == result.procedure.label
    # in the routes, by both names
    for name in ["AFRI5A", "AFRIC5A"]:
        route = resolver.parse_route(
            f"{name} AFRIC", origin={"airport": "LFBO", "runway": "14R"}
        )
        data = route.data
        assert data["start"].tolist()[0] == "LFBO", name
        assert data["end"].tolist()[-1] == "AFRIC", name
        assert name in set(data["name"]), name


def test_approach_of_cifp(airac_data: Any) -> None:
    resolver = Resolver(providers=[]).faa(cifp=airac_data("faa_cifp"))
    with pytest.raises(AmbiguousProcedureError, match="KPHX"):
        resolver.resolve(approach="I25L", when="2026-12-01")
    procedure = resolver.resolve(
        approach="I25L", airport="KLAX", transition="SEAVU", when="2026-12-01"
    ).procedure
    assert procedure.label == "I25L (APPROACH KLAX RWY 25L transition SEAVU)"
    data = procedure.data
    assert data["fix"].tolist()[0] == "SEAVU"
    missed = data.query("missed == True")["fix"].dropna().tolist()
    assert missed == ["CATLY", "CATLY"]


def test_route_of_cifp(airac_data: Any) -> None:
    resolver = Resolver(providers=[]).faa(cifp=airac_data("faa_cifp"))
    route = resolver.parse_route(
        "GARDY4 LAS DCT MERIT ROBUC3",
        when="2026-12-01",
        origin={"airport": "KLAX", "runway": "25R"},
        destination={"airport": "KBOS", "runway": "04R"},
    )
    data = route.data
    assert data["start"].tolist()[0] == "KLAX"
    assert {"GARDY4", "ROBUC3"} <= set(data["name"])
    assert data["end"].tolist()[-1] == "KBOS"
    # the transitions: LAS of GARDY4, MERIT of ROBUC3 (no gap to ROBUC)
    ends = data["end"].tolist()
    assert ends[ends.index("GARDY") + 1 : ends.index("LAS") + 1] == [
        "NNAVY",
        "BLAZN",
        "LAS",
    ]
    assert ends[ends.index("MERIT") + 1 : ends.index("ROBUC") + 1] == [
        "RUIZE",
        "AWLIN",
        "BANKI",
        "ROBUC",
    ]
    assert data["start"].tolist()[1:] == ends[:-1]
