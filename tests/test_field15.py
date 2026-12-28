"""Tests for field15 route parsing and resolver integration.

Tests that require external AIXM data are guarded by ``@pytest.mark.slow``
and skip unless ``$AIRAC_DATA/eurocontrol_aixm/AIRAC_2508`` exists.

Unit tests (the bulk of this file) exercise the Python bindings directly via
``thrust.field15.parse`` and the resolver plumbing without
requiring any on-disk navigation database.
"""

from __future__ import annotations

import pytest

#: the EUROCONTROL cycle tested, in $AIRAC_DATA
AIXM_CYCLE = "eurocontrol_aixm/AIRAC_2508"

# ---------------------------------------------------------------------------
# Thrust field15 Python binding tests (pure parser — no DB needed)
# ---------------------------------------------------------------------------


def _parse(route: str) -> list:
    """The tokens of a field 15 (``thrust.field15.parse``): strings for the
    connectors (``DCT``), dicts for the others (``{"waypoint": ...}``)."""
    field15 = pytest.importorskip("thrust.field15")
    return field15.parse(route)


def test_parse_direct_route_returns_tokens():
    """A simple DCT route tokenises to aerodromes, DCT and waypoints."""
    assert _parse("LFPG DCT LACOU DCT LFLL") == [
        {"aerodrome": "LFPG"},
        "DCT",
        {"waypoint": "LACOU"},
        "DCT",
        {"aerodrome": "LFLL"},
    ]


def test_parse_airway_route_contains_airway_connector():
    """A route with an ATS airway segment contains an airway connector."""
    tokens = _parse("LFPG DCT LACOU UM184 VEBIT DCT LFLL")
    assert {"airway": "UM184"} in tokens


def test_parse_speed_altitude_modifier():
    """A speed/level prefix is parsed as a modifier."""
    tokens = _parse("N0450F350 LFPG DCT LACOU")
    assert tokens[0] == {"speed": {"kts": 450}, "altitude": {"FL": 350}}


def test_parse_dct_only_route_has_no_airway():
    """A DCT-only route has no airway connector."""
    tokens = _parse("LFPG DCT NARAK DCT LFLL")
    assert not any(isinstance(t, dict) and "airway" in t for t in tokens)


# ---------------------------------------------------------------------------
# AiracDatabase Python binding (requires AIXM data)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_airac_database_enrich_route_returns_segments(airac_data):
    """AiracDatabase.enrich_route returns Segment objects."""
    path = airac_data(AIXM_CYCLE)

    try:
        from thrust.core.field15 import AiracDatabase  # type: ignore[import]
    except ImportError:
        pytest.skip("thrust Python bindings not installed")

    db = AiracDatabase(path.as_posix())
    segments = db.enrich_route("LFPG DCT LACOU UM184 VEBIT DCT LFLL")
    assert len(segments) > 0

    # Each segment should have start/end points with coordinates
    for seg in segments:
        assert hasattr(seg, "start")
        assert hasattr(seg, "end")
        assert isinstance(seg.start.latitude, float)
        assert isinstance(seg.start.longitude, float)
        assert isinstance(seg.end.latitude, float)
        assert isinstance(seg.end.longitude, float)
        # Coordinates should be in plausible European airspace range
        assert 30.0 <= seg.start.latitude <= 75.0
        assert -15.0 <= seg.start.longitude <= 40.0


@pytest.mark.slow
def test_airac_database_enrich_route_segment_to_dict(airac_data):
    """Segment.to_dict() returns a dict with start/end keys."""
    path = airac_data(AIXM_CYCLE)

    try:
        from thrust.core.field15 import AiracDatabase  # type: ignore[import]
    except ImportError:
        pytest.skip("thrust Python bindings not installed")

    db = AiracDatabase(path.as_posix())
    # the aerodromes of departure and destination make no segment: the
    # direct between the two points does
    segments = db.enrich_route("LFPG DCT LACOU DCT VEBIT DCT LFLL")
    assert len(segments) == 1

    d = segments[0].to_dict()
    assert "start" in d
    assert "end" in d
    assert "latitude" in d["start"]
    assert "longitude" in d["start"]
    assert (d["start"]["name"], d["end"]["name"]) == ("LACOU", "VEBIT")


# ---------------------------------------------------------------------------
# Resolver.parse_route integration
# ---------------------------------------------------------------------------


def test_parse_route_raises_without_aixm_configured():
    """parse_route() raises RuntimeError when no AIXM source is configured."""
    from traffic.data.resolver import Resolver

    r = Resolver()  # fresh resolver, no AIXM
    with pytest.raises(RuntimeError, match="No field15 provider configured"):
        r.parse_route("LFPG DCT LACOU DCT LFLL")


def test_module_level_parse_route_raises_without_nixm():
    """Module-level parse_route() raises if the default resolver has no AIXM."""
    from traffic.data import resolver

    # Save and temporarily replace the default resolver with a fresh one
    # (without AIXM) to keep tests isolated
    from traffic.data.resolver.core import Resolver

    original = resolver._DEFAULT_RESOLVER  # type: ignore[attr-defined]
    try:
        resolver._DEFAULT_RESOLVER = Resolver()  # type: ignore[attr-defined]
        with pytest.raises(
            RuntimeError, match="No field15 provider configured"
        ):
            resolver.parse_route("LFPG DCT LACOU DCT LFLL")
    finally:
        resolver._DEFAULT_RESOLVER = original  # type: ignore[attr-defined]


@pytest.mark.slow
def test_resolver_parse_route_with_aixm(airac_data):
    """Resolver.parse_route returns segments when AIXM is configured."""
    path = airac_data(AIXM_CYCLE)

    from traffic.data.resolver import Resolver

    r = Resolver().eurocontrol(aixm=path)
    segments = r.parse_route("LFPG DCT LACOU UM184 VEBIT DCT LFLL")
    assert isinstance(segments, list)
    assert len(segments) > 0

    for seg in segments:
        assert "start" in seg
        assert "end" in seg
        assert "latitude" in seg["start"]
        assert "longitude" in seg["start"]


@pytest.mark.slow
def test_resolver_parse_route_airway_segment_has_name(airac_data):
    """Segments on an ATS airway have a non-None name field."""
    path = airac_data(AIXM_CYCLE)

    from traffic.data.resolver import Resolver

    r = Resolver().eurocontrol(aixm=path)
    # UM184 in AIRAC 2508 (HEMEL to TUPAR): EKRAS, RINSO, EPAPU, USODA, LUGEN
    segments = r.parse_route("EKRAS UM184 LUGEN")
    assert [seg["start"]["name"] for seg in segments] == [
        "EKRAS",
        "RINSO",
        "EPAPU",
        "USODA",
    ]
    assert segments[-1]["end"]["name"] == "LUGEN"
    # all the segments along the airway have its name
    assert {seg.get("name") for seg in segments} == {"UM184"}


# ---------------------------------------------------------------------------
# AIXMField15Provider unit tests (mock DB)
# ---------------------------------------------------------------------------


def test_aixm_field15_provider_raises_without_thrust(monkeypatch):
    """AIXMField15Provider raises RuntimeError if thrust is not importable."""
    import builtins

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "thrust.core.field15":
            raise ImportError("mocked: thrust not installed")
        return real_import(name, *args, **kwargs)

    from traffic.data.resolver.providers.eurocontrol import AIXMField15Provider

    with monkeypatch.context() as m:
        m.setattr(builtins, "__import__", mock_import)
        with pytest.raises(RuntimeError, match="thrust Python bindings"):
            AIXMField15Provider("/some/path")
