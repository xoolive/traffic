# ruff: noqa: E501

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .core import Resolver
from .models import (
    EntityKind,
    ResolutionResult,
    ResolverProvider,
    ResolverSource,
)
from .providers import (
    AIXMAirportsProvider,
    AIXMAirspacesProvider,
    AIXMAirwaysProvider,
    AIXMField15Provider,
    AIXMNavpointsProvider,
    BasicAirwaysProvider,
    BasicNavaidsProvider,
    DDRAirportsProvider,
    DDRAirspacesProvider,
    DDRAirwaysProvider,
    DDRNavpointsProvider,
    FaaArcgisAirportsProvider,
    FaaArcgisAirspacesProvider,
    FaaArcgisAirwaysProvider,
    FaaArcgisNavpointsProvider,
    Fr24AirportsProvider,
    NasrAirportsProvider,
    NasrAirspacesProvider,
    NasrAirwaysProvider,
    NasrNavpointsProvider,
    NasrPolicy,
    OurAirportsProvider,
)
from .route import ResolvedRoute

__all__ = [
    "AIXMAirportsProvider",
    "AIXMAirspacesProvider",
    "AIXMAirwaysProvider",
    "AIXMField15Provider",
    "AIXMNavpointsProvider",
    "BasicAirwaysProvider",
    "BasicNavaidsProvider",
    "DDRAirportsProvider",
    "DDRAirspacesProvider",
    "DDRAirwaysProvider",
    "DDRNavpointsProvider",
    "EntityKind",
    "FaaArcgisAirportsProvider",
    "FaaArcgisAirspacesProvider",
    "FaaArcgisAirwaysProvider",
    "FaaArcgisNavpointsProvider",
    "Fr24AirportsProvider",
    "NasrAirportsProvider",
    "NasrAirspacesProvider",
    "NasrAirwaysProvider",
    "NasrNavpointsProvider",
    "NasrPolicy",
    "OurAirportsProvider",
    "ResolutionResult",
    "ResolvedRoute",
    "Resolver",
    "ResolverProvider",
    "ResolverSource",
    "aiploader",
    "data",
    "eaipchina",
    "eurocontrol",
    "faa",
    "from_config",
    "nat",
    "parse_route",
    "register",
    "resolve",
    "sources_frame",
]


_DEFAULT_RESOLVER: None | Resolver = None


def _default() -> Resolver:
    """The resolver of ``traffic.data``: the open sources, and the AIRAC
    data of the configuration file (``[airac.*]`` sections, all the
    cycles), added at the first use."""
    global _DEFAULT_RESOLVER
    if _DEFAULT_RESOLVER is None:
        _DEFAULT_RESOLVER = Resolver()
        try:
            _DEFAULT_RESOLVER.from_config()
        except Exception as exc:  # coverage: ignore
            logging.getLogger(__name__).warning(
                f"The AIRAC data of the configuration file are not added: {exc}"
            )
    return _DEFAULT_RESOLVER


def register(provider: ResolverProvider) -> Resolver:
    global _DEFAULT_RESOLVER
    _DEFAULT_RESOLVER = _default().register(provider)
    return _default()


def eurocontrol(
    *,
    aixm: None | str | Path = None,
    ddr: None | str | Path = None,
    airac: None | str = None,
    when: None | str | pd.Timestamp = None,
    **metadata: Any,
) -> Resolver:
    global _DEFAULT_RESOLVER
    _DEFAULT_RESOLVER = _default().eurocontrol(
        aixm=aixm,
        ddr=ddr,
        airac=airac,
        when=when,
        **metadata,
    )
    return _default()


def from_config() -> Resolver:
    """Add all the AIRAC data of the configuration file; see
    :meth:`Resolver.from_config`."""
    global _DEFAULT_RESOLVER
    _DEFAULT_RESOLVER = _default().from_config()
    return _default()


def eaipchina(
    path: str | Path,
    *,
    when: None | str | pd.Timestamp = None,
    **metadata: Any,
) -> Resolver:
    """Add the AIP data set of China; see :meth:`Resolver.eaipchina`."""
    global _DEFAULT_RESOLVER
    _DEFAULT_RESOLVER = _default().eaipchina(path, when=when, **metadata)
    return _default()


def aiploader(
    root: str | Path,
    *,
    when: None | str | pd.Timestamp = None,
) -> Resolver:
    """Add the archives written by aiploader; see :meth:`Resolver.aiploader`."""
    global _DEFAULT_RESOLVER
    _DEFAULT_RESOLVER = _default().aiploader(root, when=when)
    return _default()


def faa(
    *,
    nasr: None | str | Path = None,
    arcgis: None | str | Path = None,
    airac: None | str = None,
    when: None | str | pd.Timestamp = None,
    nasr_policy: None | NasrPolicy = None,
    effective_date: None | str = None,
    **metadata: Any,
) -> Resolver:
    """Add the data of the FAA; see :meth:`Resolver.faa`."""
    global _DEFAULT_RESOLVER
    _DEFAULT_RESOLVER = _default().faa(
        nasr=nasr,
        arcgis=arcgis,
        airac=airac,
        when=when,
        nasr_policy=nasr_policy,
        effective_date=effective_date,
        **metadata,
    )
    return _default()


def sources_frame() -> pd.DataFrame:
    return _default().sources_frame()


def data(
    *,
    source: str,
    kind: None | EntityKind = None,
    when: None | str | pd.Timestamp = None,
) -> pd.DataFrame:
    return _default().data(source=source, kind=kind, when=when)


def resolve(
    code: None | str = None,
    *,
    airport: None | str = None,
    navaid: None | str = None,
    fix: None | str = None,
    airway: None | str = None,
    airspace: None | str = None,
    source: None | str = None,
    kind: None | EntityKind = None,
    reference: None | tuple[float, float] = None,
    when: None | str | pd.Timestamp = None,
    **kwargs: object,
) -> ResolutionResult:
    return _default().resolve(
        code=code,
        airport=airport,
        navaid=navaid,
        fix=fix,
        airway=airway,
        airspace=airspace,
        source=source,
        kind=kind,
        reference=reference,
        when=when,
        **kwargs,
    )


def nat(tracks: Any) -> Resolver:
    """Registers North Atlantic Tracks (a ``NATracks``, or the path to a JSON
    file) to expand tracks (e.g. ``NATD``) in ``parse_route()``."""
    return _default().nat(tracks)


def parse_route(
    route: str,
    when: None | str | pd.Timestamp = None,
    origin: None | str = None,
    destination: None | str = None,
) -> ResolvedRoute:
    """Parse and resolve a raw ICAO field 15 route string into geographic segments.

    Requires the default resolver to have an AIXM data source configured.
    Call ``eurocontrol(aixm=<path>)`` first.

    Example::

        from traffic.data.resolver import eurocontrol, parse_route

        eurocontrol(aixm="~/data/airac/2501")
        segments = parse_route("LFPG DCT LACOU UM184 VEBIT DCT LFLL")
        for seg in segments:
            print(seg["start"]["name"], "->", seg["end"]["name"], "via", seg.get("name"))
    """
    return _default().parse_route(
        route, when=when, origin=origin, destination=destination
    )
