# ruff: noqa: E501

from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeVar

import pandas as pd

from .airac import (
    AiracCycles,
    cycle_of,
    read_config,
    select_cycle,
    wanted_cycle,
)
from .models import (
    EntityKind,
    ResolutionCandidate,
    ResolutionResult,
    ResolverProvider,
    ResolverSource,
)
from .providers import (
    AiploaderAirportsProvider,
    AiploaderAirwaysProvider,
    AiploaderNavpointsProvider,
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
from .providers.faa import (
    _parse_effective_date,
    _resolve_nasr_zip_path,
    nasr_effective_date,
)
from .route import ResolvedRoute, complete

logger = logging.getLogger(__name__)


def _normalize_path(path: None | str | Path) -> None | str:
    if path is None:
        return None
    return Path(path).expanduser().as_posix()


def _utc(when: None | str | pd.Timestamp) -> None | pd.Timestamp:
    """A date as a UTC timestamp (naive dates are UTC), or None."""
    if when is None:
        return None
    timestamp = pd.Timestamp(when)
    if not isinstance(timestamp, pd.Timestamp):  # NaT
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("utc")
    return timestamp


def _day(moment: None | pd.Timestamp) -> None | str:
    return None if moment is None else f"{moment:%Y-%m-%d}"


def _airac_folder(
    path: str, airac: None | str, when: None | pd.Timestamp, ddr: bool = False
) -> tuple[str, None | str]:
    """The EUROCONTROL data to read, and its AIRAC cycle.

    ``path`` is the data of a cycle (AIXM: a folder of zip files; DDR: a zip
    file or a folder), or a folder of cycles (``AIRAC_2612``, ``... AIRAC
    1903 ...zip``): the cycle ``airac`` is taken, or the one in effect at
    ``when``, or the latest one; a cycle missing is replaced by the closest
    one (with a warning)."""
    folder = Path(path).expanduser()
    if ddr:
        single = folder.is_file() or any(folder.glob("Sectors_*"))
    else:
        single = (folder / "AirportHeliport.BASELINE.zip").exists()
    cycles = {} if single else AiracCycles(root=folder).all()
    if not cycles:
        return path, airac or cycle_of(folder)
    cycle, selected, exact = select_cycle(cycles, airac, when)
    if not exact:
        wanted = wanted_cycle(airac, when)
        logger.warning(
            f"AIRAC {wanted} not in {folder}: the closest, AIRAC {cycle}, is used"
        )
    return selected.as_posix(), cycle


def _aiploader_editions(root: str, day: None | str) -> list[tuple[str, str]]:
    """The edition of each country in effect at a day (YYYY-MM-DD): the
    latest one before it, or the earliest one, as aiploader reads them
    (``("japan", "2026-11-26")``); without a day, all the editions."""
    chosen = []
    for country in sorted(Path(root).expanduser().iterdir()):
        dates = sorted(
            p.name.removesuffix(".tar.zst")
            for p in country.glob("*.tar.zst")
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.tar\.zst", p.name)
        )
        if not dates:
            continue
        if day is None:
            chosen.extend((country.name, d) for d in dates)
        else:
            before = [d for d in dates if d <= day]
            chosen.append((country.name, (before or dates)[-1]))
    return chosen


def _timestamp(day: str) -> None | pd.Timestamp:
    """A day (YYYY-MM-DD), at 00:00 UTC."""
    moment = pd.Timestamp(day, tz="UTC")
    return moment if isinstance(moment, pd.Timestamp) else None


def _airac_start(cycle: None | str) -> None | pd.Timestamp:
    """The first day of an AIRAC cycle (``2612``: 2026-11-26)."""
    if cycle is None:
        return None
    try:
        from thrust.airac import effective_date_from_airac_code

        return _timestamp(effective_date_from_airac_code(cycle))
    except Exception:  # coverage: ignore
        return None


def _airac_of_day(day: str) -> None | str:
    """The AIRAC cycle starting on a day (YYYY-MM-DD), if any: an edition of
    an AIP published at an AIRAC date, not between two of them."""
    from thrust.airac import airac_code_from_date

    cycle = airac_code_from_date(day)
    start = _airac_start(cycle)
    return cycle if start is not None and f"{start:%Y-%m-%d}" == day else None


T = TypeVar("T")


def _in_effect(
    entries: list[tuple[None | pd.Timestamp, T]], when: None | pd.Timestamp
) -> T:
    """Among data sets starting at different dates (several AIRAC cycles of
    a source), the one in effect at ``when``: the latest one started, or the
    earliest one; without a date, the most recent one. Data sets without a
    date are taken last."""
    dated = [(start, item) for start, item in entries if start is not None]
    if not dated:
        return entries[-1][1]
    if when is None:
        return max(dated, key=lambda e: e[0])[1]
    started = [e for e in dated if e[0] <= when]
    if started:
        return max(started, key=lambda e: e[0])[1]
    return min(dated, key=lambda e: e[0])[1]


def _eaipchina_archive(
    path: str, when: None | pd.Timestamp
) -> tuple[str, None | str]:
    """The archive of the AIP data set of China to read, and its AIRAC
    cycle: ``path`` itself, or in a folder of archives, the one in effect at
    ``when`` (or the latest one; before them all, the earliest one, with a
    warning)."""
    from thrust.airac import aixm_archives

    folder = Path(path).expanduser()
    if folder.is_file():
        m = re.search(r"_AIRAC(\d{4})", folder.name)
        return path, m.group(1) if m else None
    archives = aixm_archives(folder.as_posix())
    if not archives:
        raise FileNotFoundError(f"No CN_AIP-DS_*.zip archive in {folder}")
    selected = archives[-1]
    if when is not None:
        moment = when.to_pydatetime()
        in_effect = [
            a
            for a in archives
            if (effective := a["effective"]) is not None and effective <= moment
        ]
        if in_effect:
            selected = in_effect[-1]
        else:
            selected = archives[0]
            logger.warning(
                f"No archive in effect at {when} in {folder}: "
                f"the earliest, AIRAC {selected['airac']}, is used"
            )
    return Path(selected["path"]).as_posix(), selected["airac"]


def _distance_km(
    candidate: ResolutionCandidate, reference: tuple[float, float]
) -> float:
    """The distance of a candidate to a position (latitude, longitude), in
    km: infinite without a position."""
    lat = candidate.payload.get("latitude")
    lon = candidate.payload.get("longitude")
    if lat is None or lon is None:
        return float("inf")
    p1, p2 = math.radians(reference[0]), math.radians(float(lat))
    dp, dl = p2 - p1, math.radians(float(lon) - reference[1])
    h = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, h)))


def completed(
    candidate: ResolutionCandidate,
    others: list[ResolutionCandidate],
    keys: tuple[str, ...],
    within_km: float = 1.0,
    descriptive: None | dict[str, tuple[str, ...]] = None,
) -> dict[str, Any]:
    """The payload of a candidate, with its empty fields (``keys``) filled
    by the other candidates of the same code placed at the same position
    (within 1 km), the best first: the frequency of a navaid of EUROCONTROL
    from X-Plane.

    The AIRAC data are the reference for what changes with the cycles
    (positions, codes, types); the open sources may be better for what
    describes a place: ``descriptive`` gives, for such fields, the sources
    to take them from first, when they place the code at the same position
    (``{"name": ("flightradar24", "ourairports")}``: "Toulouse Blagnac
    Airport" rather than "TOULOUSE")."""
    payload = dict(candidate.payload)
    lat, lon = payload.get("latitude"), payload.get("longitude")
    if lat is None or lon is None:
        return payload
    nearby = [
        other
        for other in others
        if other.source != candidate.source
        and other.code == candidate.code
        and _distance_km(other, (float(lat), float(lon))) <= within_km
    ]
    for key, sources in (descriptive or {}).items():
        for source in sources:
            if source == candidate.source and payload.get(key) is not None:
                break  # the candidate comes from a preferred source
            value = next(
                (
                    other.payload.get(key)
                    for other in nearby
                    if other.source == source
                    and other.payload.get(key) is not None
                ),
                None,
            )
            if value is not None:
                payload[key] = value
                break
    for other in nearby:
        for key in keys:
            if payload.get(key) is None and other.payload.get(key) is not None:
                payload[key] = other.payload[key]
    return payload


def _rank(
    candidates: list[ResolutionCandidate],
    reference: None | tuple[float, float],
) -> list[ResolutionCandidate]:
    """The candidates, the best first: by confidence, or with a reference
    position, those within 100 km of the closest one first (the same point
    in several sources), by confidence (NEEKO of the North Atlantic, not the
    fix of the same name in Texas)."""
    if reference is None:
        return sorted(candidates, key=lambda c: c.confidence, reverse=True)

    def distance(c: ResolutionCandidate) -> float:
        return _distance_km(c, reference)

    distances = {id(c): distance(c) for c in candidates}
    closest = min(distances.values(), default=float("inf"))
    return sorted(
        candidates,
        key=lambda c: (
            distances[id(c)] > closest + 100,
            -c.confidence,
            distances[id(c)],
        ),
    )


class _Unreadable:
    """A data set which cannot be read: no candidate, no data."""

    kinds: tuple[str, ...] = ()

    def resolve(self, code: str, **kwargs: Any) -> list[ResolutionCandidate]:
        return []

    def to_dataframe(self, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame()


class _Deferred:
    """A provider built at its first use: all the cycles of a folder are
    added, and only those a query needs are read."""

    def __init__(self, factory: Any, source: str, name: str) -> None:
        self._factory = factory
        self._provider: Any = None
        self.source = source
        self.name = name
        self.priority = 100

    @property
    def provider(self) -> Any:
        if self._provider is None:
            try:
                self._provider = self._factory()
            except Exception as exc:
                # a data set which cannot be read is reported once, and
                # then gives nothing
                logger.warning(f"{self.name} is not read: {exc}")
                self._provider = _Unreadable()
        return self._provider

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        return self.provider.resolve(
            code, kind=kind, reference=reference, when=when
        )

    def __getattr__(self, attribute: str) -> Any:
        if attribute.startswith("_"):
            raise AttributeError(attribute)
        return getattr(self.provider, attribute)


def _cycles(
    path: str,
    airac: None | str,
    when: None | pd.Timestamp,
    ddr: bool = False,
) -> list[tuple[None | str, str]]:
    """The EUROCONTROL data sets in ``path``, with their AIRAC cycle: the
    data of a cycle, or in a folder of cycles, all of them (or the cycle
    ``airac``, or the one in effect at ``when``)."""
    folder = Path(path).expanduser()
    if ddr:
        single = folder.is_file() or any(folder.glob("Sectors_*"))
    else:
        single = (folder / "AirportHeliport.BASELINE.zip").exists()
    if single or airac is not None or when is not None:
        selected, cycle = _airac_folder(path, airac, when, ddr=ddr)
        return [(cycle, selected)]
    cycles = AiracCycles(root=folder).all()
    if not cycles:
        return [(cycle_of(folder), path)]
    return [(cycle, p.as_posix()) for cycle, p in sorted(cycles.items())]


def _nasr_files(folder: Path) -> list[str]:
    """The NASR subscription files of a folder, by effective date."""
    return sorted(
        p.as_posix()
        for p in folder.glob("*.zip")
        if nasr_effective_date(p) is not None
    )


class Resolver:
    def __init__(self, providers: None | list[ResolverProvider] = None) -> None:
        # the open sources by default, or the providers given (none with
        # an empty list)
        self._providers = (
            list(providers)
            if providers is not None
            else [
                Fr24AirportsProvider(),
                OurAirportsProvider(),
                BasicNavaidsProvider(),
                BasicAirwaysProvider(),
            ]
        )
        self._sources: list[ResolverSource] = [
            ResolverSource(family="other", label=label)
            for label in sorted({p.source for p in self._providers})
        ]
        # the first day of the data of each provider (by name), for the
        # sources added for several AIRAC cycles
        self._starts: dict[str, pd.Timestamp] = {}
        # the AIRAC cycle of the data of each provider (by name), if any
        self._cycles: dict[str, str] = {}
        # data sets for routes, merged, by family (one each, the one in
        # effect): AIXM paths, or ("aiploader", root, when), ("nasr", zip)
        self._field15_paths: dict[
            str, list[tuple[None | pd.Timestamp, str | tuple[str, ...]]]
        ] = {}
        self._field15_cache: dict[tuple[Any, ...], AIXMField15Provider] = {}
        self._nat: Any = None

    def register(
        self,
        provider: ResolverProvider,
        *,
        effective: None | pd.Timestamp = None,
    ) -> "Resolver":
        """Add a provider, or replace the one of the same name. With
        ``effective``, the first day of its data: of several providers of
        the same source (several AIRAC cycles), the one in effect at the
        date of the query is used."""
        self._providers = [
            p for p in self._providers if p.name != provider.name
        ]
        self._providers.append(provider)
        if effective is not None:
            self._starts[provider.name] = effective
        else:
            self._starts.pop(provider.name, None)
        return self

    def _add_source(self, source: ResolverSource) -> None:
        if not any(
            s.label == source.label and s.path == source.path
            for s in self._sources
        ):
            self._sources.append(source)

    def _add_route_data(
        self,
        family: str,
        spec: str | tuple[str, ...],
        effective: None | pd.Timestamp,
    ) -> None:
        entries = [
            e for e in self._field15_paths.get(family, []) if e[1] != spec
        ]
        self._field15_paths[family] = [*entries, (effective, spec)]

    def _in_effect(
        self, when: None | pd.Timestamp = None
    ) -> list[ResolverProvider]:
        """The providers, with for each source added for several AIRAC
        cycles, those of the cycle in effect at ``when`` (the most recent
        one if None)."""
        starts: dict[str, set[pd.Timestamp]] = {}
        for p in self._providers:
            if (start := self._starts.get(p.name)) is not None:
                starts.setdefault(p.source, set()).add(start)
        chosen = {
            source: _in_effect([(s, s) for s in dates], when)
            for source, dates in starts.items()
        }
        return [
            p
            for p in self._providers
            if (start := self._starts.get(p.name)) is None
            or start == chosen[p.source]
        ]

    def _add_cycle(
        self,
        source: ResolverSource,
        providers: list[tuple[Any, ...]],
        start: None | pd.Timestamp,
    ) -> None:
        """A data set (one cycle of a source): its providers are built at
        their first use, so that all the cycles of a folder can be added."""
        self._add_source(source)
        for factory, *args in providers:
            base = getattr(factory, "func", factory)
            options = getattr(factory, "keywords", {}).get("country")
            name = ":".join(
                str(part)
                for part in (base.__name__, options, *args)
                if part is not None
            )
            self.register(
                _Deferred(partial(factory, *args), source.label, name),
                effective=start,
            )
            if source.airac is not None:
                self._cycles[name] = source.airac

    def _add_aixm(
        self,
        path: str,
        cycle: None | str,
        family: Literal["eurocontrol", "eaipchina"],
        label: str,
        metadata: dict[str, Any],
    ) -> None:
        start = _airac_start(cycle)
        source = ResolverSource(
            family=family,
            label=label,
            path=path,
            airac=cycle,
            effective=_day(start),
            metadata=metadata,
        )
        providers: list[tuple[Any, ...]] = [
            (partial(cls, source=label), path)
            for cls in (
                AIXMAirportsProvider,
                AIXMNavpointsProvider,
                AIXMAirwaysProvider,
                AIXMAirspacesProvider,
            )
        ]
        self._add_cycle(source, providers, start)
        self._add_route_data(family, path, start)

    def eurocontrol(
        self,
        *,
        aixm: None | str | Path = None,
        ddr: None | str | Path = None,
        airac: None | str = None,
        when: None | str | pd.Timestamp = None,
        **metadata: Any,
    ) -> "Resolver":
        """Add EUROCONTROL data: AIXM (``aixm``), DDR (``ddr``), or both.

        ``aixm`` is a folder of AIXM zip files (``AIRAC_2612``), or a folder
        of such folders: all the cycles are added (each is read when a query
        needs it), or only the cycle ``airac``, or the one in effect at
        ``when``. The same goes for ``ddr``.
        """
        timestamp = _utc(when)
        if aixm is not None and (normalized := _normalize_path(aixm)):
            for cycle, path in _cycles(normalized, airac, timestamp):
                self._add_aixm(
                    path, cycle, "eurocontrol", "eurocontrol_aixm", metadata
                )
        if ddr is not None and (normalized_ddr := _normalize_path(ddr)):
            for cycle, path in _cycles(
                normalized_ddr, airac, timestamp, ddr=True
            ):
                start = _airac_start(cycle)
                source = ResolverSource(
                    family="eurocontrol",
                    label="eurocontrol_ddr",
                    path=path,
                    airac=cycle,
                    effective=_day(start),
                    metadata=metadata,
                )
                providers: list[tuple[Any, ...]] = [
                    (cls, path)
                    for cls in (
                        DDRAirportsProvider,
                        DDRAirspacesProvider,
                        DDRNavpointsProvider,
                        DDRAirwaysProvider,
                    )
                ]
                self._add_cycle(source, providers, start)
        return self

    def from_config(self) -> "Resolver":
        """Add all the AIRAC data listed in the configuration file.

        Sections ``[airac.eurocontrol.aixm]``, ``[airac.eurocontrol.ddr]``,
        ``[airac.eaipchina]``, ``[airac.faa.nasr]`` and ``[airac.aiploader]``
        give the folder of the cycles (``root``) and/or the path of each
        cycle (``2612 = ...``); see :mod:`traffic.data.resolver.airac`. The
        data of a cycle are read at the first query which needs them.
        """
        from ... import config

        entries = read_config(config)
        if (aixm := entries.get("eurocontrol.aixm")) is not None:
            for cycle, path in sorted(aixm.all().items()):
                self.eurocontrol(aixm=path, airac=cycle)
        if (ddr := entries.get("eurocontrol.ddr")) is not None:
            for cycle, path in sorted(ddr.all().items()):
                self.eurocontrol(ddr=path, airac=cycle)
        if (china := entries.get("eaipchina")) is not None:
            if china.root is not None:
                self.eaipchina(china.root)
            for path in china.cycles.values():
                self.eaipchina(path)
        if (nasr := entries.get("faa.nasr")) is not None:
            for path in [nasr.root, *nasr.cycles.values()]:
                if path is not None:
                    self.faa(nasr=path)
        if (local := entries.get("aiploader")) is not None:
            if local.root is not None:
                self.aiploader(local.root)
        return self

    def eaipchina(
        self,
        path: str | Path,
        *,
        when: None | str | pd.Timestamp = None,
        **metadata: Any,
    ) -> "Resolver":
        """Add the AIP data set of China (`eaipchina.cn`): an archive
        (``CN_AIP-DS_*.zip``), or a folder of archives: all of them, or the
        one in effect at ``when``.

        Points, airports, airways and airspaces are resolved from these data
        and the others, and routes (``parse_route()``) across them: a route
        entering China from the EUROCONTROL area is resolved on both.
        """
        normalized = _normalize_path(path)
        if normalized is None:
            return self
        timestamp = _utc(when)
        folder = Path(normalized).expanduser()
        if folder.is_dir() and timestamp is None:
            from thrust.airac import aixm_archives

            archives = [
                (Path(a["path"]).as_posix(), a["airac"])
                for a in aixm_archives(folder.as_posix())
            ]
        else:
            archives = [_eaipchina_archive(normalized, timestamp)]
        for archive, cycle in archives:
            self._add_aixm(
                archive, cycle, "eaipchina", "eaipchina_aixm", metadata
            )
        return self

    def aiploader(
        self,
        root: str | Path,
        *,
        when: None | str | pd.Timestamp = None,
    ) -> "Resolver":
        """Add the archives written by aiploader (``<root>/<country>/<date>.tar.zst``:
        Japan, Korea, Kazakhstan…): one source per country
        (``aiploader_japan``), with all its editions, or the one in effect
        at ``when``. Their airports, points and airways are resolved with
        the other data sets, and routes (``parse_route()``) across them."""
        normalized = _normalize_path(root)
        if normalized is None:
            return self
        timestamp = _utc(when)
        day = None if timestamp is None else timestamp.strftime("%Y-%m-%d")
        for country, edition in _aiploader_editions(normalized, day):
            source = ResolverSource(
                family="aiploader",
                label=f"aiploader_{country}",
                path=(Path(normalized) / country / f"{edition}.tar.zst")
                .expanduser()
                .as_posix(),
                airac=_airac_of_day(edition),
                effective=edition,
            )
            providers: list[tuple[Any, ...]] = [
                (partial(cls, country=country), normalized, edition)
                for cls in (
                    AiploaderAirportsProvider,
                    AiploaderNavpointsProvider,
                    AiploaderAirwaysProvider,
                )
            ]
            self._add_cycle(source, providers, _timestamp(edition))
        # the routes of the editions in effect at the date of the flight
        spec = ("aiploader", normalized) + (() if day is None else (day,))
        self._add_route_data("aiploader", spec, timestamp)
        return self

    def _route_provider(
        self, when: None | pd.Timestamp
    ) -> None | AIXMField15Provider:
        """The route provider, with the data sets of each family in effect
        at ``when``, merged."""
        specs = []
        for entries in self._field15_paths.values():
            if not entries:
                continue
            spec = _in_effect(entries, when)
            if isinstance(spec, tuple) and spec[0] == "aiploader":
                if len(spec) == 2 and when is not None:
                    spec = (*spec, f"{when:%Y-%m-%d}")
            specs.append(spec)
        if not specs:
            return None
        key = tuple(specs)
        if key not in self._field15_cache:
            self._field15_cache[key] = AIXMField15Provider(specs)
        return self._field15_cache[key]

    def faa(
        self,
        *,
        nasr: None | str | Path = None,
        arcgis: None | str | Path = None,
        airac: None | str = None,
        when: None | str | pd.Timestamp = None,
        nasr_policy: None | NasrPolicy = None,
        effective_date: None | str = None,
        **metadata: Any,
    ) -> "Resolver":
        """Add the data of the FAA: the NASR subscription (``nasr``, a zip
        file or a folder of them) and/or the layers of its open data portal
        (``arcgis``, a cache folder).

        In a folder, all the NASR files are added (each is read when a query
        needs it), or with ``when``, the file of the cycle in effect at that
        date, downloaded if missing; the current cycle is downloaded into an
        empty folder. ``nasr_policy="latest_cached_only"`` never downloads
        anything. (``effective_date`` is the former name of ``when``.)"""
        if when is None:
            when = effective_date
        timestamp = _utc(when)
        if nasr_policy is None:
            nasr_policy = (
                "auto_current" if timestamp is None else "effective_date"
            )
        if nasr is not None and (normalized := _normalize_path(nasr)):
            folder = Path(normalized).expanduser()
            archives = (
                _nasr_files(folder)
                if timestamp is None and folder.is_dir()
                else []
            )
            if not archives:
                try:
                    archives = [
                        _resolve_nasr_zip_path(
                            normalized,
                            policy=nasr_policy,
                            effective_date=(
                                None
                                if timestamp is None
                                else _parse_effective_date(
                                    f"{timestamp:%Y-%m-%d}"
                                )
                            ),
                        ).as_posix()
                    ]
                except (OSError, RuntimeError, ValueError) as exc:
                    logger.warning(f"No NASR subscription file: {exc}")
            for archive in archives:
                effective = nasr_effective_date(archive)
                start = (
                    None if effective is None else _timestamp(f"{effective}")
                )
                cycle = airac
                if cycle is None and effective is not None:
                    from thrust.airac import airac_code_from_date

                    cycle = airac_code_from_date(effective.isoformat())
                source = ResolverSource(
                    family="faa",
                    label="faa_nasr",
                    path=archive,
                    airac=cycle,
                    effective=_day(start),
                    metadata=metadata,
                )
                providers: list[tuple[Any, ...]] = [
                    (partial(cls, policy=nasr_policy), archive)
                    for cls in (
                        NasrAirportsProvider,
                        NasrNavpointsProvider,
                        NasrAirwaysProvider,
                        NasrAirspacesProvider,
                    )
                ]
                self._add_cycle(source, providers, start)
                self._add_route_data("faa_nasr", ("nasr", archive), start)
        if arcgis is not None:
            normalized_arcgis = _normalize_path(arcgis)
            if normalized_arcgis is None:
                from ... import cache_path

                normalized_arcgis = (cache_path / "faa_arcgis").as_posix()
            self._add_source(
                ResolverSource(
                    family="faa",
                    label="faa_arcgis",
                    path=normalized_arcgis,
                    airac=airac,
                    metadata=metadata,
                )
            )
            self.register(FaaArcgisAirspacesProvider(normalized_arcgis))
            self.register(FaaArcgisAirportsProvider(normalized_arcgis))
            self.register(FaaArcgisNavpointsProvider(normalized_arcgis))
            self.register(FaaArcgisAirwaysProvider(normalized_arcgis))
        return self

    @property
    def sources(self) -> tuple[ResolverSource, ...]:
        return tuple(self._sources)

    def data(
        self,
        *,
        source: str,
        kind: None | EntityKind = None,
        when: None | str | pd.Timestamp = None,
    ) -> pd.DataFrame:
        """The data of a source, of the cycle in effect at ``when`` (the
        most recent one if None) when it was added for several cycles."""
        providers = [
            p for p in self._in_effect(_utc(when)) if p.source == source
        ]
        if kind is not None:
            providers = [
                p for p in providers if kind in getattr(p, "kinds", tuple())
            ]

        for provider in providers:
            to_dataframe = getattr(provider, "to_dataframe", None)
            if callable(to_dataframe):
                try:
                    frame = to_dataframe(kind=kind)
                except TypeError:
                    frame = to_dataframe()
                if isinstance(frame, pd.DataFrame):
                    return frame
            frame = getattr(provider, "data", None)
            if isinstance(frame, pd.DataFrame):
                return frame

        return pd.DataFrame()

    def sources_frame(self) -> pd.DataFrame:
        """The sources added, with their AIRAC cycle and the first day of
        their data (``effective``)."""
        return pd.DataFrame(asdict(source) for source in self._sources)

    def resolve(
        self,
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
        del kwargs
        query: str | None = None
        if airport is not None:
            query = airport
            kind = "airport"
        elif navaid is not None:
            query = navaid
            kind = "navaid"
        elif fix is not None:
            query = fix
            kind = "fix"
        elif airway is not None:
            query = airway
            kind = "airway"
        elif airspace is not None:
            query = airspace
            kind = "airspace"
        else:
            query = code
        if query is None:
            raise ValueError(
                "Pass code=..., airport=..., navaid=..., fix=..., airway=... or airspace=..."
            )

        moment = _utc(when)
        candidates = []
        provider_errors: list[str] = []
        for provider in sorted(
            self._in_effect(moment), key=lambda p: p.priority, reverse=True
        ):
            if source is not None and provider.source != source:
                continue
            try:
                found = provider.resolve(
                    query, kind=kind, reference=reference, when=moment
                )
                if (cycle := self._cycles.get(provider.name)) is not None:
                    found = [replace(c, airac=cycle) for c in found]
                candidates.extend(found)
            except Exception as exc:
                provider_errors.append(f"{provider.name}: {exc}")
                logger.warning(
                    "Resolver provider %s failed", provider.name, exc_info=True
                )

        candidates = _rank(candidates, reference)

        if len(candidates) == 0:
            return ResolutionResult(
                query=query,
                kind=kind,
                selected=None,
                alternatives=tuple(),
                reason=(
                    "; ".join(provider_errors)
                    if provider_errors
                    else (
                        f"No provider resolved the code in source {source}"
                        if source is not None
                        else "No provider resolved the code"
                    )
                ),
            )

        return ResolutionResult(
            query=query,
            kind=kind,
            selected=candidates[0],
            alternatives=tuple(candidates[1:]),
        )

    def nat(self, tracks: Any) -> "Resolver":
        """Registers North Atlantic Tracks (a ``NATracks``, or the path to a
        JSON file in the format of thrust) to complete the routes with
        tracks (e.g. ``NATD``)."""
        if not hasattr(tracks, "at"):
            from ..basic.nat import NATracks

            tracks = NATracks.from_json(tracks)
        self._nat = tracks
        return self

    def parse_route(
        self,
        route: str,
        when: None | str | pd.Timestamp = None,
        origin: None | str = None,
        destination: None | str = None,
    ) -> ResolvedRoute:
        """Parse and resolve a raw ICAO field 15 route string into geographic segments.

        Returns a ``ResolvedRoute``, a list of segment dicts.  Each segment has the form::

            {
                "start": {"latitude": float, "longitude": float, "name": str | None},
                "end":   {"latitude": float, "longitude": float, "name": str | None},
                "name":  str | None,  # airway name, or None for DCT legs
            }

        Requires an AIXM data source to be registered (via ``resolver.eurocontrol(aixm=...)``).
        Raises ``RuntimeError`` if no field15-capable provider has been configured.

        North Atlantic Tracks (e.g. ``NATD``) are expanded with the tracks
        registered with ``nat()``, valid at the date of the flight (``when``):
        without a date, they are not expanded.

        The departure and arrival airports (``origin`` and ``destination``,
        ICAO codes) select the SID and STAR procedures published for several
        airports, and the route is connected to them (``DCT``) when it does
        not start or end there.
        """
        timestamp = _utc(when)
        provider = self._route_provider(timestamp)
        if provider is None:
            raise RuntimeError(
                "No field15 provider configured. "
                "Call resolver.eurocontrol(aixm=<path>) or resolver.eaipchina(<path>) first."
            )
        segments = provider.parse_route(
            route, origin=origin, destination=destination
        )
        return ResolvedRoute(
            complete(
                route,
                segments,
                when=timestamp,
                tracks=self._nat,
                origin=origin,
                destination=destination,
            ),
            route,
        )
