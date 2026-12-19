# ruff: noqa: E501

from __future__ import annotations

import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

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


def _nasr_archive(path: str, effective_date: None | str = None) -> None | str:
    """A NASR subscription file: the path itself, or in a folder the file
    (``28DaySubscription_Effective_YYYY-MM-DD.zip``) in effect at a date,
    or the latest one."""
    folder = Path(path).expanduser()
    if not folder.is_dir():
        return folder.as_posix() if folder.suffix == ".zip" else None
    dated = sorted(
        (m.group(1), child)
        for child in folder.glob("*.zip")
        if (m := re.search(r"(\d{4}-\d{2}-\d{2})", child.name))
    )
    if not dated:
        return None
    before = [
        d for d in dated if effective_date is None or d[0] <= effective_date
    ]
    return (before or dated)[-1][1].as_posix()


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


class Resolver:
    def __init__(self, providers: None | list[ResolverProvider] = None) -> None:
        self._providers = providers or [
            Fr24AirportsProvider(),
            OurAirportsProvider(),
            BasicNavaidsProvider(),
            BasicAirwaysProvider(),
        ]
        self._sources: list[ResolverSource] = [
            ResolverSource(family="other", label="flightradar24"),
            ResolverSource(family="other", label="ourairports"),
            ResolverSource(family="other", label="xplane"),
        ]
        self._field15_provider: None | AIXMField15Provider = None
        # data sets for routes, merged, by family (one each): AIXM paths, or
        # ("aiploader", root, when), ("nasr", zip)
        self._field15_paths: dict[str, str | tuple[str, ...]] = {}
        self._nat: Any = None

    def register(self, provider: ResolverProvider) -> "Resolver":
        self._providers = [
            p for p in self._providers if p.name != provider.name
        ]
        self._providers.append(provider)
        return self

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
        of such folders: the cycle ``airac`` is read, or the one in effect at
        ``when``, or the latest one.
        """
        timestamp = _utc(when)
        if aixm is not None:
            normalized = _normalize_path(aixm)
            cycle = airac
            if normalized is not None:
                normalized, cycle = _airac_folder(normalized, airac, timestamp)
            self._sources.append(
                ResolverSource(
                    family="eurocontrol",
                    label="eurocontrol_aixm",
                    path=normalized,
                    airac=cycle,
                    metadata=metadata,
                )
            )
            if normalized is not None:
                self.register(AIXMAirportsProvider(normalized))
                self.register(AIXMNavpointsProvider(normalized))
                self.register(AIXMAirwaysProvider(normalized))
                self.register(AIXMAirspacesProvider(normalized))
                self._field15_paths["eurocontrol"] = normalized
                self._update_field15()
        if ddr is not None:
            normalized_ddr = _normalize_path(ddr)
            ddr_cycle = airac
            if normalized_ddr is not None:
                normalized_ddr, ddr_cycle = _airac_folder(
                    normalized_ddr, airac, timestamp, ddr=True
                )
            self._sources.append(
                ResolverSource(
                    family="eurocontrol",
                    label="eurocontrol_ddr",
                    path=normalized_ddr,
                    airac=ddr_cycle,
                    metadata=metadata,
                )
            )
            if normalized_ddr is not None:
                self.register(DDRAirportsProvider(normalized_ddr))
                self.register(DDRAirspacesProvider(normalized_ddr))
                self.register(DDRNavpointsProvider(normalized_ddr))
                self.register(DDRAirwaysProvider(normalized_ddr))
        return self

    def from_config(
        self,
        *,
        when: None | str | pd.Timestamp = None,
        airac: None | str = None,
    ) -> "Resolver":
        """Add the AIRAC data listed in the configuration file, the cycles
        in effect at ``when`` (or ``airac``, or the latest ones).

        Sections ``[airac.eurocontrol.aixm]``, ``[airac.eurocontrol.ddr]``,
        ``[airac.eaipchina]``, ``[airac.faa.nasr]`` and ``[airac.aiploader]``
        give the folder of the cycles
        (``root``) and/or the path of each cycle (``2612 = ...``); see
        :mod:`traffic.data.resolver.airac`.
        """
        from ... import config

        timestamp = _utc(when)
        entries = read_config(config)

        def pick(provider: str) -> None | str:
            entry = entries.get(provider)
            if entry is None:
                return None
            cycles = entry.all()
            if not cycles:
                logger.warning(f"No AIRAC cycle for [airac.{provider}]")
                return None
            cycle, path, exact = select_cycle(cycles, airac, timestamp)
            if not exact:
                logger.warning(
                    f"[airac.{provider}]: AIRAC {wanted_cycle(airac, timestamp)} "
                    f"is missing, the closest, AIRAC {cycle}, is used"
                )
            return path.as_posix()

        aixm = pick("eurocontrol.aixm")
        ddr = pick("eurocontrol.ddr")
        if aixm is not None or ddr is not None:
            self.eurocontrol(aixm=aixm, ddr=ddr)
        day = None if timestamp is None else timestamp.strftime("%Y-%m-%d")
        nasr = entries.get("faa.nasr")
        if nasr is not None:
            location = nasr.root or next(iter(nasr.cycles.values()), None)
            if location is not None:
                self.faa(nasr=location, effective_date=day)
        local = entries.get("aiploader")
        if local is not None and local.root is not None:
            self.aiploader(local.root, when=timestamp)
        china = entries.get("eaipchina")
        if china is not None:
            if china.root is not None and not china.cycles:
                # the archive in effect, by its effective time
                self.eaipchina(china.root, when=timestamp)
            elif (path := pick("eaipchina")) is not None:
                self.eaipchina(path)
        return self

    def eaipchina(
        self,
        path: str | Path,
        *,
        when: None | str | pd.Timestamp = None,
        **metadata: Any,
    ) -> "Resolver":
        """Add the AIP data set of China (`eaipchina.cn`): an archive
        (``CN_AIP-DS_*.zip``), or a folder of archives, of which the one in
        effect at ``when`` is read (or the latest one).

        Points, airports, airways and airspaces are resolved from these data
        and the others, and routes (``parse_route()``) across them: a route
        entering China from the EUROCONTROL area is resolved on both.
        """
        normalized = _normalize_path(path)
        if normalized is None:
            return self
        archive, cycle = _eaipchina_archive(normalized, _utc(when))
        label = "eaipchina_aixm"
        self._sources.append(
            ResolverSource(
                family="eaipchina",
                label=label,
                path=archive,
                airac=cycle,
                metadata=metadata,
            )
        )
        self.register(AIXMAirportsProvider(archive, source=label))
        self.register(AIXMNavpointsProvider(archive, source=label))
        self.register(AIXMAirwaysProvider(archive, source=label))
        self.register(AIXMAirspacesProvider(archive, source=label))
        # one archive of China at a time
        self._field15_paths["eaipchina"] = archive
        self._update_field15()
        return self

    def aiploader(
        self,
        root: str | Path,
        *,
        when: None | str | pd.Timestamp = None,
    ) -> "Resolver":
        """Add the archives written by aiploader (``<root>/<country>/<date>.tar.zst``:
        Japan, Korea, Kazakhstan…), in effect at ``when`` (or today), to
        resolve routes (``parse_route()``) across them and the other data
        sets."""
        normalized = _normalize_path(root)
        if normalized is None:
            return self
        timestamp = _utc(when)
        day = None if timestamp is None else timestamp.strftime("%Y-%m-%d")
        self._sources.append(
            ResolverSource(
                family="aiploader", label="aiploader", path=normalized
            )
        )
        # without a date, the archives in effect today
        self._field15_paths["aiploader"] = ("aiploader", normalized) + (
            () if day is None else (day,)
        )
        self._update_field15()
        return self

    def _update_field15(self) -> None:
        """The route provider, with every AIXM data set registered."""
        paths = list(self._field15_paths.values())
        self._field15_provider = AIXMField15Provider(paths)

    def faa(
        self,
        *,
        nasr: None | str | Path = None,
        arcgis: None | str | Path = None,
        airac: None | str = None,
        nasr_policy: NasrPolicy = "auto_current",
        effective_date: None | str = None,
        **metadata: Any,
    ) -> "Resolver":
        if nasr is not None:
            normalized = _normalize_path(nasr)
            self._sources.append(
                ResolverSource(
                    family="faa",
                    label="faa_nasr",
                    path=normalized,
                    airac=airac,
                    metadata=metadata,
                )
            )
            if normalized is not None:
                self.register(
                    NasrAirportsProvider(
                        normalized,
                        policy=nasr_policy,
                        effective_date=effective_date,
                    )
                )
                self.register(
                    NasrNavpointsProvider(
                        normalized,
                        policy=nasr_policy,
                        effective_date=effective_date,
                    )
                )
                self.register(
                    NasrAirwaysProvider(
                        normalized,
                        policy=nasr_policy,
                        effective_date=effective_date,
                    )
                )
                self.register(
                    NasrAirspacesProvider(
                        normalized,
                        policy=nasr_policy,
                        effective_date=effective_date,
                    )
                )
                if (
                    archive := _nasr_archive(normalized, effective_date)
                ) is not None:
                    self._field15_paths["faa_nasr"] = ("nasr", archive)
                    self._update_field15()
        if arcgis is not None:
            normalized_arcgis = _normalize_path(arcgis)
            if normalized_arcgis is None:
                from ... import cache_path

                normalized_arcgis = (cache_path / "faa_arcgis").as_posix()
            self._sources.append(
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
    ) -> pd.DataFrame:
        providers = [p for p in self._providers if p.source == source]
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
        when: None | pd.Timestamp = None,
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

        candidates = []
        provider_errors: list[str] = []
        for provider in sorted(
            self._providers, key=lambda p: p.priority, reverse=True
        ):
            if source is not None and provider.source != source:
                continue
            try:
                candidates.extend(
                    provider.resolve(
                        query,
                        kind=kind,
                        reference=reference,
                        when=when,
                    )
                )
            except Exception as exc:
                provider_errors.append(f"{provider.name}: {exc}")
                logger.warning(
                    "Resolver provider %s failed", provider.name, exc_info=True
                )

        candidates = sorted(
            candidates, key=lambda c: c.confidence, reverse=True
        )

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
        if self._field15_provider is None:
            raise RuntimeError(
                "No field15 provider configured. "
                "Call resolver.eurocontrol(aixm=<path>) or resolver.eaipchina(<path>) first."
            )
        timestamp = _utc(when)
        segments = self._field15_provider.parse_route(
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
