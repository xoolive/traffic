# ruff: noqa: E501

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ... import client
from ..models import EntityKind, ResolutionCandidate
from .airspaces import airspace_candidate, airspace_frame

_NASR_BASE_URL = "https://nfdc.faa.gov/webContent/28DaySub"
_CIFP_BASE_URL = "https://aeronav.faa.gov/Upload_313-d/cifp"
_ARCGIS_BASE_URL = "https://opendata.arcgis.com/datasets"

#: The layers of the FAA open data portal (ArcGIS), by file name.
ARCGIS_DATASETS: dict[str, str] = {
    "faa_airports.json": "e747ab91a11045e8b3f8a3efd093d3b5_0",
    "faa_ats_routes.json": "acf64966af5f48a1a40fdbcb31238ba7_0",
    "faa_designated_points.json": "861043a88ff4486c97c3789e7dcdccc6_0",
    "faa_navaid_components.json": "c9254c171b6741d3a5e494860761443a_0",
    "faa_airspace_boundary.json": "67885972e4e940b2aa6d74024901c561_0",
    "faa_class_airspace.json": "c6a62360338e408cb1512366ad61559e_0",
    "faa_special_use_airspace.json": "dd0d1b726e504137ab3c41b21835d05b_0",
    "faa_route_airspace.json": "8bf861bb9b414f4ea9f0ff2ca0f1a851_0",
    "faa_prohibited_airspace.json": "354ee0c77484461198ebf728a2fca50c_0",
}


def nasr_file_name(effective: date) -> str:
    """The official name of the NASR subscription file of a cycle."""
    return f"28DaySubscription_Effective_{effective:%Y-%m-%d}.zip"


def nasr_effective_date(path: str | Path) -> None | date:
    """The effective date in the name of a NASR file, if any."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", Path(path).name)
    return date.fromisoformat(m.group(1)) if m else None


def nasr_files(folder: str | Path) -> list[tuple[date, Path]]:
    """The NASR subscription files of a folder, by effective date."""
    found = [
        (effective, p)
        for p in Path(folder).expanduser().glob("*.zip")
        if (effective := nasr_effective_date(p)) is not None
    ]
    return sorted(found)


def nasr_in_effect(
    folder: str | Path, when: None | date | pd.Timestamp = None
) -> tuple[Path, bool]:
    """The NASR file of a folder in effect at a date: the latest one
    effective then (the latest one without a date), or before them all, the
    earliest one (and False). ``FileNotFoundError`` without any file."""
    files = nasr_files(folder)
    if not files:
        raise FileNotFoundError(
            f"No NASR subscription file (28DaySubscription_Effective_*.zip) "
            f"in {folder}: see download_nasr()"
        )
    if when is None:
        return files[-1][1], True
    day = when.date() if isinstance(when, pd.Timestamp) else when
    started = [path for effective, path in files if effective <= day]
    if started:
        return started[-1], True
    return files[0][1], False


def download_nasr(
    folder: str | Path,
    *,
    airac: None | str = None,
    when: None | str | date | pd.Timestamp = None,
) -> Path:
    """Download the NASR subscription file of an AIRAC cycle (``airac``,
    or the one in effect at ``when``, or the current one) into a folder,
    under its official name; a file already there is kept.

    ``Resolver.faa(nasr=folder, airac=...)`` calls it (through
    :func:`fetch_nasr`) when the cycle asked for is not in the folder."""
    from thrust.airac import (
        airac_code_from_date,
        effective_date_from_airac_code,
    )

    if airac is None:
        moment = pd.Timestamp("now", tz="utc") if when is None else when
        day = pd.Timestamp(moment).strftime("%Y-%m-%d")
        airac = airac_code_from_date(day)
    effective = date.fromisoformat(effective_date_from_airac_code(airac))
    target = Path(folder).expanduser() / nasr_file_name(effective)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    response = client.get(f"{_NASR_BASE_URL}/{target.name}")
    response.raise_for_status()
    partial = target.with_suffix(".zip.part")
    partial.write_bytes(response.content)
    partial.replace(target)
    return target


def cifp_file_name(effective: date) -> str:
    """The official name of the archive of the CIFP of a cycle."""
    return f"CIFP_{effective:%y%m%d}.zip"


def download_cifp(
    folder: str | Path,
    *,
    airac: None | str = None,
    when: None | str | date | pd.Timestamp = None,
) -> Path:
    """Download the archive of the CIFP of the FAA (the SIDs, STARs and
    approaches in ARINC 424) of an AIRAC cycle (``airac``, or the one in
    effect at ``when``, or the current one) into a folder, under its
    official name (``CIFP_261224.zip``); a file already there is kept.
    The FAA publishes the current cycle and the next one only.

    ``Resolver.faa(cifp=folder)`` reads them."""
    from thrust.airac import (
        airac_code_from_date,
        effective_date_from_airac_code,
    )

    if airac is None:
        moment = pd.Timestamp("now", tz="utc") if when is None else when
        day = pd.Timestamp(moment).strftime("%Y-%m-%d")
        airac = airac_code_from_date(day)
    effective = date.fromisoformat(effective_date_from_airac_code(airac))
    target = Path(folder).expanduser() / cifp_file_name(effective)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    response = client.get(f"{_CIFP_BASE_URL}/{target.name}")
    response.raise_for_status()
    partial = target.with_suffix(".zip.part")
    partial.write_bytes(response.content)
    partial.replace(target)
    return target


def fetch_nasr(folder: str | Path, airac: str) -> Path:
    """The NASR subscription file of an AIRAC cycle, downloaded into the
    folder where the resolver looks for it (under its official name), by
    thrust (``download_nasr(folder, airac)``) when its bindings provide it,
    else by :func:`download_nasr`. ``FileNotFoundError`` when it cannot be
    downloaded."""
    import importlib

    root = Path(folder).expanduser()
    download: Any = None
    for module in ("thrust.airac", "thrust.core.airac"):
        try:
            download = getattr(importlib.import_module(module), "download_nasr")
            break
        except (ImportError, AttributeError):
            continue
    try:
        if download is not None:
            root.mkdir(parents=True, exist_ok=True)
            return Path(download(root.as_posix(), airac))
        return download_nasr(root, airac=airac)
    except Exception as exc:
        raise FileNotFoundError(
            f"The NASR subscription file of AIRAC {airac} is not in {root} "
            f"and could not be downloaded: {exc}"
        ) from exc


def download_faa_arcgis(folder: str | Path) -> list[Path]:
    """Download the layers of the FAA open data portal (ArcGIS) into a
    folder (``faa_airports.json``, ``faa_class_airspace.json``…), replacing
    the files there; ``Resolver.faa(arcgis=folder)`` reads them.

    From Python 3.14 (``compression.zstd``), the files are compressed with
    Zstandard (``faa_airports.json.zst``: 560 MB of airspaces of class
    become 116 MB), and the uncompressed files of the same layers removed;
    thrust reads both."""
    import sys

    root = Path(folder).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, dataset_id in ARCGIS_DATASETS.items():
        response = client.get(f"{_ARCGIS_BASE_URL}/{dataset_id}.geojson")
        response.raise_for_status()
        content = response.content
        if sys.version_info >= (3, 14):
            from compression import zstd

            target = root / f"{filename}.zst"
            content = zstd.compress(content, level=19)
        else:
            target = root / filename
        partial = target.with_name(f"{target.name}.part")
        partial.write_bytes(content)
        partial.replace(target)
        if target.name != filename:
            (root / filename).unlink(missing_ok=True)
        written.append(target)
    return written


def _nasr_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"No NASR subscription file: {path}")
    return path


class NasrAirportsProvider:
    def __init__(
        self,
        path: str | Path,
    ) -> None:
        """A NASR subscription file (``28DaySubscription_Effective_*.zip``),
        read at the first query."""
        self.requested_path = Path(path).expanduser()
        self.source = "faa_nasr"
        self.priority = 100
        self.kinds = ("airport",)
        self.name = f"nasr_airports:{self.requested_path.as_posix()}"
        try:
            from thrust.airports import NasrAirportsSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for NASR resolver source"
            ) from exc

        self._source_cls = NasrAirportsSource
        self._source: None | Any = None

    def _load_source(self) -> Any:
        if self._source is None:
            path = _nasr_file(self.requested_path)
            self._source = self._source_cls(path.as_posix())
        return self._source

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind is not None and kind != "airport":
            return []

        source = self._load_source()
        matches = source.resolve_airport(code.upper())
        return [
            ResolutionCandidate(
                code=(record.icao or record.iata or record.code),
                kind="airport",
                source=self.source,
                confidence=0.85,
                payload={
                    "name": record.name,
                    "iata": record.iata,
                    "icao": record.icao,
                    "latitude": record.latitude,
                    "longitude": record.longitude,
                    "altitude": record.altitude,
                    "country": record.country,
                },
            )
            for record in matches
        ]

    def to_dataframe(self) -> pd.DataFrame:
        source = self._load_source()
        rows = [record.to_dict() for record in source.list_airports()]
        return pd.DataFrame.from_records(rows)


class NasrNavpointsProvider:
    def __init__(
        self,
        path: str | Path,
    ) -> None:
        """A NASR subscription file (``28DaySubscription_Effective_*.zip``),
        read at the first query."""
        self.requested_path = Path(path).expanduser()
        self.source = "faa_nasr"
        self.priority = 100
        self.kinds: tuple[str, ...] = ("fix", "navaid")
        self.name = f"nasr_navpoints:{self.requested_path.as_posix()}"
        try:
            from thrust.navpoints import NasrNavpointsSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for NASR resolver source"
            ) from exc

        self._source_cls = NasrNavpointsSource
        self._source: None | Any = None

    def _load_source(self) -> Any:
        if self._source is None:
            path = _nasr_file(self.requested_path)
            self._source = self._source_cls(path.as_posix())
        return self._source

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "fix", "navaid"):
            return []

        source = self._load_source()
        matches = source.resolve_point(code.upper(), kind)
        return [
            ResolutionCandidate(
                code=record.code,
                kind=record.kind,
                source=self.source,
                confidence=0.85,
                payload={
                    "name": record.name,
                    "latitude": record.latitude,
                    "longitude": record.longitude,
                    "identifier": record.identifier,
                    "point_type": record.point_type,
                    "description": record.description,
                    "frequency": record.frequency,
                    "region": record.region,
                },
            )
            for record in matches
        ]

    def to_dataframe(self, kind: None | str = None) -> pd.DataFrame:
        source = self._load_source()
        rows = [record.to_dict() for record in source.list_points(kind)]
        return pd.DataFrame.from_records(rows)


class NasrAirwaysProvider:
    def __init__(
        self,
        path: str | Path,
    ) -> None:
        """A NASR subscription file (``28DaySubscription_Effective_*.zip``),
        read at the first query."""
        self.requested_path = Path(path).expanduser()
        self.source = "faa_nasr"
        self.priority = 100
        self.kinds = ("airway",)
        self.name = f"nasr_airways:{self.requested_path.as_posix()}"
        try:
            from thrust.airways import NasrAirwaysSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for NASR resolver source"
            ) from exc

        self._source_cls = NasrAirwaysSource
        self._source: None | Any = None

    def _load_source(self) -> Any:
        if self._source is None:
            path = _nasr_file(self.requested_path)
            self._source = self._source_cls(path.as_posix())
        return self._source

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "airway"):
            return []

        source = self._load_source()
        matches = source.resolve_airway(code.upper())
        return [
            ResolutionCandidate(
                code=record.name,
                kind="airway",
                source=self.source,
                confidence=0.85,
                payload={
                    "name": record.name,
                    "points": [
                        {
                            "code": point.code,
                            "raw_code": point.raw_code,
                            "kind": point.kind,
                            "latitude": point.latitude,
                            "longitude": point.longitude,
                        }
                        for point in record.points
                    ],
                },
            )
            for record in matches
        ]

    def to_dataframe(self) -> pd.DataFrame:
        source = self._load_source()
        rows = [record.to_dict() for record in source.list_airways()]
        return pd.DataFrame.from_records(rows)


class NasrAirspacesProvider:
    def __init__(
        self,
        path: str | Path,
    ) -> None:
        """A NASR subscription file (``28DaySubscription_Effective_*.zip``),
        read at the first query."""
        self.requested_path = Path(path).expanduser()
        self.source = "faa_nasr"
        self.priority = 100
        self.kinds = ("airspace",)
        self.name = f"nasr_airspaces:{self.requested_path.as_posix()}"
        try:
            from thrust.airspaces import NasrAirspacesSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for NASR airspace source"
            ) from exc

        self._source_cls = NasrAirspacesSource
        self._source: None | Any = None

    def _load_source(self) -> Any:
        if self._source is None:
            path = _nasr_file(self.requested_path)
            self._source = self._source_cls(path.as_posix())
        return self._source

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "airspace"):
            return []

        source = self._load_source()
        matches = source.resolve_airspace(code.upper())
        return [
            airspace_candidate(record, self.source, 0.92) for record in matches
        ]

    def to_dataframe(self) -> pd.DataFrame:
        source = self._load_source()
        return airspace_frame(source.list_airspaces(), self.source)


class FaaArcgisAirspacesProvider:
    """The layers of the FAA open data portal (ArcGIS) in a folder, as
    written by ``download_faa_arcgis()``: nothing is downloaded here."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.source = "faa_arcgis"
        self.priority = 95
        self.kinds: tuple[str, ...] = ("airspace",)
        self.name = f"faa_arcgis_airspaces:{self.path.as_posix()}"
        try:
            from thrust.airspaces import FaaAirspacesSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for FAA ArcGIS airspace source"
            ) from exc

        self._source_cls = FaaAirspacesSource
        self._source: None | Any = None

    def _load_source(self) -> Any:
        if self._source is None:
            if not self.path.is_dir():
                raise FileNotFoundError(
                    f"No FAA ArcGIS folder: {self.path} "
                    "(see download_faa_arcgis())"
                )
            self._source = self._source_cls(self.path.as_posix())
        return self._source

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "airspace"):
            return []

        source = self._load_source()
        matches = source.resolve_airspace(code.upper())
        return [
            airspace_candidate(record, self.source, 0.9) for record in matches
        ]

    def to_dataframe(self) -> pd.DataFrame:
        source = self._load_source()
        return airspace_frame(source.list_airspaces(), self.source)


class FaaArcgisNavpointsProvider(FaaArcgisAirspacesProvider):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.source = "faa_arcgis"
        self.priority = 95
        self.kinds: tuple[str, ...] = ("fix", "navaid")
        self.name = f"faa_arcgis_navpoints:{self.path.as_posix()}"
        try:
            from thrust.navpoints import FaaArcgisNavpointsSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for FAA ArcGIS navpoint source"
            ) from exc

        self._source_cls = FaaArcgisNavpointsSource
        self._source: None | Any = None

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "fix", "navaid"):
            return []

        source = self._load_source()
        matches = source.resolve_point(code.upper(), kind)
        return [
            ResolutionCandidate(
                code=record.code,
                kind=record.kind,
                source=self.source,
                confidence=0.88,
                payload={
                    "name": record.name,
                    "latitude": record.latitude,
                    "longitude": record.longitude,
                    "identifier": record.identifier,
                    "point_type": record.point_type,
                    "description": record.description,
                    "frequency": record.frequency,
                    "region": record.region,
                },
            )
            for record in matches
        ]

    def to_dataframe(self, kind: None | str = None) -> pd.DataFrame:
        source = self._load_source()
        rows = [record.to_dict() for record in source.list_points(kind)]
        return pd.DataFrame.from_records(rows)


class FaaArcgisAirwaysProvider(FaaArcgisAirspacesProvider):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.source = "faa_arcgis"
        self.priority = 95
        self.kinds = ("airway",)
        self.name = f"faa_arcgis_airways:{self.path.as_posix()}"
        try:
            from thrust.airways import FaaArcgisAirwaysSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for FAA ArcGIS airway source"
            ) from exc

        self._source_cls = FaaArcgisAirwaysSource
        self._source: None | Any = None

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "airway"):
            return []

        source = self._load_source()
        matches = source.resolve_airway(code.upper())
        return [
            ResolutionCandidate(
                code=record.name,
                kind="airway",
                source=self.source,
                confidence=0.88,
                payload={
                    "name": record.name,
                    "points": [
                        {
                            "code": point.code,
                            "raw_code": point.raw_code,
                            "kind": point.kind,
                            "latitude": point.latitude,
                            "longitude": point.longitude,
                        }
                        for point in record.points
                    ],
                },
            )
            for record in matches
        ]

    def to_dataframe(self) -> pd.DataFrame:
        source = self._load_source()
        rows = [record.to_dict() for record in source.list_airways()]
        return pd.DataFrame.from_records(rows)


class FaaArcgisAirportsProvider(FaaArcgisAirspacesProvider):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.source = "faa_arcgis"
        self.priority = 95
        self.kinds = ("airport",)
        self.name = f"faa_arcgis_airports:{self.path.as_posix()}"
        try:
            from thrust.airports import FaaArcgisAirportsSource
        except ImportError as exc:  # coverage: ignore
            raise RuntimeError(
                "thrust Python bindings are required for FAA ArcGIS airport source"
            ) from exc

        self._source_cls = FaaArcgisAirportsSource
        self._source: None | Any = None

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference
        del when

        if kind not in (None, "airport"):
            return []

        source = self._load_source()
        matches = source.resolve_airport(code.upper())
        return [
            ResolutionCandidate(
                code=(record.icao or record.iata or record.code),
                kind="airport",
                source=self.source,
                confidence=0.88,
                payload={
                    "name": record.name,
                    "iata": record.iata,
                    "icao": record.icao,
                    "latitude": record.latitude,
                    "longitude": record.longitude,
                    "altitude": record.altitude,
                    "country": record.country,
                },
            )
            for record in matches
        ]

    def to_dataframe(self) -> pd.DataFrame:
        source = self._load_source()
        rows = [record.to_dict() for record in source.list_airports()]
        return pd.DataFrame.from_records(rows)
