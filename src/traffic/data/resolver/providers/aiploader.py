"""Airports, points, ATS routes and airspaces of the archives written by
aiploader (``<root>/<region>/<country>/<date>.tar.zst``), from national AIPs
which are not published in AIXM (Japan, Korea, Kazakhstan…), or from other
exports of them (the airspaces of France)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pandas as pd

from ..models import EntityKind, ResolutionCandidate
from .airspaces import airspace_candidate, airspace_frame

# national data, as published by each state
_CONFIDENCE = 0.9


def _thrust(module: str, name: str) -> Any:
    try:
        return getattr(importlib.import_module(f"thrust.{module}"), name)
    except (ImportError, AttributeError) as exc:  # coverage: ignore
        raise RuntimeError(
            f"thrust>=0.4 is required for aiploader archives ({name})"
        ) from exc


class _AiploaderProvider:
    kinds: tuple[str, ...] = ()
    _kind = ""
    _class = ("", "")

    def __init__(
        self,
        root: str | Path,
        when: None | str = None,
        *,
        country: None | str = None,
    ) -> None:
        """The archives of all the countries in ``root``, or of one
        (``country``, the name of its folder): the source is then
        ``aiploader_<country>``."""
        self.root = Path(root).expanduser()
        self.when = when
        self.country = country
        self.source = "aiploader" if country is None else f"aiploader_{country}"
        self.priority = 100
        self.name = f"{self.source}_{self._kind}:{self.root.as_posix()}:{when}"
        source = _thrust(*self._class)
        try:
            self._source = (
                source(self.root.as_posix(), when)
                if country is None
                else source(self.root.as_posix(), when, country=country)
            )
        except TypeError as exc:  # coverage: ignore
            raise RuntimeError(
                f"thrust>=0.4 is required for aiploader archives ({exc})"
            ) from exc


class AiploaderAirportsProvider(_AiploaderProvider):
    kinds = ("airport",)
    _kind = "airports"
    _class = ("airports", "AiploaderAirportsSource")

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference, when
        if kind not in (None, "airport"):
            return []
        return [
            ResolutionCandidate(
                code=record.icao or record.code,
                kind="airport",
                source=self.source,
                confidence=_CONFIDENCE,
                payload={
                    "name": record.name,
                    "iata": record.iata,
                    "icao": record.icao,
                    "latitude": record.latitude,
                    "longitude": record.longitude,
                    "country": record.country,
                },
            )
            for record in self._source.resolve_airport(code.upper())
        ]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame.from_records(
            [record.to_dict() for record in self._source.list_airports()]
        )


class AiploaderNavpointsProvider(_AiploaderProvider):
    kinds = ("fix", "navaid")
    _kind = "navpoints"
    _class = ("navpoints", "AiploaderNavpointsSource")

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference, when
        if kind not in (None, "fix", "navaid"):
            return []
        return [
            ResolutionCandidate(
                code=record.code,
                kind=record.kind,
                source=self.source,
                confidence=_CONFIDENCE,
                payload={
                    "name": record.name,
                    "latitude": record.latitude,
                    "longitude": record.longitude,
                    "identifier": record.identifier,
                    "point_type": record.point_type,
                    "region": record.region,
                },
            )
            for record in self._source.resolve_point(code.upper(), kind)
        ]

    def to_dataframe(self, kind: None | str = None) -> pd.DataFrame:
        return pd.DataFrame.from_records(
            [record.to_dict() for record in self._source.list_points(kind)]
        )


class AiploaderAirwaysProvider(_AiploaderProvider):
    kinds = ("airway",)
    _kind = "airways"
    _class = ("airways", "AiploaderAirwaysSource")

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference, when
        if kind not in (None, "airway"):
            return []
        return [
            ResolutionCandidate(
                code=record.name,
                kind="airway",
                source=self.source,
                confidence=_CONFIDENCE,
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
            for record in self._source.resolve_airway(code.upper())
        ]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame.from_records(
            [
                {
                    "name": record.name,
                    "points": [point.code for point in record.points],
                    "source": record.source,
                }
                for record in self._source.list_airways()
            ]
        )


class AiploaderAirspacesProvider(_AiploaderProvider):
    """The airspaces (France): one candidate per volume, as the AIXM
    sources, with its limits in flight levels (``None`` for ``UNL``)."""

    kinds = ("airspace",)
    _kind = "airspaces"
    _class = ("airspaces", "AiploaderAirspacesSource")
    _names: None | dict[str, list[Any]] = None

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference, when
        if kind not in (None, "airspace"):
            return []
        # by designator (LFBOFS1), or by type and name (SIV TOULOUSE): all
        # the volumes of all the airspaces of this name
        key = code.upper()
        records = self._source.resolve_airspace(key)
        if not records:
            records = self._by_name().get(" ".join(key.split()), [])
        return [
            airspace_candidate(record, self.source, _CONFIDENCE)
            for record in records
        ]

    def _by_name(self) -> dict[str, list[Any]]:
        """The volumes, by type and name of their airspace (``SIV
        TOULOUSE``, ``CTR BLAGNAC``)."""
        if self._names is None:
            self._names = {}
            for record in self._source.list_airspaces():
                if record.type_ and record.name:
                    key = f"{record.type_} {record.name}".upper()
                    self._names.setdefault(key, []).append(record)
        return self._names

    def to_dataframe(self) -> pd.DataFrame:
        # one row per volume
        return airspace_frame(self._source.list_airspaces(), self.source)
