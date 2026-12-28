"""The SIDs and STARs of the sources which publish them, with their legs:

- EUROCONTROL AIXM: the legs with their vertical limits, without runway;
- EUROCONTROL DDR: the points only, without runway;
- FAA NASR: the points, the runways of the bodies, the transitions;
- aiploader (China, Japan…): the legs with all their attributes (path
  terminator, altitude and speed constraints, course, turn…), the runways;
- FAA CIFP (ARINC 424): the legs with all their attributes, the runways of
  the bodies, the transitions (before the NASR, which has the points only),
  and the approaches (``resolve(approach="I25L", airport="KLAX")``), the
  legs of their missed approach flagged ``missed``;
- X-Plane (``CIFP/<ICAO>.dat``, ARINC 424 too): the same, read by airport
  (an airport is needed), after the official sources.

The data sets of China in AIXM (eaipchina), of the SIA (France) and of the
open data portal of the FAA have none.

The procedures are resolved by thrust (``thrust.procedures``), with the same
rules for every source: all the variants matching a query are returned, the
resolver decides what an ambiguous query means.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..models import EntityKind, ResolutionCandidate

# national data, as published by each state
_CONFIDENCE = 0.9


def _thrust(name: str) -> Any:
    try:
        from thrust import procedures
    except ImportError as exc:  # coverage: ignore
        raise RuntimeError(
            "thrust>=0.4 is required for the SIDs and STARs"
        ) from exc
    return getattr(procedures, name)


def procedure_candidate(
    record: Any, source: str, confidence: float = _CONFIDENCE
) -> ResolutionCandidate:
    """A candidate for a procedure (a ``ProcedureRecord`` of thrust)."""
    kinds: dict[str, EntityKind] = {
        "SID": "sid",
        "STAR": "star",
        "APPROACH": "approach",
    }
    kind = kinds.get(record.kind, "star")
    return ResolutionCandidate(
        code=record.designator,
        kind=kind,
        source=source,
        confidence=confidence,
        payload={
            "database_designator": record.database_designator,
            "airport": record.airport,
            "runways": "/".join(record.runways) or None,
            "transition": record.transition,
            "legs": [leg.to_dict() for leg in record.legs],
            "record": record,
        },
    )


class _ProceduresProvider:
    """The procedures of a data set (see the module)."""

    # registered as such, without reading the data (see Resolver)
    procedures = True
    kinds: tuple[str, ...] = ("sid", "star", "approach")
    _class = ""
    _kind = "procedures"
    # of several sources of the same procedure, the highest first
    _priority = 100

    def __init__(self, *args: Any, source: str, **kwargs: Any) -> None:
        self.source = source
        self.priority = self._priority
        self.name = f"{source}_{self._kind}:" + ":".join(str(a) for a in args)
        self._source = _thrust(self._class)(*args, **kwargs)

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        del reference, when
        if kind not in ("sid", "star", "approach"):
            return []
        return self.resolve_procedure(code, kind=kind)

    def resolve_procedure(
        self,
        designator: str,
        *,
        kind: None | str = None,
        airport: None | str = None,
        runway: None | str = None,
        transition: None | str = None,
    ) -> list[ResolutionCandidate]:
        """All the procedures of a designator (``BOTPU3T``; as published,
        ``IDKEX5Y``, ``OSHIMA1A``, or of the navigation databases, ``IDKE5Y``,
        ``XAC1A``), of a kind (``sid``, ``star``, ``approach``), at an
        airport, for a runway (the procedures of unknown runways are kept),
        joined with a transition."""
        records = self._source.resolve_procedure(
            designator,
            kind=None if kind is None else kind.upper(),
            airport=airport,
            runway=runway,
            transition=transition,
        )
        return [procedure_candidate(r, self.source) for r in records]

    def to_dataframe(self, kind: None | str = None) -> pd.DataFrame:
        """The procedures, one per row, without their legs (their number)."""
        records = self._source.list_procedures(
            None if kind is None else kind.upper()
        )
        return pd.DataFrame.from_records(
            {
                "kind": r.kind,
                "designator": r.designator,
                "database_designator": r.database_designator,
                "airport": r.airport,
                "runways": "/".join(r.runways) or None,
                "transition": r.transition,
                "legs": len(r.legs),
            }
            for r in records
        )


class AIXMProceduresProvider(_ProceduresProvider):
    _class = "AixmProceduresSource"

    def __init__(
        self, path: str | Path, source: str = "eurocontrol_aixm"
    ) -> None:
        super().__init__(Path(path).expanduser().as_posix(), source=source)


class DDRProceduresProvider(_ProceduresProvider):
    _class = "DdrProceduresSource"
    # after the AIXM data
    _priority = 90

    def __init__(self, path: str | Path) -> None:
        super().__init__(
            Path(path).expanduser().as_posix(), source="eurocontrol_ddr"
        )


class NasrProceduresProvider(_ProceduresProvider):
    _class = "NasrProceduresSource"

    def __init__(self, path: str | Path) -> None:
        super().__init__(Path(path).expanduser().as_posix(), source="faa_nasr")


class AiploaderProceduresProvider(_ProceduresProvider):
    _class = "AiploaderProceduresSource"

    def __init__(
        self,
        root: str | Path,
        when: None | str = None,
        *,
        country: None | str = None,
    ) -> None:
        source = "aiploader" if country is None else f"aiploader_{country}"
        super().__init__(
            Path(root).expanduser().as_posix(),
            when,
            source=source,
            country=country,
        )


class CifpProceduresProvider(_ProceduresProvider):
    """The SIDs and STARs of the CIFP of the FAA (``CIFP_YYMMDD.zip``)."""

    _class = "CifpProceduresSource"
    # the legs with their attributes: before the points of the NASR
    _priority = 110

    def __init__(self, path: str | Path) -> None:
        super().__init__(Path(path).expanduser().as_posix(), source="faa_cifp")


class XPlaneProceduresProvider:
    """The SIDs, STARs and approaches of the navigation data of X-Plane (a
    folder or a zip archive, ``CIFP/<ICAO>.dat``), read by airport; without
    airport, those of the airports having a procedure of the designator
    (from an index of all the files, built on first use). An open source:
    after the official ones."""

    procedures = True
    kinds: tuple[str, ...] = ("sid", "star", "approach")
    _priority = 50
    # no code resolved (resolve() gives nothing): not read for a code
    resolves_codes = False

    def __init__(self, path: str | Path) -> None:
        from thrust.xplane import XPlaneNavdata

        self.source = "xplane"
        self.priority = self._priority
        self.name = f"xplane_procedures:{path}"
        self._navdata = XPlaneNavdata(Path(path).expanduser().as_posix())

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]:
        # by airport only: see resolve_procedure()
        del code, kind, reference, when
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
        """The procedures of a designator, as
        :meth:`_ProceduresProvider.resolve_procedure`."""
        records = self._navdata.resolve_procedure(
            designator,
            airport,
            kind=None if kind is None else kind.upper(),
            runway=runway,
            transition=transition,
        )
        return [procedure_candidate(r, self.source) for r in records]

    def to_dataframe(
        self, kind: None | str = None, airport: None | str = None
    ) -> pd.DataFrame:
        """The procedures of an airport, one per row, without their legs
        (their number); without airport, the airports with procedures."""
        if airport is None:
            return pd.DataFrame({"airport": self._navdata.cifp_airports()})
        records = self._navdata.list_procedures(
            airport, None if kind is None else kind.upper()
        )
        return pd.DataFrame.from_records(
            {
                "kind": r.kind,
                "designator": r.designator,
                "database_designator": r.database_designator,
                "airport": r.airport,
                "runways": "/".join(r.runways) or None,
                "transition": r.transition,
                "legs": len(r.legs),
            }
            for r in records
        )
