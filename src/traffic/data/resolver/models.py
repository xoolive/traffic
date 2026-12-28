from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import pandas as pd

EntityKind = Literal[
    "airport",
    "navaid",
    "fix",
    "airway",
    "sid",
    "star",
    "approach",
    "airspace",
]


@dataclass(frozen=True)
class ResolverSource:
    family: Literal[
        "eurocontrol",
        "eaipchina",
        "open_aixm",
        "sia_france",
        "faa",
        "aiploader",
        "xplane",
        "other",
    ]
    label: str
    path: None | str = None
    airac: None | str = None
    # the first day of the data (YYYY-MM-DD)
    effective: None | str = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolutionCandidate:
    code: str
    kind: EntityKind
    source: str
    confidence: float
    valid_from: None | pd.Timestamp = None
    valid_to: None | pd.Timestamp = None
    payload: dict[str, Any] = field(default_factory=dict)
    # the AIRAC cycle of the data set of the candidate, if any
    airac: None | str = None


@dataclass(frozen=True)
class ResolutionResult:
    query: str
    kind: None | EntityKind
    selected: None | ResolutionCandidate
    alternatives: tuple[ResolutionCandidate, ...] = tuple()
    reason: None | str = None

    def to_frame(self) -> pd.DataFrame:
        """The selected candidate, then the alternatives, one per row: their
        source, confidence and payload (the number of points of an
        airway, of legs of a procedure), without the columns empty for all
        of them."""
        candidates = ([self.selected] if self.selected else []) + list(
            self.alternatives
        )
        return pd.DataFrame(
            {
                "source": c.source,
                "airac": c.airac,
                "confidence": c.confidence,
                **{
                    key: len(value)
                    if isinstance(value, list | tuple)
                    else value
                    for key, value in c.payload.items()
                    if key != "record"  # a procedure, see `procedure`
                },
            }
            for c in candidates
        ).dropna(axis=1, how="all")

    @property
    def procedure(self) -> Any:
        """The SID, STAR or approach selected (``resolve(sid=...)``), with
        the attributes of its legs; None for other kinds. A procedure found
        in no source raises a ``LookupError`` with the reason."""
        if self.selected is None:
            if self.kind in ("sid", "star", "approach"):
                raise LookupError(
                    self.reason
                    or f"No {self.kind.upper()} {self.query} in the sources"
                )
            return None
        if "record" not in self.selected.payload:
            return None
        from .procedure import Procedure

        return Procedure.from_candidate(self.selected)


class ResolverProvider(Protocol):
    source: str
    name: str
    priority: int

    def resolve(
        self,
        code: str,
        *,
        kind: None | EntityKind = None,
        reference: None | tuple[float, float] = None,
        when: None | pd.Timestamp = None,
    ) -> list[ResolutionCandidate]: ...


def row_payload(row: pd.Series) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in row.to_dict().items():
        if pd.isna(value):
            payload[key] = None
        else:
            payload[key] = value
    return payload
