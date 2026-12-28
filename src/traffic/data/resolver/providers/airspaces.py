"""The airspaces of all the sources, with one convention for their limits.

Each source gives its airspaces as records of thrust (``AirspaceRecord``),
one per volume, with limits in flight levels (hundreds of feet) or
``None``. In traffic, the limits of a volume are always numbers, in flight
levels:

- a lower limit at the ground (``GND``, ``SFC``), or not given, is 0: a
  volume without lower limit is taken from the ground, as a conservative
  choice (``unary_union_with_alt`` then keeps it);
- an upper limit without limit (``UNL``, ``FL999`` in the DDR files), or
  not given, is ``inf``.

Heights above the surface are counted as altitudes by the sources.

A volume has a polygon (``coordinates``, as (longitude, latitude)), or for
an airspace defined by a point only (model flying, parachuting… in the
export of the SIA), no coordinates but a ``point`` (longitude, latitude)
and a ``radius`` in metres when published (else ``None``).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import pandas as pd

from ..models import ResolutionCandidate

#: An upper limit at or above this flight level is unlimited (FL999)
UNLIMITED = 999.0


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def lower_level(value: Any) -> float:
    """A lower limit in flight levels: 0 at the ground or when missing."""
    return 0.0 if _missing(value) else float(value)


def upper_level(value: Any) -> float:
    """An upper limit in flight levels: ``inf`` when unlimited or missing."""
    if _missing(value) or float(value) >= UNLIMITED:
        return math.inf
    return float(value)


def airspace_candidate(
    record: Any, source: str, confidence: float
) -> ResolutionCandidate:
    """The candidate of a volume of an airspace (an ``AirspaceRecord``)."""
    return ResolutionCandidate(
        code=record.designator,
        kind="airspace",
        source=source,
        confidence=confidence,
        payload={
            "designator": record.designator,
            "name": record.name,
            "type": record.type_,
            "lower": lower_level(record.lower),
            "upper": upper_level(record.upper),
            "coordinates": record.coordinates,
            "point": getattr(record, "point", None),
            "radius": getattr(record, "radius", None),
        },
    )


COLUMNS = [
    "designator",
    "name",
    "type",
    "lower",
    "upper",
    "coordinates",
    "point",
    "radius",
]


def airspace_frame(records: Iterable[Any], source: str) -> pd.DataFrame:
    """The volumes of the airspaces (``AirspaceRecord``), one per row, with
    the same columns for all the sources and their limits as above."""
    frame = pd.DataFrame.from_records(
        [record.to_dict() for record in records], columns=COLUMNS
    )
    frame["lower"] = frame["lower"].map(lower_level).astype(float)
    frame["upper"] = frame["upper"].map(upper_level).astype(float)
    return frame.assign(source=source)
