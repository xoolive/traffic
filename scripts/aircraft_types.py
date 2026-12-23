"""Generates the table of the description of aircraft types.

ICAO Doc 8643 describes each aircraft type designator (the ``typecode``
column of the aircraft database, e.g. ``A320``) with a three-character code
(e.g. ``L2J``):

- the category of aircraft: L (landplane), S (seaplane), A (amphibian),
  G (gyrocopter), H (helicopter), T (tiltrotor);
- the number of engines: 1 to 8, or C for coupled engines driving a single
  propeller;
- the type of engines: J (jet), T (turboprop or turboshaft), P (piston),
  E (electric), R (rocket).

The ICAO table may not be redistributed, but the OpenSky aircraft database
carries the same description for each aircraft (``icaoaircrafttype``
column). The description only depends on the type designator: in December
2026, out of 428,767 aircraft with both columns, 99.999% share the most
frequent description of their type designator (the others are typing
errors).

This script writes the most frequent description of each type designator in
the OpenSky aircraft database (downloaded if necessary) to
``src/traffic/data/basic/aircraft_types.csv``, used by
``Aircraft.enrich_type()`` and ``Traffic.enrich_type()``:

    uv run python scripts/aircraft_types.py

Contributed by Miguel Pinto (#584), for issue #176.
"""

from __future__ import annotations

import pandas as pd
from traffic.data import aircraft
from traffic.data.basic.aircraft import TYPE_PATTERN, aircraft_types_path


def generate(opensky_db: pd.DataFrame) -> pd.DataFrame:
    """The most frequent description of each type designator."""
    df = opensky_db[["typecode", "icaoaircrafttype"]].dropna()
    df = df[
        (df.typecode.str.strip() != "")
        & df.icaoaircrafttype.str.fullmatch(TYPE_PATTERN)
    ]
    return (
        df.groupby("typecode")
        .icaoaircrafttype.agg(lambda s: s.value_counts().index[0])
        .rename("type_description")
        .reset_index()
        .sort_values("typecode")
    )


if __name__ == "__main__":
    table = generate(aircraft.opensky_db)
    table.to_csv(aircraft_types_path, index=False)
    print(f"{len(table)} type designators written to {aircraft_types_path}")
