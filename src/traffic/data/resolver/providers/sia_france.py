"""Aerodromes, points, ATS routes and airspaces of the export of the
database of the SIA (France), read by thrust as it is published
(``export_xml_bd_sia_<date>-v<NN>.zip``, AIXM 4.5).

The providers take the zip file, or a folder of exports (in it, or one
sub-folder per cycle: ``<root>/20261126/export_xml_bd_sia_2026-11-26-v03.zip``)
with the export in effect at ``when`` (the latest one if None); of several
versions of an export, the highest one is read. The four providers of an
export read it once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .aiploader import (
    AiploaderAirportsProvider,
    AiploaderAirspacesProvider,
    AiploaderAirwaysProvider,
    AiploaderNavpointsProvider,
    _thrust,
)

#: The label of the source
SOURCE = "aixm_france"


class _SiaFranceProvider:
    _kind = ""
    _class = ("", "")

    def __init__(
        self,
        path: str | Path,
        when: None | str | pd.Timestamp = None,
        source: str = SOURCE,
    ) -> None:
        self.root = Path(path).expanduser()
        self.when = when
        self.country = None
        self.source = source
        self.priority = 100
        self.name = f"{source}_{self._kind}:{self.root.as_posix()}:{when}"
        source = _thrust(*self._class)
        moment: Any = None if when is None else pd.Timestamp(when).isoformat()
        self._source = source(self.root.as_posix(), moment)


class SiaFranceAirportsProvider(_SiaFranceProvider, AiploaderAirportsProvider):
    _kind = "airports"
    _class = ("airports", "SiaFranceAirportsSource")


class SiaFranceNavpointsProvider(
    _SiaFranceProvider, AiploaderNavpointsProvider
):
    _kind = "navpoints"
    _class = ("navpoints", "SiaFranceNavpointsSource")


class SiaFranceAirwaysProvider(_SiaFranceProvider, AiploaderAirwaysProvider):
    _kind = "airways"
    _class = ("airways", "SiaFranceAirwaysSource")


class SiaFranceAirspacesProvider(
    _SiaFranceProvider, AiploaderAirspacesProvider
):
    """The airspaces: one candidate per volume, by designator (``LFBO``:
    the CTR and the TMA), or by type and name (``SIV TOULOUSE``). The
    airspaces defined by a point only (model flying, parachuting…) have a
    ``point`` and no coordinates."""

    _kind = "airspaces"
    _class = ("airspaces", "SiaFranceAirspacesSource")
