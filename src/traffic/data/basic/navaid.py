# ruff: noqa: E501

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Iterator

import pandas as pd

from ...core.mixins import GeoDBMixin
from ...core.structure import Navaid

_log = logging.getLogger(__name__)

#: The types of the navaids read, by row code of ``earth_nav.dat`` (13, a
#: DME alone in X-Plane, is labelled TACAN as it always was in traffic).
ROW_CODES = {2: "NDB", 3: "VOR", 4: "ILS", 6: "GS", 12: "DME", 13: "TACAN"}


def xplane_path() -> tuple[Path, None | str]:
    """The X-Plane navigation data (a folder or a zip archive), and its
    AIRAC cycle.

    With a section ``[airac.xplane]`` in the configuration file (see
    :mod:`traffic.data.resolver.airac`), the latest cycle of its ``root``
    folder or of the cycles given one by one (``1901 = ...``)::

        [airac.xplane]
        root = ~/Documents/data/airac/xplane/

    with archives such as ``xplane11_native_1901.zip`` or
    ``xplane12-native-2613-r1.zip``. Each cycle holds ``earth_fix.dat``, ``earth_nav.dat``, ``earth_awy.dat``.
    Otherwise, the files bundled with traffic (June 2024, no cycle).
    """
    from ... import config
    from ..resolver.airac import read_config, select_cycle

    entry = read_config(config).get("xplane")
    cycles = entry.all() if entry is not None else {}
    if cycles:
        cycle, path, _ = select_cycle(cycles, None, None)
        return path, cycle
    return Path(__file__).parent.parent / "navdata", None


class Navaids(GeoDBMixin):
    """
    `VOR <https://en.wikipedia.org/wiki/VHF_omnidirectional_range>`_, `DME
    <https://en.wikipedia.org/wiki/Distance_measuring_equipment>`_ and `NDB
    <https://en.wikipedia.org/wiki/Non-directional_beacon>`_ are short-range
    radio navigation systems for aircraft.  They help aircraft with a receiving
    unit to determine their position and stay on course.

    The first airways were designed after the locations of these beacons. Recent
    progress in GNSS systems helped define more positions by their latitudes and
    longitudes, referred to as FIX.

    - Read more about `navigational beacons
      <https://aerosavvy.com/navigation-name-nonsense/>`_ and how FIX names are
      decided.

    - Read more about `calibration <scenarios/calibration.html>`_ of such
      equipment.

    A (deprecated) database of world navigational beacons is available as:

    >>> from traffic.data import navaids


    Any navigational beacon can be accessed by the bracket notation:

    >>> navaids['NARAK']
    Navaid('NARAK', type='FIX', latitude=44.29527778, longitude=1.74888889)


    """

    cache_path: Path
    alternatives: ClassVar[dict[str, "Navaids"]] = dict()
    name: str = "default"
    priority: int = 0

    def __init__(self, data: None | pd.DataFrame = None) -> None:
        self._data: None | pd.DataFrame = data
        # a selection of points (an extent), not the data loaded later by the
        # X-Plane provider, which must not bypass the resolver
        self._local = data is not None
        self._resolver_source: None | str = None
        if self.name not in Navaids.alternatives:
            Navaids.alternatives[self.name] = self

    def source(self, source: str) -> "Navaids":
        clone = self.__class__(self._data)
        clone._extent = self._extent
        clone._resolver_source = source
        return clone

    @property
    def available(self) -> bool:
        return True

    @property
    def cache_file(self) -> Path:
        """The cache of the navaids: one per AIRAC cycle of the configured
        X-Plane data, else the one of the files bundled with traffic."""
        _, cycle = xplane_path()
        name = "traffic_navaid" if cycle is None else f"xplane_navaid_{cycle}"
        return self.cache_path / f"{name}.parquet"

    def parse_data(self) -> None:  # coverage: ignore
        """Read the X-Plane navigation data (see :func:`xplane_path`) with
        thrust: the fixes, and the NDB, VOR, ILS, GS, DME and TACAN (row
        codes 2, 3, 4, 6, 12 and 13) navaids."""
        from thrust.xplane import XPlaneNavdata

        path, _ = xplane_path()
        navdata = XPlaneNavdata(str(path))
        nan = float("nan")
        rows: list[tuple[Any, ...]] = [
            (
                p.identifier,
                "FIX",
                p.latitude,
                p.longitude,
                nan,
                None,
                None,
                None,
            )
            for p in navdata.list_points("fix")
        ]
        for n in navdata.list_navaids():
            wptype = ROW_CODES.get(n.row_code)
            if wptype is None:
                continue
            magnetic = wptype in ("VOR", "NDB", "ILS", "GS")
            rows.append(
                (
                    n.ident,
                    wptype,
                    n.latitude,
                    n.longitude,
                    n.elevation,
                    n.frequency,
                    n.variation if magnetic else None,
                    n.name.upper(),
                )
            )

        self._data = pd.DataFrame.from_records(
            rows,
            columns=[
                "name",
                "type",
                "latitude",
                "longitude",
                "altitude",
                "frequency",
                "magnetic_variation",
                "description",
            ],
        )

        self._data.to_parquet(self.cache_file)

    @property
    def data(self) -> pd.DataFrame:
        if self._resolver_source is not None:
            from .. import resolver

            nav = resolver.data(source=self._resolver_source, kind="navaid")
            fix = resolver.data(source=self._resolver_source, kind="fix")
            frame = pd.concat(
                [x for x in [nav, fix] if not x.empty],
                ignore_index=True,
            )
            if frame.empty:
                raise RuntimeError(
                    f"No navaid/fix data found for source {self._resolver_source}"
                )

            frame = frame.rename(
                columns={
                    "code": "name",
                    "kind": "type",
                }
            )
            if "type" in frame.columns:
                frame["type"] = frame["type"].str.upper()
            if "altitude" not in frame.columns:
                frame["altitude"] = 0.0
            if "frequency" not in frame.columns:
                frame["frequency"] = None
            if "magnetic_variation" not in frame.columns:
                frame["magnetic_variation"] = None
            if "description" not in frame.columns:
                frame["description"] = None
            return frame

        if self._data is not None:
            return self._data

        if not self.cache_file.exists():
            self.parse_data()
        else:
            _log.info("Loading navaid database")
            self._data = pd.read_parquet(self.cache_file)

        if self._data is not None:
            self._data = self._data.rename(
                columns=dict(alt="altitude", lat="latitude", lon="longitude")
            )
        assert self._data is not None
        return self._data

    @lru_cache()
    def __getitem__(self, key: str | tuple[str, tuple[float, float]]) -> Navaid:
        if isinstance(key, tuple):
            name, reference = key
        else:
            name = key
            reference = None
        return self.get(
            name,
            reference=reference,
            source=self._resolver_source,
        )

    def global_get(self, name: str) -> Navaid:
        _log.warning("Use .get() function instead", DeprecationWarning)
        return self.get(name)

    def get(
        self,
        name: str,
        reference: None | tuple[float, float] = None,
        source: None | str = None,
        kind: None | str = None,
        when: None | str | pd.Timestamp = None,
        **kwargs: Any,
    ) -> Navaid:
        """Search for a navaid/fix through the resolver.

        Objects backed by an explicit local DataFrame, such as an extent
        selection or a dataset-specific waypoint collection, are resolved
        locally. Explicit ``source`` selections continue to use the resolver.

        >>> from traffic.data import navaids


        >>> navaids.get("ZUE")  # doctest: +SKIP
        Navaid('ZUE', type='NDB', latitude=30.9, longitude=20.068, altitude=0.0, description='ZUEITINA NDB', frequency='369.0kHz')


        >>> navaids.extent("Switzerland").get("ZUE")  # doctest: +SKIP
        Navaid('ZUE', type='VOR', latitude=47.592, longitude=8.817, altitude=1730.0, description='ZURICH EAST VOR-DME', frequency='110.05MHz')

        """
        selected_source = (
            source if source is not None else self._resolver_source
        )

        if selected_source is None and self._local and self._data is not None:
            upper = name.upper()
            matches = self._data[
                (self._data["description"] == upper)
                | (self._data["name"] == upper)
            ].copy()
            if kind == "fix":
                matches = matches[matches["type"].str.upper() == "FIX"]
            elif kind == "navaid":
                matches = matches[matches["type"].str.upper() != "FIX"]
            if matches.empty:
                raise AttributeError(f"Point {name} not found")
            if reference is not None and len(matches) > 1:
                matches = matches.assign(
                    _distance=(
                        (matches.latitude - reference[0]) ** 2
                        + (matches.longitude - reference[1]) ** 2
                    )
                ).sort_values("_distance")
            payload = matches.iloc[0].drop(
                labels=["_distance"], errors="ignore"
            )
            data = payload.to_dict()
            data.pop("id", None)
            data.setdefault("altitude", 0.0)
            data.setdefault("frequency", None)
            data.setdefault("magnetic_variation", None)
            data.setdefault("description", None)
            return Navaid(**data)

        from .. import resolver

        if kind in ("fix", "navaid"):
            result = resolver.resolve(
                source=selected_source,
                kind=kind,  # type: ignore[arg-type]
                code=name,
                reference=reference,
                when=when,
                **kwargs,
            )
        else:
            nav = resolver.resolve(
                navaid=name,
                source=selected_source,
                reference=reference,
                when=when,
                **kwargs,
            )
            fix = resolver.resolve(
                fix=name,
                source=selected_source,
                reference=reference,
                when=when,
                **kwargs,
            )
            candidates = [
                c for c in [nav.selected, fix.selected] if c is not None
            ]
            if len(candidates) == 0:
                result = nav
            else:
                from ..resolver.core import _rank

                # the closest to the reference, if any (NEEKO of the North
                # Atlantic Tracks, not the fix of Texas)
                best = _rank(candidates, reference)[0]
                result = resolver.resolve(
                    code=best.code,
                    source=best.source,
                    kind=best.kind,
                    reference=reference,
                    when=when,
                    **kwargs,
                )

        candidate = result.selected
        if candidate is None:
            raise AttributeError(f"Point {name} not found")

        payload = candidate.payload
        lat, lon = payload.get("latitude"), payload.get("longitude")
        if selected_source is None and lat is not None and lon is not None:
            from ..resolver.core import completed

            # the fields missing in the best candidate (the frequency of the
            # navaids of EUROCONTROL), from the other sources at the same place
            others = resolver.resolve(
                code=candidate.code,
                kind=candidate.kind,
                reference=(float(lat), float(lon)),
                **kwargs,
            )
            payload = completed(
                candidate,
                [c for c in (others.selected, *others.alternatives) if c],
                ("altitude", "frequency", "description"),
            )
        navaid_name = str(candidate.code)
        navaid_type = (
            str(
                payload.get("point_type")
                or payload.get("type")
                or ("FIX" if candidate.kind == "fix" else candidate.kind)
            )
            .upper()
            .replace("_", "-")
        )
        description = payload.get("description")
        if description is None and payload.get("region") is not None:
            description = f"{navaid_name} {payload.get('region')}"

        frequency = payload.get("frequency")
        frequency_float = float(frequency) if frequency is not None else None

        return Navaid(
            navaid_name,
            "FIX" if candidate.kind == "fix" else navaid_type,
            float(payload.get("latitude") or 0.0),
            float(payload.get("longitude") or 0.0),
            float(payload.get("altitude") or 0.0),
            frequency_float,
            None,
            str(description) if description is not None else None,
        )

    def get_fix(
        self,
        name: str,
        source: None | str = None,
        when: None | str | pd.Timestamp = None,
        **kwargs: Any,
    ) -> Navaid:
        return self.get(name, source=source, kind="fix", when=when, **kwargs)

    def get_navaid(
        self,
        name: str,
        source: None | str = None,
        when: None | str | pd.Timestamp = None,
        **kwargs: Any,
    ) -> Navaid:
        return self.get(name, source=source, kind="navaid", when=when, **kwargs)

    def __iter__(self) -> Iterator[Navaid]:
        for _, x in self.data.iterrows():
            yield Navaid(**x)

    def search(self, name: str) -> "Navaids":
        """
        Selects the subset of airways matching name in the name or description
        field.

        !!! warning
            The same name may match several navigational beacons in the world.
            Use the extent() method to limit the search to an area of interest.

        >>> navaids.search("ZUE")  # doctest: +SKIP
          name   type   latitude   longitude   altitude   frequency   description
         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
          ZUE    NDB    30.9       20.07       0          369         ZUEITINA NDB
          ZUE    VOR    47.59      8.818       1730       110         ZURICH EAST VOR-DME
          ZUE    DME    47.59      8.818       1730       110         ZURICH EAST VOR-DME

        >>> navaids.extent("Switzerland").search("ZUE")  # doctest: +SKIP
          name   type   latitude   longitude   altitude   frequency   description
         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
          ZUE    VOR    47.59      8.818       1730       110         ZURICH EAST VOR-DME
          ZUE    DME    47.59      8.818       1730       110         ZURICH EAST VOR-DME
        """
        return self.__class__(
            self.data.query(
                "description == @name.upper() or name == @name.upper()"
            )
        )
