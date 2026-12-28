from __future__ import annotations

from typing import Any

import pandas as pd
from shapely import make_valid
from shapely.geometry import Polygon

from ...core.airspace import Airspace, ExtrudedPolygon, unary_union_with_alt
from ..resolver.providers.airspaces import lower_level, upper_level


def _polygons(volume: dict[str, Any]) -> list[Polygon]:
    """The polygons of a volume: its ring, made valid if it crosses itself
    (``shapely.make_valid``: all its parts are kept); or for an airspace
    defined by a point and a radius, a circle (72 points). None for a
    volume without area (a point without radius, a line)."""
    coords = volume.get("coordinates") or []
    if len(coords) < 3:
        point, radius = volume.get("point"), volume.get("radius")
        if point is None or not radius:
            return []
        from pyproj import Geod

        lon, lat = point
        angles = [5.0 * i for i in range(72)]
        lons, lats, _ = Geod(ellps="WGS84").fwd(
            [lon] * 72, [lat] * 72, angles, [radius] * 72
        )
        coords = list(zip(lons, lats))
    polygon = Polygon(coords)
    if polygon.is_valid:
        return [] if polygon.is_empty else [polygon]
    valid = make_valid(polygon)
    parts = getattr(valid, "geoms", [valid])
    return [p for p in parts if p.geom_type == "Polygon" and not p.is_empty]


def _type(candidate: Any) -> str:
    return str(candidate.payload.get("type") or "").upper()


def _types(candidates: list[Any]) -> dict[str, list[str]]:
    """The types of the candidates, with the names of their airspaces."""
    types: dict[str, list[str]] = {}
    for candidate in candidates:
        kind = _type(candidate)
        if not kind:
            continue
        names = types.setdefault(kind, [])
        name = candidate.payload.get("name")
        if name and name not in names:
            names.append(str(name))
    return dict(sorted(types.items()))


def _names(candidates: list[Any]) -> list[str]:
    return [
        str(c.payload.get("name")) for c in candidates if c.payload.get("name")
    ]


def _of_type(candidates: list[Any], wanted: str) -> list[Any]:
    """The candidates of a type: exactly, or else containing it."""
    query = wanted.strip().upper()
    exact = [c for c in candidates if _type(c) == query]
    return exact or [c for c in candidates if query in _type(c)]


class Airspaces:
    def __init__(
        self,
        source: None | str = None,
        airspace_type: None | str = None,
        search_text: None | str = None,
    ) -> None:
        self._resolver_source = source
        self._airspace_type = airspace_type
        self._search_text = search_text

    def _clone(
        self,
        *,
        source: None | str = None,
        airspace_type: None | str = None,
        search_text: None | str = None,
    ) -> "Airspaces":
        return Airspaces(
            source=self._resolver_source if source is None else source,
            airspace_type=(
                self._airspace_type if airspace_type is None else airspace_type
            ),
            search_text=(
                self._search_text if search_text is None else search_text
            ),
        )

    def source(self, source: str) -> "Airspaces":
        return self._clone(source=source)

    def type(self, name: str) -> "Airspaces":
        return self._clone(airspace_type=name)

    @property
    def fra(self) -> "Airspaces":
        return self._clone(airspace_type="fra")

    def search(self, name: str) -> "Airspaces":
        return self._clone(search_text=name)

    @staticmethod
    def _type_mask(frame: pd.DataFrame, name: str) -> pd.Series:
        query = name.strip().upper()
        if query == "FRA" and {"designator", "type"} <= set(frame.columns):
            # in AIXM, the free route areas are restricted airspaces (RAS)
            # or groups of them (AUAG) named after FRA (EYFRA, LITHUANIA
            # FREE ROUTE AIRSPACE), not the airspaces outside them (EPNFRA,
            # POL NON FRA) or below them (LFBBFRAL, LFBB BELOW FRA)
            types = frame["type"].fillna("").astype(str).str.upper()
            designator = frame["designator"].fillna("").astype(str).str.upper()
            name = frame.get("name", pd.Series("", index=frame.index))
            name = name.fillna("").astype(str).str.upper()
            group = types == "OTHER:__ADR__AUAG"
            return types.str.contains("FRA", regex=False) | (
                (group | (types == "RAS"))
                & designator.str.contains("FRA", regex=False)
                & (group | ~designator.str.contains(r"N(?:ON)?FRA", regex=True))
                & ~name.str.contains(r"NON[ -]?FRA|BELOW", regex=True)
            )
        if "type" in frame.columns:
            return (
                frame["type"]
                .fillna("")
                .astype(str)
                .str.upper()
                .str.contains(query, regex=False)
            )
        if "name" in frame.columns:
            return (
                frame["name"]
                .fillna("")
                .astype(str)
                .str.upper()
                .str.contains(query, regex=False)
            )
        return pd.Series(False, index=frame.index)

    @staticmethod
    def _search_mask(frame: pd.DataFrame, name: str) -> pd.Series:
        query = name.strip().upper()
        designator_mask = pd.Series(False, index=frame.index)
        name_mask = pd.Series(False, index=frame.index)

        if "designator" in frame.columns:
            designator_mask = (
                frame["designator"]
                .fillna("")
                .astype(str)
                .str.upper()
                .str.contains(query, regex=False)
            )

        if "name" in frame.columns:
            name_mask = (
                frame["name"]
                .fillna("")
                .astype(str)
                .str.upper()
                .str.contains(query, regex=False)
            )

        return designator_mask | name_mask

    def _payload_matches_filters(self, payload: dict[str, Any]) -> bool:
        if self._airspace_type is not None:
            candidate_type = str(payload.get("type") or "").upper()
            expected = self._airspace_type.strip().upper()
            candidate_name = str(payload.get("name") or "").upper()
            if (
                expected not in candidate_type
                and expected not in candidate_name
            ):
                return False

        if self._search_text is not None:
            query = self._search_text.strip().upper()
            designator = str(payload.get("designator") or "").upper()
            name = str(payload.get("name") or "").upper()
            if query not in designator and query not in name:
                return False

        return True

    @property
    def data(self) -> pd.DataFrame:
        from .. import resolver

        selected = self._resolver_source or "eurocontrol_aixm"
        frame = resolver.data(source=selected, kind="airspace")
        if frame.empty:
            return frame
        if self._airspace_type is not None:
            frame = frame.loc[self._type_mask(frame, self._airspace_type)]
        if self._search_text is not None:
            frame = frame.loc[self._search_mask(frame, self._search_text)]
        return frame

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return self.get(key)
        return self.data.__getitem__(key)

    def get(
        self,
        name: str,
        source: None | str = None,
        when: None | str | pd.Timestamp = None,
        type_: None | str = None,
        union: bool = False,
        **kwargs: Any,
    ) -> Airspace:
        """The airspace of a designator (or of a name, for some sources),
        from the resolver: in the source of the best match (``source=`` to
        choose it), in the AIRAC cycle in effect at ``when``.

        All the volumes of the airspaces of this designator and of the same
        type in the source make the airspace (the parts of a restricted
        area). Airspaces of different types sharing a designator (the FIR
        and the UIR ``LFFF``, the CTR and the TMA ``LFBO``) are not merged:
        choose one with ``type_=`` (or ``airspaces.type(...)``), or ask
        for their union with ``union=True``; otherwise, a ``LookupError``
        lists them.
        """
        from .. import resolver

        selected_source = (
            source if source is not None else self._resolver_source
        )
        result = resolver.resolve(
            airspace=name,
            source=selected_source,
            when=when,
            **kwargs,
        )
        if result.selected is None:
            raise AttributeError(f"Airspace {name} not found")

        best = result.selected
        # the volumes of the airspace in the source of the best candidate
        # (AIXM, aiploader…), not those of the same airspace in the others
        candidates = [
            best,
            *(c for c in result.alternatives if c.source == best.source),
        ]
        candidates = [
            c for c in candidates if self._payload_matches_filters(c.payload)
        ]
        if type_ is not None:
            candidates = _of_type(candidates, type_)
        elif self._airspace_type is not None:
            # airspaces.type("CTR"): the CTR rather than the TMA if both
            candidates = _of_type(candidates, self._airspace_type) or candidates
        if not candidates:
            raise AttributeError(f"Airspace {name} not found")

        types = _types(candidates)
        if len(types) > 1 and not union:
            listed = ", ".join(
                f"{kind} ({' / '.join(names)})" if names else kind
                for kind, names in types.items()
            )
            first = next(iter(types))
            raise LookupError(
                f"{name} is the designator of airspaces of several types in "
                f"{best.source}: {listed}. Choose one with "
                f'type_="{first}", or their union with union=True.'
            )

        elements = []
        for item in candidates:
            payload = item.payload
            layers = payload.get("layers") or []
            volumes = (
                [layer for layer in layers if isinstance(layer, dict)]
                if isinstance(layers, list) and len(layers) > 0
                else [payload]
            )
            for volume in volumes:
                for polygon in _polygons(volume):
                    elements.append(
                        ExtrudedPolygon(
                            polygon,
                            lower_level(volume.get("lower")),
                            upper_level(volume.get("upper")),
                        )
                    )

        elements = unary_union_with_alt(elements)

        if len(elements) == 0:
            points = [c.payload.get("point") for c in candidates]
            if any(point is not None for point in points):
                raise AttributeError(
                    f"Airspace {name} is defined by a point only, without "
                    f"radius ({points[0]}): see the ``point`` of "
                    "resolver.resolve(airspace=...)"
                )
            raise AttributeError(f"Airspace {name} has no polygon data")

        first = candidates[0]
        names = list(dict.fromkeys(_names(candidates)))
        return Airspace(
            name=" / ".join(names) if names else str(first.code),
            designator=str(first.payload.get("designator") or first.code),
            type_="+".join(types) if types else None,
            elements=elements,
        )

    def free_route_areas(
        self,
        source: None | str = None,
    ) -> pd.DataFrame:
        selected = self if source is None else self.source(source)
        return selected.fra.data
