import logging
import math
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from ipyleaflet import (
    GeoData,
    Icon,
    LayerGroup,
    Map,
    Marker,
    MarkerCluster,
    Polygon,
    Polyline,
)
from ipywidgets import HTML

from shapely.geometry import LineString

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..core import Flight
    from ..core.structure import Airport

_old_add = Map.add


def flight_leaflet(self: Any, **kwargs: Any) -> Optional[Polyline]:
    """Returns a Leaflet layer to be directly added to a Map.

    The elements passed as kwargs as passed as is to the PolyLine
    constructor.

    Example usage:

    ```pycon
    >>> from ipyleaflet import Map
    >>> # Center the map near the landing airport
    >>> m = Map(center=flight.at().latlon, zoom=7)
    >>> m.add(flight)
    >>> m.add(flight.leaflet(color='red'))
    >>> m
    ```

    """
    shape = self.shape
    if shape is None:
        return None

    from .symbols import flight_card

    kwargs = {**dict(fill_opacity=0, weight=3), **kwargs}
    layer = Polyline(
        locations=list((lat, lon) for (lon, lat, *_) in shape.coords),
        **kwargs,
    )
    layer.popup = HTML(flight_card(self))
    return layer


def flight_map_leaflet(
    self: Any,
    *,
    zoom: int = 7,
    highlight: Optional[
        Dict[
            str,
            Union[str, "Flight", Callable[["Flight"], Optional["Flight"]]],
        ]
    ] = None,
    airport: Union[None, str, "Airport"] = None,
    **kwargs: Any,
) -> Optional[Map]:
    """Returns an ipyleaflet Map with a trajectory inside.

    :param airport: centers the map on the airport and highlights the
      runways

    :param highlight: is a dictionary mapping a color (the key) to a
      piece of the trajectory; the selection can be made with a Flight,
      a function returning a Flight, a function returning or yielding segments
      or a string describing the function (e.g. ``"holding_pattern"`` or
      ``"landing('EHAM')"``)

    :param zoom: initializes the zoom level.

    See also: :ref:`Visualize trajectories with Leaflet`

    """
    from ..core import Flight
    from ..data import airports

    last_position = self.query("latitude == latitude").at()
    if last_position is None:
        return None

    _airport = airports[airport] if isinstance(airport, str) else airport

    if "center" not in kwargs:
        if _airport is not None:
            kwargs["center"] = _airport.latlon
        else:
            kwargs["center"] = (
                self.data.latitude.mean(),
                self.data.longitude.mean(),
            )

    m = Map(zoom=zoom, **kwargs)

    if _airport is not None:
        m.add(_airport)

    m.add(self.leaflet())

    if highlight is None:
        highlight = dict()

    for color, value in highlight.items():
        if isinstance(value, str):
            value = getattr(Flight, value, None)  # type: ignore
            if value is None:
                continue
        assert not isinstance(value, str)
        f: Optional[Flight]
        if isinstance(value, Flight):
            f = value
        else:
            f = value(self)
        _add_highlight(m, f, color)

    return m


def _add_highlight(m: Map, segments: Any, color: str) -> None:
    """Highlighted segments (a Flight or an iterator of Flights), with no
    permanent label: they come from the trajectories, which may already
    have a runway column (e.g. the landing datasets)."""
    if segments is None:
        return
    for segment in segments if not hasattr(segments, "leaflet") else [segments]:
        layer = segment.leaflet(color=color)
        if layer is not None:
            m.add(layer)


def traffic_map_leaflet(
    self: Any,
    *,
    zoom: int = 7,
    highlight: Optional[
        Dict[
            str, Union[str, "Flight", Callable[["Flight"], Optional["Flight"]]]
        ]
    ] = None,
    airport: Union[None, str, "Airport"] = None,
    **kwargs: Any,
) -> Optional[Map]:
    from ..core import Flight
    from ..data import airports

    _airport = airports[airport] if isinstance(airport, str) else airport

    if "center" not in kwargs:
        if _airport is not None:
            kwargs["center"] = _airport.latlon
        else:
            kwargs["center"] = (
                self.data.latitude.mean(),
                self.data.longitude.mean(),
            )

    m = Map(zoom=zoom, **kwargs)

    if _airport is not None:
        m.add(_airport)

    for flight in self:
        if flight.query("latitude == latitude"):
            m.add(flight.leaflet())

        if highlight is None:
            highlight = dict()

        for color, value in highlight.items():
            if isinstance(value, str):
                value = getattr(Flight, value, None)  # type: ignore
                if value is None:
                    continue
            assert not isinstance(value, str)
            f: Optional[Flight]
            if isinstance(value, Flight):
                f = value
            else:
                f = value(flight)
            _add_highlight(m, f, color)

    return m


def point_leaflet(self: Any, **kwargs: Any) -> Marker:
    """Returns a Leaflet layer to be directly added to a Map.

    Navaids and airports are drawn with their chart symbol, and their
    information card pops up on click. The elements passed as kwargs as
    passed as is to the Marker constructor.
    """
    from ..core.structure import Airport, AirportPoint, Navaid
    from .symbols import airport_card, navaid_card, navaid_kind, symbol_url

    default: dict[str, Any] = dict()
    if hasattr(self, "name"):
        default["title"] = str(self.name)

    card, kind = None, None
    if isinstance(self, AirportPoint) and isinstance(
        getattr(self, "airport", None), Airport
    ):
        card, kind = airport_card(self.airport), "airport"
    elif isinstance(self, Navaid):
        card, kind = navaid_card(self), navaid_kind(self)
    if kind is not None:
        default["icon"] = Icon(
            icon_url=symbol_url(kind), icon_size=[22, 22], icon_anchor=[11, 11]
        )

    kwargs = {**default, **kwargs}
    marker = Marker(location=(self.latitude, self.longitude), **kwargs)

    label = HTML()
    label.value = card if card is not None else kwargs.get("title", "")
    marker.popup = label

    return marker


def statevector_leaflet(self: Any, **kwargs: Any) -> MarkerCluster:
    """Returns a Leaflet layer to be directly added to a Map.

    The elements passed as kwargs as passed as is to the Marker constructor.
    """
    point_list = list(p.leaflet(title=p.callsign, **kwargs) for p in self)
    return MarkerCluster(markers=point_list)


def flightplan_leaflet(self: Any, **kwargs: Any) -> Optional[Polyline]:
    """Returns a Leaflet layer to be directly added to a Map.

    The elements passed as kwargs as passed as is to the PolyLine
    constructor.
    """

    shape = self.shape
    if shape is None:
        return None

    coords: Union[List[List[Tuple[float, float]]], List[Tuple[float, float]]]
    if isinstance(shape, LineString):
        coords = list((lat, lon) for (lon, lat, *_) in shape.coords)
    else:
        # In case a FlightPlan could not resolve all parts
        coords = list(
            list((lat, lon) for (lon, lat, *_) in s.coords) for s in shape.geoms
        )

    kwargs = {**dict(fill_opacity=0, weight=3), **kwargs}
    return Polyline(locations=coords, **kwargs)


def airspace_leaflet(self: Any, **kwargs: Any) -> Polygon:
    """Returns a Leaflet layer to be directly added to a Map.

    The elements passed as kwargs as passed as is to the Polygon
    constructor.
    """

    shape = self.flatten()

    kwargs = {**dict(weight=3), **kwargs}
    coords: List[Any] = []

    def unfold(shape: Any) -> Iterator[Any]:  # actually Polygon
        yield shape.exterior
        yield from shape.interiors

    if shape.geom_type == "Polygon":
        coords = list(
            list((lat, lon) for (lon, lat, *_) in x.coords)
            for x in unfold(shape)
        )
    else:
        coords = list(
            list((lat, lon) for (lon, lat, *_) in x.coords)
            for piece in shape.geoms
            for x in unfold(piece)
        )

    return Polygon(locations=coords, **kwargs)


def airspace_map_leaflet(
    self: Any,
    *,
    zoom: int = 6,
    **kwargs: Any,
) -> Map:
    if "center" not in kwargs:
        (lon, lat), *_ = self.shape.centroid.coords
        kwargs["center"] = (lat, lon)

    m = Map(zoom=zoom, **kwargs)

    elt = m.add(self)
    elt.popup = HTML()
    elt.popup.value = self.designator

    return m


# OpenStreetMap elements of an airport, drawn in this order
AIRPORT_STYLE: Dict[str, Dict[str, Any]] = {
    "aerodrome": {"color": "#bab0ac", "weight": 1, "fillOpacity": 0.1},
    "apron": {"color": "#79706e", "weight": 0, "fillOpacity": 0.25},
    "taxiway": {"color": "#9d9d9d", "weight": 2},
    "runway": {"color": "#4d4d4d", "weight": 4},
    "terminal": {"color": "#4d4d4d", "weight": 1, "fillOpacity": 0.8},
    "parking_position": {"color": "#f58518", "weight": 2},
}

# Elements drawn when not requested otherwise
AIRPORT_DEFAULT = ("aerodrome", "runway", "terminal")


def airport_leaflet(
    self: Any, **kwargs: Union[bool, Dict[str, Any]]
) -> LayerGroup:
    """Returns the airport, with its chart symbol and information card, and
    elements from OpenStreetMap.

    The aerodrome, the runways and the terminals are drawn by default. Other
    elements (``apron``, ``taxiway``, ``parking_position``, or any value of
    the ``aeroway`` tag) are drawn on demand, with a style dictionary as
    in Leaflet (``color``, ``weight``, ``opacity``, ``fillOpacity``, etc.),
    or ``True`` for the default style. ``False`` hides an element.

    A click on an element opens its card: the designator of a taxiway, an
    apron, a parking position, a terminal or a runway is drawn on its sign;
    the aerodrome opens the card of the airport, as its symbol does.

    >>> airports["LFBO"].leaflet(  # doctest: +SKIP
    ...     taxiway=dict(color="#9d9d9d"),
    ...     parking_position=dict(color="#f58518"),
    ... )
    """
    from .symbols import aeroway_info, airport_card, card_html

    group = LayerGroup()
    styles: Dict[str, Union[bool, Dict[str, Any]]] = {
        aeroway: True for aeroway in AIRPORT_DEFAULT
    }
    styles.update(kwargs)
    try:
        data = self._openstreetmap().data
    except Exception:  # no data from OpenStreetMap
        _log.warning(f"No OpenStreetMap data available for {self.icao}")
        data = None

    if data is not None:
        order = list(AIRPORT_STYLE) + [
            a for a in styles if a not in AIRPORT_STYLE
        ]
        for aeroway in order:
            style = styles.get(aeroway, False)
            if style is False:
                continue
            subset = data.query(f"aeroway == '{aeroway}'")
            if subset.shape[0] == 0:
                continue
            style = {
                **AIRPORT_STYLE.get(aeroway, {"weight": 1}),
                **(style if isinstance(style, dict) else {}),
            }
            columns = [c for c in ("geometry", "ref", "name") if c in subset]
            subset = subset[columns].assign(
                card=[
                    airport_card(self)
                    if aeroway == "aerodrome"
                    else card_html(
                        **aeroway_info(
                            aeroway,
                            getattr(row, "ref", ""),
                            getattr(row, "name", ""),
                        )
                    )
                    for row in subset.itertuples(name="row")
                ]
            )
            layer = GeoData(
                geo_dataframe=subset,
                style=style,
                hover_style={"weight": style.get("weight", 1) + 2},
                name=aeroway,
            )
            layer.popup = popup_on_click(layer)
            group.add(layer)

    group.add(self.point.leaflet())
    return group


def popup_on_click(layer: GeoData) -> HTML:
    """The popup of a layer of shapes: the card of the shape under the mouse,
    which shows on click."""
    popup = HTML()

    def update(properties: dict[str, Any], **kwargs: Any) -> None:
        popup.value = properties.get("card", "")

    # updated on hover as well, so the card is ready when the popup opens
    layer.on_hover(update)
    layer.on_click(update)
    return popup


def airport_map_leaflet(self: Any, **kwargs: Any) -> Map:
    m = Map(center=self.latlon, zoom=13)
    m.add(self.leaflet(**kwargs))
    return m


def route_leaflet(self: Any, **kwargs: Any) -> Optional[Polyline]:
    """Returns a Leaflet layer to be directly added to a Map.

    The elements passed as kwargs as passed as is to the PolyLine
    constructor.
    """

    if self.shape is None:
        return None

    coords = list((lat, lon) for (lon, lat, *_) in self.shape.coords)
    kwargs = {**dict(fill_opacity=0, weight=3), **kwargs}
    return Polyline(locations=coords, **kwargs)


def fit(
    latitudes: Sequence[float],
    longitudes: Sequence[float],
    width: int = 800,
    height: int = 450,
) -> Dict[str, Any]:
    """The center and zoom of a map (``width`` by ``height`` pixels) showing
    the positions: computed here, without the round trip to the browser
    of ``Map.fit_bounds()`` (which needs the map displayed)."""

    def y(lat: float) -> float:  # Web Mercator, in radians
        lat = max(min(lat, 85.0), -85.0)
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    south, north = min(latitudes), max(latitudes)
    west, east = min(longitudes), max(longitudes)
    center = (
        math.degrees(2 * math.atan(math.exp((y(south) + y(north)) / 2))) - 90,
        (west + east) / 2,
    )
    # one tile of 256 pixels spans 360° (2π in Mercator) at zoom 0
    zooms = [18.0]
    if east > west:
        zooms.append(math.log2(width * 360 / 256 / (east - west)))
    if north > south:
        zooms.append(
            math.log2(height * 2 * math.pi / 256 / (y(north) - y(south)))
        )
    return dict(center=center, zoom=max(1, math.floor(min(zooms))))


def point_map_leaflet(self: Any, *, zoom: int = 9, **kwargs: Any) -> Map:
    """A Leaflet map centered on the point."""
    m = Map(center=(self.latitude, self.longitude), zoom=zoom)
    m.add(self.leaflet(**kwargs))
    return m


def route_map_leaflet(self: Any, **kwargs: Any) -> Map:
    """A Leaflet map of the airway, with its points."""
    lats = [p.latitude for p in self.navaids]
    lons = [p.longitude for p in self.navaids]
    m = Map(**fit(lats, lons))
    m.add(self.leaflet(**kwargs))
    for point in self.navaids:
        m.add(point.leaflet())
    return m


def map_add(
    _map: Map,
    elt: Any,
    with_points: bool = True,
    **kwargs: Any,
) -> Any:
    from ..core import (
        Airspace,
        Flight,
        FlightIterator,
        FlightPlan,
        StateVectors,
    )
    from ..core.mixins import PointLike, PointMixin
    from ..core.structure import Airport, Route

    if any(
        isinstance(elt, c)
        for c in (
            Airport,
            Airspace,
            Flight,
            FlightPlan,
            PointLike,
            PointMixin,
            StateVectors,
        )
    ):
        layer = elt.leaflet(**kwargs)
        _old_add(_map, layer)
        if isinstance(elt, Flight) and layer is not None:
            label = _segment_label(elt)
            if label is not None:
                html = f'<span class="segment-label">{label}</span>'
                layer.popup = HTML(html)
        return layer
    if isinstance(elt, Route):
        layer = elt.leaflet(**kwargs)
        _old_add(_map, layer)
        if with_points:
            for point in elt.navaids:
                map_add(_map, point, **kwargs)
        return layer
    if isinstance(elt, (FlightIterator, Iterator)):
        # segments of a flight, e.g. yielded by a generator function
        for segment in elt:  # labelled as a Flight, see above
            map_add(_map, segment, **kwargs)
        return
    return _old_add(_map, elt)


def _segment_label(segment: Any) -> Optional[str]:
    """What a segment is aligned on, e.g. ``→ MID``, or ``PIKIL → 57/20,
    0.5 NM`` along a leg, with an offset (see ``Flight.aligned()``), or
    ``runway 14`` (see ``Flight.landing()`` and ``Flight.takeoff()``)."""
    columns = segment.data.columns
    if "ILS" in columns:  # Flight.landing()
        runways = segment.data.ILS.dropna().unique()
        return "runway " + " → ".join(map(str, runways))
    if "runway" in columns:  # Flight.takeoff()
        return f"runway {segment.runway_max}"
    if "navaid" not in columns:
        return None
    label = f"→ {segment.navaid_max}"
    if "previous" in columns:
        label = f"{segment.previous_max} {label}"
    if "offset" in columns and round(segment.offset_max, 1) != 0:
        label += f", {segment.offset_max:.1f} NM"
    return label


def monkey_patch() -> None:
    Map.add = map_add
