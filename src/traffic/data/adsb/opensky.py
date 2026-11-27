from __future__ import annotations

import logging
import traceback
import hashlib
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Tuple,
    TypedDict,
    TypeVar,
    overload,
)

from pyopensky import rest, schema, trino
from pyopensky.schema import (
    IdentificationData4,
    PositionData4,
    RollcallRepliesData4,
    VelocityData4,
)
from sqlalchemy.orm.attributes import InstrumentedAttribute
from sqlalchemy.sql import ColumnExpressionArgument

import pandas as pd
from shapely.geometry import Polygon
from functools import partial

from pathlib import Path

from ...core import Flight, StateVectors, Traffic
from ...core.mixins import PointBase, ShapelyMixin
from ...core.time import deltalike, timelike
from ...core.types import HasBounds
from ..basic.airports import Airport
from .decode import RawData
from .flarm import FlarmData

if TYPE_CHECKING:
    from cartopy.mpl.geoaxes import GeoAxes
    from matplotlib.artist import Artist

_log = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])

class Coverage(object):
    """Plots the output of the coverage json."""

    def __init__(self, json: List[Tuple[float, float, float]]) -> None:
        self.df = pd.DataFrame.from_records(
            [
                dict(latitude=latitude, longitude=longitude, altitude=altitude)
                for latitude, longitude, altitude in json
            ]
        ).sort_values("altitude")

    def plot(
        self,
        ax: "GeoAxes",
        cmap: str = "inferno",
        s: int = 5,
        **kwargs: Any,
    ) -> "Artist":
        """Plotting function. All arguments are passed to ax.scatter"""
        from cartopy.crs import PlateCarree

        return ax.scatter(  # type: ignore
            self.df.longitude,
            self.df.latitude,
            s=s,
            transform=PlateCarree(),
            c=-self.df.altitude,
            cmap=cmap,
            **kwargs,
        )


class SensorRangeJSON(TypedDict):
    serial: str
    ranges: List[Tuple[float, float, float]]
    sensorPosition: Tuple[float, float]


class SensorRange(ShapelyMixin):
    """Wraps the polygon defining the range of an OpenSky sensor."""

    def __init__(self, json: Dict[Any, List[SensorRangeJSON]]) -> None:
        for _, value in json.items():
            self.shape = Polygon(
                [(lon, lat) for (_deg, lat, lon) in value[0]["ranges"]]
            )
            self.point = PointBase(
                *value[0]["sensorPosition"], float("nan"), value[0]["serial"]
            )

    def plot(self, ax: "GeoAxes", **kwargs: Any) -> "Artist":
        """Plotting function. All arguments are passed to the geometry"""
        from cartopy.crs import PlateCarree
        from matplotlib.patches import Polygon as MplPolygon

        if "facecolor" not in kwargs:
            kwargs["facecolor"] = "None"
        if "edgecolor" not in kwargs:
            kwargs["edgecolor"] = ax._get_lines.get_next_color()

        if "projection" in ax.__dict__:
            return ax.add_geometries(  # type: ignore
                [self.shape], crs=PlateCarree(), **kwargs
            )
        else:
            return ax.add_patch(  # type: ignore
                MplPolygon(list(self.shape.exterior.coords), **kwargs)
            )


def copy_documentation(source_fun: Any) -> Callable[[F], F]:
    def new_function(input_fun: F) -> F:
        input_fun.__doc__ = source_fun.__doc__
        return input_fun

    return new_function


def format_history(
    df: pd.DataFrame, nautical_units: bool = True
) -> pd.DataFrame:
    """
    This function can be used in tandem with `_format_dataframe()` to
    convert (historical data specific) column types and optionally convert
    the units back to nautical miles, feet and feet/min.

    """

    # better (to me) formalism about columns
    df = df.rename(
        columns={
            "lat": "latitude",
            "lon": "longitude",
            "heading": "track",
            "velocity": "groundspeed",
            "vertrate": "vertical_rate",
            "baroaltitude": "altitude",
            "time": "timestamp",
            "lastposupdate": "last_position",
        }
    )

    if nautical_units:
        df.altitude = (df.altitude / 0.3048).round(0)
        if "geoaltitude" in df.columns:
            df.geoaltitude = (df.geoaltitude / 0.3048).round(0)
        if "groundspeed" in df.columns:
            df.groundspeed = (df.groundspeed / 1852 * 3600).round(0)
        if "vertical_rate" in df.columns:
            df.vertical_rate = (df.vertical_rate / 0.3048 * 60).round(0)

    return df


class OpenSky:
    """Wrapper to OpenSky REST API and Trino database.

    An instance is automatically constructed when importing traffic.data with
    the name opensky. Credentials are fetched from the configuration file.

    [global]
    opensky_username =
    opensky_password =

    The configuration file is located at `traffic.config_file`.

    All functions from the REST API are prefixed with `api_`. The other
    functions wrap the access to the Trino database.

    REST API is documented here: https://opensky-network.org/apidoc/rest.html

    """

    def __init__(self) -> None:
        self.rest_client = rest.REST()
        self.trino_client = trino.Trino()
        self.zhawdecoded = ZHAW_Decoded(self)

    @copy_documentation(rest.REST.states)
    def api_states(
        self,
        own: bool = False,
        bounds: None
        | str
        | HasBounds
        | tuple[float, float, float, float] = None,
    ) -> StateVectors:
        df = self.rest_client.states(own, bounds).pipe(format_history)
        return StateVectors(df)

    @copy_documentation(rest.REST.tracks)
    def api_tracks(self, icao24: str, time: None | timelike = None) -> Flight:
        df = self.rest_client.tracks(icao24, time).pipe(format_history)
        return Flight(df)

    # @copy_documentation(rest.REST.routes)
    # def api_routes(self, callsign: str) -> tuple[str, str]:
    #     return self.rest_client.routes(callsign)

    @copy_documentation(rest.REST.aircraft)
    def api_aircraft(
        self,
        icao24: str,
        begin: None | timelike = None,
        end: None | timelike = None,
    ) -> pd.DataFrame:
        return self.rest_client.aircraft(icao24, begin, end)

    @copy_documentation(rest.REST.sensors)
    def api_sensors(self, day: None | timelike = None) -> set[str]:
        return self.rest_client.sensors(day)

    @copy_documentation(rest.REST.range)
    def api_range(
        self, serial: str, day: None | timelike = None
    ) -> SensorRange:
        json = self.rest_client.range(serial, day)
        return SensorRange(json)

    @copy_documentation(rest.REST.global_coverage)
    def api_global_coverage(self, day: None | timelike = None) -> Coverage:
        json = self.rest_client.global_coverage(day)
        return Coverage(json)

    @copy_documentation(rest.REST.arrival)
    def api_arrival(
        self,
        airport: str | Airport,
        begin: None | timelike = None,
        end: None | timelike = None,
    ) -> pd.DataFrame:
        return self.rest_client.arrival(
            airport if isinstance(airport, str) else airport.icao, begin, end
        )

    @copy_documentation(rest.REST.departure)
    def api_departure(
        self,
        airport: str | Airport,
        begin: None | timelike = None,
        end: None | timelike = None,
    ) -> pd.DataFrame:
        return self.rest_client.departure(
            airport if isinstance(airport, str) else airport.icao, begin, end
        )

    @copy_documentation(trino.Trino.flightlist)
    def flightlist(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        departure_airport: None | str | list[str] = None,
        arrival_airport: None | str | list[str] = None,
        airport: None | str | list[str] = None,
        callsign: None | str | list[str] = None,
        icao24: None | str | list[str] = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        **kwargs: Any,
    ) -> None | pd.DataFrame:
        return self.trino_client.flightlist(
            start,
            stop,
            *args,
            departure_airport=departure_airport,
            arrival_airport=arrival_airport,
            airport=airport,
            callsign=callsign,
            icao24=icao24,
            cached=cached,
            compress=compress,
            limit=limit,
            **kwargs,
        )
        ...

    @overload
    def history(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        # date_delta: timedelta = timedelta(hours=1),
        callsign: None | str | list[str] = None,
        icao24: None | str | list[str] = None,
        serials: None | int | Iterable[int] = None,
        bounds: None
        | str
        | HasBounds
        | tuple[float, float, float, float] = None,
        departure_airport: None | str = None,
        arrival_airport: None | str = None,
        airport: None | str = None,
        time_buffer: None | str | pd.Timedelta = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        selected_columns: tuple[InstrumentedAttribute[Any] | str, ...] = (),
        return_flight: Literal[False] = False,
        **kwargs: Any,
    ) -> None | Traffic: ...

    @overload
    def history(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        # date_delta: timedelta = timedelta(hours=1),
        callsign: None | str | list[str] = None,
        icao24: None | str | list[str] = None,
        serials: None | int | Iterable[int] = None,
        bounds: None
        | str
        | HasBounds
        | tuple[float, float, float, float] = None,
        departure_airport: None | str = None,
        arrival_airport: None | str = None,
        airport: None | str = None,
        time_buffer: None | str | pd.Timedelta = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        selected_columns: tuple[InstrumentedAttribute[Any] | str, ...] = (),
        return_flight: Literal[True],
        **kwargs: Any,
    ) -> None | Flight: ...

    @copy_documentation(trino.Trino.history)
    def history(self, start: timelike, stop: None | timelike = None, *args: ColumnExpressionArgument[bool],
        callsign=None, icao24=None, serials=None, bounds=None, departure_airport=None, arrival_airport=None,
        airport=None, time_buffer=None, cached=True, compress=False, limit=None, selected_columns=(),
        return_flight: bool = False, method: Literal["trino", "decoded"] = "trino",
        batch_hours: None | int = None, batch_path: None | str = None, **kwargs: Any) -> None | Flight | Traffic:
        p = {k: v for k, v in locals().items() if k not in ("self", "start", "stop", "args", "kwargs", "return_flight", "method", "batch_hours", "batch_path")} | kwargs
        m = method.lower()
        if m not in ("trino", "decoded"): raise ValueError(f"method must be 'trino' or 'decoded', got {method!r}")
        if batch_hours:
            if not batch_path: raise ValueError("batch_path is required when batch_hours is set")
            stop = stop or pd.Timestamp(start) + pd.Timedelta(days=1)
            return batches(lambda s, e, **k: self.history(s, e, *args, **k), start, stop, batch_hours, batch_path, method=m, return_flight=return_flight, **p)
        if method.lower() == "decoded":
            return self.zhawdecoded.history(start, stop, *args, return_flight=return_flight, **p)
        df = self.trino_client.history(start, stop, *args, **p)
        if df is None:
            return None
        df = format_history(df).sort_values("timestamp")
        return Flight(df) if return_flight else Traffic(df)
        ...

    @copy_documentation(trino.Trino.rawdata)
    def rawdata(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        icao24: None | str | list[str] = None,
        serials: None | int | Iterable[int] = None,
        bounds: None | HasBounds | tuple[float, float, float, float] = None,
        callsign: None | str | list[str] = None,
        departure_airport: None | str = None,
        time_after_departure: deltalike = None,
        arrival_airport: None | str = None,
        time_before_arrival: deltalike = None,
        airport: None | str = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        extra_columns: tuple[InstrumentedAttribute[Any], ...] = (),
        **kwargs: Any,
    ) -> None | RawData:
        df = self.trino_client.rawdata(
            start,
            stop,
            *args,
            icao24=icao24,
            serials=serials,
            bounds=bounds,
            callsign=callsign,
            departure_airport=departure_airport,
            time_after_departure=time_after_departure,
            arrival_airport=arrival_airport,
            time_before_arrival=time_before_arrival,
            airport=airport,
            cached=cached,
            compress=compress,
            limit=limit,
            extra_columns=extra_columns,
            **kwargs,
        )

        if df is None:
            return None

        return RawData(df).sort_values("mintime")

    @copy_documentation(trino.Trino.rawdata)
    def extended(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        icao24: None | str | list[str] = None,
        serials: None | int | Iterable[int] = None,
        bounds: None | HasBounds | tuple[float, float, float, float] = None,
        callsign: None | str | list[str] = None,
        departure_airport: None | str = None,
        time_after_departure: deltalike = None,
        arrival_airport: None | str = None,
        time_before_arrival: deltalike = None,
        airport: None | str = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        extra_columns: tuple[InstrumentedAttribute[Any], ...] = (),
        **kwargs: Any,
    ) -> None | RawData:
        return self.rawdata(
            start,
            stop,
            *args,
            icao24=icao24,
            serials=serials,
            bounds=bounds,
            callsign=callsign,
            departure_airport=departure_airport,
            time_after_departure=time_after_departure,
            arrival_airport=arrival_airport,
            time_before_arrival=time_before_arrival,
            airport=airport,
            cached=cached,
            compress=compress,
            limit=limit,
            Table=schema.RollcallRepliesData4,
            extra_columns=extra_columns,
            **kwargs,
        )

    @copy_documentation(trino.Trino.flarm)
    def flarm(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        sensor_name: None | str | list[str] = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        correct_only: bool = True,
        extra_columns: tuple[InstrumentedAttribute[Any], ...] = (),
    ) -> None | FlarmData:
        df = self.trino_client.flarm(
            start,
            stop,
            *args,
            sensor_name=sensor_name,
            cached=cached,
            compress=compress,
            limit=limit,
            correct_only=correct_only,
            extra_columns=extra_columns,
        )
        if df is None:
            return None

        else:
            return FlarmData(df)

class ZHAW_Decoded():
    """
    An alternative to the default .history() method, built by decoding raw ADS-B messages (position, velocity, identification and squawk) rather than relying on pre-computed state vectors.
    It provides access to individual decoded messages, including additional fields such as `nic` and `geominusbaro`.

    The following columns available in the traditional .history() query are not provided: 'spi', 'alert', 'hour', 'lastcontact', 'last_position' and 'serials'.

    The arguments 'selected_columns', 'time_buffer' and 'limit' are not supported by this method.

    Query execution is likely to take longer, as additional raw tables need to be queried and decoded to build the dataset.

    Developed by the ZHAW Institute of Aviation.
    """
    def __init__(self, parent): self.parent = parent

    def history(
        self,
        start: timelike,
        stop: None | timelike = None,
        *args: ColumnExpressionArgument[bool],
        # date_delta: timedelta = timedelta(hours=1),
        callsign: None | str | list[str] = None,
        icao24: None | str | list[str] = None,
        serials: None | int | Iterable[int] = None,
        bounds: None
        | str
        | HasBounds
        | tuple[float, float, float, float] = None,
        departure_airport: None | str = None,
        arrival_airport: None | str = None,
        airport: None | str = None,
        time_buffer: None | str | pd.Timedelta = None,
        cached: bool = True,
        compress: bool = False,
        limit: None | int = None,
        selected_columns: tuple[InstrumentedAttribute[Any] | str, ...] = (),
        return_flight: bool = False,
        **kwargs: Any,) -> None | Flight | Traffic:
        df = self.fetch(
            start,
            stop,
            *args,
            callsign=callsign,
            icao24=icao24,
            serials=serials,
            bounds=bounds,
            departure_airport=departure_airport,
            arrival_airport=arrival_airport,
            airport=airport,
            time_buffer=time_buffer,
            cached=cached,
            compress=compress,
            limit=limit,
            selected_columns=selected_columns,
            **kwargs,
        )
        if df is None:
            return None
        df = format_history(df,nautical_units=False).sort_values("timestamp")
        if return_flight:
            return Flight(df)
        return Traffic(df)
    
    def fetch(self,
        start,
        stop,
        *args,
        callsign,
        icao24,
        serials,
        bounds,
        departure_airport,
        arrival_airport,
        airport,
        time_buffer,
        cached,
        compress,
        limit,
        selected_columns,
        **kwargs,
              ):
        if selected_columns or time_buffer or limit or serials:
            raise NotImplementedError("selected_columns/time_buffer/limit/serials are not supported by method='decoded'")
        bounds = getattr(bounds, "bounds", bounds)
        w, s, e, n = bounds or (None,) * 4
        c = lambda n, d: print(f"{n}: {len(d)}")
        rd = partial(self.parent.rawdata, start, stop, cached=cached, compress=compress, serials=serials,departure_airport=departure_airport, arrival_airport=arrival_airport, airport=airport)
        # Get icaos of flights that crossed rectangle---------------------------
        filters = [] if bounds is None else [PositionData4.lon > w, PositionData4.lon < e, PositionData4.lat > s, PositionData4.lat < n]
        r = rd(*filters, Table=PositionData4, callsign=callsign, icao24=icao24)
        if r is None or r.data.empty: return None
        icao24s = r.data.icao24.unique()
        c("Number of icao24 codes found", icao24s)

        def table(Table, *cols):
            """Rows of one raw table with a UTC timestamp, or None when it is empty."""
            r = rd(Table=Table, icao24=icao24s, extra_columns=tuple(getattr(Table, k) for k in cols))
            if r is None or r.data.empty: return None
            d = r.data.drop_duplicates(subset=["icao24", "mintime", "rawmsg"])   # see point 2
            return d.assign(timestamp=pd.to_datetime(d["mintime"], unit="s", errors="coerce").dt.tz_localize("UTC"))

        def asof(df, other, cols, tol):
            """Nearest-in-time merge; the columns are NaN when `other` is missing or empty."""
            if other is None or other.empty: return df.assign(**dict.fromkeys(cols, float("nan")))
            return pd.merge_asof(df, other[["timestamp", "icao24", *cols]], on="timestamp", by="icao24", direction="nearest", tolerance=tol)

        # Positions: the only table whose absence returns None --------------------
        pos = table(PositionData4, "lat", "lon", "alt", "groundspeed", "heading", "surface", "nic")
        if pos is None: return None
        c("Number of rows after data from PositionData4 table has been added", pos)
        pos = pos.rename(columns={"lat": "latitude", "lon": "longitude", "surface": "onground", "alt": "altitude", "heading": "track"})
        alt = pd.to_numeric(pos["altitude"], errors="coerce")
        pos["altitude"] = alt.where(alt != 0) * 3.28084          # 0 -> NaN (stays float), then m to ft
        pos = pos.dropna(subset=["latitude", "longitude", "groundspeed", "track", "altitude", "nic"], how="all")[["timestamp", "icao24", "latitude", "longitude", "groundspeed", "track", "onground", "altitude", "nic"]]
        if pos.empty: return None
        # Velocity: optional ------------------------------------------------------
        sp = table(VelocityData4, "velocity", "heading", "vertrate")
        if sp is not None:
            sp = sp.rename(columns={"velocity": "groundspeed_v", "heading": "track_v", "vertrate": "vertical_rate"})
            sp["groundspeed_v"] *= 1.94384
            sp["vertical_rate"] *= 196.850394
            bits = sp["rawmsg"].str[-20:-6].apply(lambda x: bin(int(x, 16))[2:].zfill(len(x) * 4))
            g = bits.str[-7:].apply(lambda x: int(x, 2))
            sp["geominusbaro"] = ((g - 1) * 25 * (1 - 2 * (bits.str[-8] == "1").astype("int64"))).where(g > 0)
            sp = sp.dropna(subset=["groundspeed_v", "track_v", "vertical_rate", "geominusbaro"], how="all")
        pos = asof(pos, sp, ["groundspeed_v", "track_v", "vertical_rate", "geominusbaro"], pd.Timedelta(seconds=5))
        c("Number of rows after data from VelocityData4 table has been added", pos)
        pos["groundspeed"] = pos["groundspeed"].combine_first(pos.pop("groundspeed_v"))
        pos["track"] = pos["track"].combine_first(pos.pop("track_v"))
        pos["geoaltitude"] = pos["altitude"] + pos["geominusbaro"]

        # Squawk, bounds, callsign: optional --------------------------------------
        rc = table(RollcallRepliesData4, "identity")
        if rc is not None: rc = rc.rename(columns={"identity": "squawk"}).dropna(subset=["squawk"])
        pos = asof(pos, rc, ["squawk"], pd.Timedelta(minutes=10))
        if bounds is not None: pos = pos.query("@s < latitude < @n and @w < longitude < @e")
        if pos.empty: return None
        idn = table(IdentificationData4, "identity")
        if idn is not None: idn = idn.rename(columns={"identity": "callsign"}).dropna(subset=["callsign"]).assign(callsign=lambda d: d["callsign"].str.replace(" ", "", regex=False))
        pos = asof(pos, idn, ["callsign"], pd.Timedelta(minutes=10))

        valid = pos["timestamp"].where(pos["latitude"].notna()).groupby(pos["icao24"])
        return pos[(pos["timestamp"] >= valid.transform("min")) & (pos["timestamp"] <= valid.transform("max"))].sort_values("timestamp")

def batches(query, start, stop, interval=1, savepath=".", **kwargs):
    """Run query(s, e, **kwargs) per `interval`-hour chunk [s, e), one parquet per chunk, in a folder keyed by the query.
    Existing chunks are skipped. Returns the folder; raises after the loop if any chunk failed (rerun retries only those)."""
    start, stop = pd.to_datetime(start, utc=True), pd.to_datetime(stop, utc=True)
    key = hashlib.md5(repr(sorted((k, v) for k, v in kwargs.items() if k not in ("cached", "compress"))).encode()).hexdigest()[:8]
    savepath = Path(savepath) / key; savepath.mkdir(parents=True, exist_ok=True)
    failed = {}
    for s in pd.date_range(start, stop, freq=pd.Timedelta(hours=interval), inclusive="left"):
        e = min(s + pd.Timedelta(hours=interval), stop)
        f = savepath / f"{s:%Y%m%d_%H%M}_{e:%Y%m%d_%H%M}.parquet"
        if f.exists(): continue
        try:
            t = query(s, e, **kwargs)
            if t is None: continue
            d = getattr(t, "data", t); d = d[(d["timestamp"] >= s) & (d["timestamp"] < e)]   # half-open: no boundary row in two files
            if not d.empty: d.to_parquet(f.with_suffix(".tmp")); f.with_suffix(".tmp").replace(f)   # write then rename
        except Exception as ex:
            failed[f.name] = f"{type(ex).__name__}: {ex}"; traceback.print_exc()
    if failed: raise RuntimeError(f"{len(failed)} chunk(s) failed, rerun to retry them: {failed}")
    return savepath