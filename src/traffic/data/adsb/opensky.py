from __future__ import annotations

import logging
import traceback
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
from shapely.geometry import Polygon, Point
from shapely.vectorized import contains
from shapely import contains_xy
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
        self.JaJa = JaJa(self)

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
        return_flight: bool = False, method: Literal["trino", "jaja"] = "trino",
        batch_hours: None | int = None, batch_path: None | str = None, **kwargs: Any) -> None | Flight | Traffic:
        p = {k: v for k, v in locals().items() if k not in ("self", "start", "stop", "args", "kwargs", "return_flight", "method", "batch_hours", "batch_path")} | kwargs
        if batch_hours:
            if not batch_path: raise ValueError("batch_path is required when batch_hours is set")
            stop = stop or pd.Timestamp(start) + pd.Timedelta(days=1)
            return batches(lambda s, e: self.history(s, e, *args, method=method, return_flight=return_flight, **p), start, stop, batch_hours, batch_path)
        if method.lower() == "jaja":
            return self.JaJa.history(start, stop, *args, return_flight=return_flight, **p)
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

class JaJa():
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
        max_alt=None,
        polygon=None,
        **kwargs,
              ):
        if selected_columns or time_buffer or limit:
            raise NotImplementedError("selected_columns/time_buffer are not supported by method='JaJa'")
        bounds = getattr(bounds, "bounds", bounds)
        w, s, e, n = bounds or (None,) * 4
        c = lambda n, d: print(f"{n}: {len(d)}")
        rd = partial(self.parent.rawdata, start, stop, cached=cached, compress=compress, serials=serials,departure_airport=departure_airport, arrival_airport=arrival_airport, airport=airport)
        # Get icaos of flights that crossed rectangle---------------------------
        filters = [] if bounds is None else [PositionData4.lon > w, PositionData4.lon < e, PositionData4.lat > s, PositionData4.lat < n]
        icao24s = rd(*filters, Table=PositionData4, callsign=callsign, icao24=icao24).data.icao24.unique()
        c("icao24s", icao24s)   
        # Get position data ----------------------------------------------------
        # Fetch data from PositionData4 table
        pos_data = rd(Table=PositionData4,icao24=icao24s,extra_columns=(PositionData4.lat,PositionData4.lon,PositionData4.alt,PositionData4.groundspeed,PositionData4.heading,PositionData4.surface,PositionData4.nic),).data
        c("pos raw", pos_data) 
        # Convert timestamp
        pos_data["timestamp"] = pd.to_datetime(pos_data["mintime"], unit="s", errors="coerce").dt.tz_localize("UTC")
        # Rename columns
        pos_data = pos_data.rename(columns={"lat": "latitude","lon": "longitude","surface": "onground","alt": "altitude","heading": "track",})
        # # Where altitude is 0, replace with nan
        pos_data["altitude"] = pos_data["altitude"].replace(0, pd.NA)
        # Convert units (altitude to ft, groundspeed to kts)
        pos_data["altitude"] = pos_data["altitude"] * 3.28084
        #Altitude filter below max altitude defined:
        if max_alt != None:
            pos_data = pos_data[pos_data["altitude"] < max_alt]
        c("pos alt<max", pos_data)
        # Remove duplicates in raw message
        pos_data = pos_data.drop_duplicates(subset=["rawmsg"])
        # Remove columns that are not decoded
        pos_data = pos_data.dropna(subset=["latitude", "longitude", "groundspeed", "track", "altitude", "nic"],how="all",)[["timestamp","icao24","latitude","longitude","groundspeed","track","onground","altitude","nic",]]
        # Get speed data------------------------------------------------------------
        # Fetch data from VelocityData4 table
        speed_data = rd(Table=VelocityData4,icao24=icao24s,extra_columns=(VelocityData4.velocity,VelocityData4.heading,VelocityData4.vertrate,),).data
        # Convert timestamp
        speed_data["timestamp"] = pd.to_datetime(speed_data["mintime"], unit="s", errors="coerce").dt.tz_localize("UTC")
        # Rename columns
        speed_data = speed_data.rename(columns={"velocity": "groundspeed","heading": "track","vertrate": "vertical_rate",})
        # Drop duplicates
        speed_data = speed_data.drop_duplicates(subset=["rawmsg"])
        # Convert units (groundspeed to kts, vertical rate to ft/min)
        speed_data["groundspeed"] = speed_data["groundspeed"] * 1.94384
        speed_data["vertical_rate"] = speed_data["vertical_rate"] * 196.850394
        # Extract geo-baro difference
        diff_binary = (speed_data["rawmsg"].str[-20:-6].apply(lambda x: bin(int(x, 16))[2:].zfill(len(x) * 4)))
        speed_data["s_diff_alt"] = diff_binary.str[-8]
        speed_data["geominusbaro"] = diff_binary.str[-7:]
        speed_data["geominusbaro"] = (speed_data["geominusbaro"].apply(lambda x: int(x, 2)) - 1) * 25
        speed_data.loc[speed_data["s_diff_alt"] == "1", "geominusbaro"] = -speed_data.loc[speed_data["s_diff_alt"] == "1", "geominusbaro"]
        # Remove columns that are not decoded
        speed_data = speed_data.dropna(subset=["groundspeed", "track", "vertical_rate", "geominusbaro"], how="all")[["timestamp", "icao24", "groundspeed", "track", "vertical_rate", "geominusbaro"]]
        # Merge speed data----------------------------------------------------------
        pos_data = pd.merge_asof(pos_data,speed_data,on="timestamp",by="icao24",direction="nearest",tolerance=pd.Timedelta(seconds=5),)
        c("pos merged", pos_data)
        pos_data["geoaltitude"] = pos_data["altitude"] + pos_data["geominusbaro"]
        pos_data["groundspeed"] = pos_data["groundspeed_x"].combine_first(pos_data["groundspeed_y"])
        pos_data["track"] = pos_data["track_x"].combine_first(pos_data["track_y"])
        pos_data = pos_data.drop(columns=["groundspeed_x", "groundspeed_y", "track_x", "track_y"])
        # Fetch rollcall (squawk) data----------------------------------------------
        rollcall_data = rd(Table=RollcallRepliesData4, icao24=icao24s, extra_columns=(RollcallRepliesData4.identity,)).data
        rollcall_data = rollcall_data.rename(columns={"identity": "squawk",})
        rollcall_data["timestamp"] = pd.to_datetime(rollcall_data["mintime"], unit="s", errors="coerce").dt.tz_localize("UTC")
        rollcall_data = rollcall_data.dropna(subset=["squawk"])[["timestamp", "icao24", "squawk"]]
        # Merge rollcall (squawk) data----------------------------------------------
        pos_data = pd.merge_asof(pos_data,rollcall_data,on="timestamp",by="icao24",direction="nearest",tolerance=pd.Timedelta(minutes=10),)
        # --- Filter to polygon right after lat/lon are available ---
        if polygon is not None:
            pos_data = pos_data[contains_xy(polygon, pos_data.longitude.values, pos_data.latitude.values)]
        elif bounds is not None:
            pos_data = pos_data.query("@s < latitude < @n and @w < longitude < @e")
        c("pos in polygon", pos_data)
        # Fetch identification (callsign) data--------------------------------------
        identification_data = rd(Table=IdentificationData4, icao24=icao24s, extra_columns=(IdentificationData4.identity,)).data
        identification_data = identification_data.rename(columns={"identity": "callsign",})
        identification_data["callsign"] = identification_data["callsign"].str.replace(" ", "", regex=False)
        identification_data["timestamp"] = pd.to_datetime(identification_data["mintime"], unit="s", errors="coerce").dt.tz_localize("UTC")
        identification_data = identification_data.dropna(subset=["callsign"])[["timestamp", "icao24", "callsign"]]
        # Merge identification (callsign) data--------------------------------------
        pos_data = pd.merge_asof(pos_data,identification_data,on="timestamp",by="icao24",direction="nearest",tolerance=pd.Timedelta(minutes=10),)
        # Crop to rectangle---------------------------------------------------------
        # Function to filter each group
        def filter_group(group):
            # Find rows where latitude is not null
            valid_rows = group[group["latitude"].notna()]
            if valid_rows.empty:
                return pd.DataFrame()  # Return empty if no valid latitude
            # Get the time range
            start_time = valid_rows["timestamp"].iloc[0]
            end_time = valid_rows["timestamp"].iloc[-1]
            # Filter rows in that time range
            return group[(group["timestamp"] >= start_time) & (group["timestamp"] <= end_time)]
        # Apply per group
        pos_data = (pos_data.groupby("icao24", group_keys=False).apply(filter_group).sort_values(by=["timestamp"]))
        return pos_data

def batches(query, start, stop, interval=1, savepath=".", **kwargs):
    """Call query(s, e, **kwargs) per `interval`-hour chunk; one parquet per chunk, existing files skipped."""
    savepath = Path(savepath); savepath.mkdir(parents=True, exist_ok=True)
    stop = pd.Timestamp(stop)
    for s in pd.date_range(start, stop, freq=pd.Timedelta(hours=interval), inclusive="left"):
        e = min(s + pd.Timedelta(hours=interval), stop)
        f = savepath / f"{s:%Y%m%d_%H%M}_{e:%Y%m%d_%H%M}.parquet"
        if f.exists():
            continue
        try:
            t = query(s, e, **kwargs)
            if t is not None:
                getattr(t, "data", t).to_parquet(f)
        except Exception as ex:
            print(f"{f.name} failed: {type(ex).__name__}: {ex}"); traceback.print_exc()