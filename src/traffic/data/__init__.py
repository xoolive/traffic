import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

from httpx import Client

from .. import aircraft_db_path, cache_path, config, config_file


def _latest_airac(provider: str) -> None | str:
    """The latest cycle of a provider in the ``[airac.*]`` sections of the
    configuration file."""
    from .resolver.airac import read_config, select_cycle

    entry = read_config(config).get(provider)
    if entry is None or not (cycles := entry.all()):
        return None
    return select_cycle(cycles, None, None)[1].as_posix()


def _aixm_path() -> None | str:
    return _latest_airac("eurocontrol.aixm")


def _ddr_path() -> None | str:
    return _latest_airac("eurocontrol.ddr")


if TYPE_CHECKING:
    from .adsb.opensky import OpenSky
    from .basic.aircraft import Aircraft
    from .basic.airports import Airports
    from .basic.airspaces import Airspaces
    from .basic.airways import Airways
    from .basic.fixes import Fixes
    from .basic.navaid import Navaids
    from .basic.runways import Runways
    from .eurocontrol.aixm.airports import AIXMAirportParser
    from .eurocontrol.aixm.airspaces import AIXMAirspaceParser
    from .eurocontrol.aixm.navpoints import AIXMNavaidParser
    from .eurocontrol.aixm.routes import AIXMRoutesParser
    from .eurocontrol.ddr.airspaces import DDRAirspaceParser
    from .eurocontrol.ddr.allft import AllFT
    from .eurocontrol.ddr.navpoints import DDRNavaids
    from .eurocontrol.ddr.routes import DDRRoutes
    from .eurocontrol.eurofirs import Eurofirs

# Parse configuration and input specific parameters in below classes

__all__ = [
    "AllFT",
    "Navaids",
    "aircraft",
    "airports",
    "airspaces",
    "airways",
    "aixm_airports",
    "aixm_airspaces",
    "aixm_airways",
    "aixm_navaids",
    "client",
    "ddr_airspaces",
    "ddr_airways",
    "ddr_freeroute",
    "ddr_navaids",
    "eurofirs",
    "fixes",
    "freeroute",
    "navaids",
    "opensky",
    "runways",
]

aircraft: "Aircraft"
airports: "Airports"
airways: "Airways"
airspaces: "Airspaces"
freeroute: "Airspaces"
fixes: "Fixes"
navaids: "Navaids"
runways: "Runways"
aixm_airports: "AIXMAirportParser"
aixm_airspaces: "AIXMAirspaceParser"
aixm_airways: "AIXMRoutesParser"
aixm_navaids: "AIXMNavaidParser"
ddr_airspaces: "DDRAirspaceParser"
ddr_airways: "DDRRoutes"
ddr_navaids: "DDRNavaids"
eurofirs: "Eurofirs"
opensky: "OpenSky"
client: Client


_cached_imports: Dict[str, Any] = dict()

_log = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    res: Any
    if name in _cached_imports.keys():
        return _cached_imports[name]

    if name == "aircraft":
        from .basic.aircraft import Aircraft

        Aircraft.cache_path = cache_path

        if aircraft_db_path is not None and aircraft_db_path != "":
            res = Aircraft.from_file(aircraft_db_path)
            rename_cols = dict(
                (value, key)  # yes, reversed...
                for key, value in config["aircraft"].items()
                if key != "database"
            )
            if len(rename_cols) > 0:
                res = res.rename(columns=rename_cols)
        else:
            res = Aircraft()
        _cached_imports[name] = res.fillna("")
        return res.fillna("")

    if name == "airports_fr24":
        from .basic.airports import Airports

        Airports.cache_path = cache_path
        res = Airports()
        res._src = "fr24"
        _cached_imports[name] = res
        return res

    if name == "airports":
        from .basic.airports import Airports

        Airports.cache_path = cache_path
        res = Airports()
        _cached_imports[name] = res
        return res

    if name == "airways":
        from .basic.airways import Airways

        Airways.cache_path = cache_path
        res = Airways()
        _cached_imports[name] = res
        return res

    if name == "airspaces":
        from .basic.airspaces import Airspaces

        res = Airspaces()
        _cached_imports[name] = res
        return res

    if name == "freeroute":
        from .basic.airspaces import Airspaces

        res = Airspaces().fra
        _cached_imports[name] = res
        return res

    if name == "eurofirs":
        from .eurocontrol.eurofirs import eurofirs

        return eurofirs

    if name == "navaids":
        from .basic.navaid import Navaids

        Navaids.cache_path = cache_path
        res = Navaids()
        _cached_imports[name] = res
        return res

    if name == "fixes":
        from .basic.fixes import Fixes

        res = Fixes()
        _cached_imports[name] = res
        return res

    if name == "aixm_navaids":  # coverage: ignore
        from .eurocontrol.aixm.navpoints import AIXMNavaidParser

        AIXMNavaidParser.cache_path = cache_path
        res = AIXMNavaidParser.from_file(Path(_aixm_path() or ""))
        _cached_imports[name] = res
        return res

    if name == "aixm_airways":  # coverage: ignore
        from .eurocontrol.aixm.routes import AIXMRoutesParser

        AIXMRoutesParser.cache_path = cache_path
        res = AIXMRoutesParser.from_file(Path(_aixm_path() or ""))
        _cached_imports[name] = res
        return res

    if name == "aixm_airports":  # coverage: ignore
        from .eurocontrol.aixm.airports import AIXMAirportParser

        AIXMAirportParser.cache_path = cache_path
        res = AIXMAirportParser(
            data=None,
            aixm_path=Path(path) if (path := _aixm_path()) else None,
        )
        _cached_imports[name] = res
        return res

    if name == "aixm_airspaces":  # coverage: ignore
        from .eurocontrol.aixm.airspaces import AIXMAirspaceParser

        AIXMAirspaceParser.cache_path = cache_path
        res = AIXMAirspaceParser(
            data=None,
            aixm_path=Path(path) if (path := _aixm_path()) else None,
        )
        _cached_imports[name] = res
        return res

    if name == "ddr_airspaces":  # coverage: ignore
        from .eurocontrol.ddr.airspaces import DDRAirspaceParser

        if (path := _ddr_path()) is not None:  # coverage: ignore
            DDRAirspaceParser.ddr_path = Path(path)
        res = DDRAirspaceParser(data=None, config_file=config_file)
        _cached_imports[name] = res
        return res

    if name == "ddr_freeroute":  # coverage: ignore
        from .eurocontrol.ddr.freeroute import DDRFreeRouteParser

        if (path := _ddr_path()) is not None:  # coverage: ignore
            DDRFreeRouteParser.ddr_path = Path(path)
        res = DDRFreeRouteParser(data=None, config_file=config_file)
        _cached_imports[name] = res
        return res

    if name == "ddr_navaids":  # coverage: ignore
        from .eurocontrol.ddr.navpoints import DDRNavaids

        res = DDRNavaids.from_file(_ddr_path() or "")
        _cached_imports[name] = res
        return res

    if name == "ddr_airways":
        from .eurocontrol.ddr.routes import DDRRoutes

        if (path := _ddr_path()) is not None:  # coverage: ignore
            DDRRoutes.ddr_path = Path(path)
        res = DDRRoutes()
        _cached_imports[name] = res
        return res

    if name == "opensky":
        from .adsb.opensky import OpenSky

        res = OpenSky()
        _cached_imports[name] = res
        return res

    if name == "runways":
        from .basic.runways import Runways

        Runways.cache_path = cache_path
        res = Runways()
        _cached_imports[name] = res
        return res

    if name == "client":
        res = Client(follow_redirects=True, verify=False)
        _cached_imports[name] = res
        return res

    if name == "nm_b2b":
        raise NotImplementedError(
            "This has been deprecated from traffic."
            "Please install optional library pyb2b instead."
        )

    if name == "AllFT":
        from .eurocontrol.ddr.allft import AllFT

        return AllFT

    raise AttributeError(f"module {__name__} has no attribute {name}")
