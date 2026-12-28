import logging
from typing import TYPE_CHECKING, Any, Dict

from httpx import Client

from .. import aircraft_db_path, cache_path, config

if TYPE_CHECKING:
    from .adsb.opensky import OpenSky
    from .basic.aircraft import Aircraft
    from .basic.airports import Airports
    from .basic.airspaces import Airspaces
    from .basic.airways import Airways
    from .basic.fixes import Fixes
    from .basic.navaid import Navaids
    from .basic.runways import Runways
    from .eurocontrol.ddr.allft import AllFT

# Parse configuration and input specific parameters in below classes

__all__ = [
    "AllFT",
    "Navaids",
    "aircraft",
    "airports",
    "airspaces",
    "airways",
    "client",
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
opensky: "OpenSky"
client: Client


_cached_imports: Dict[str, Any] = dict()

#: The former parsers of the AIRAC data, and what replaces them
_REMOVED = {
    "aixm_airports": 'airports.source("eurocontrol_aixm")',
    "aixm_airspaces": 'airspaces.source("eurocontrol_aixm")',
    "aixm_airways": 'airways.source("eurocontrol_aixm")',
    "aixm_navaids": 'navaids.source("eurocontrol_aixm")',
    "ddr_airspaces": 'airspaces.source("eurocontrol_ddr")',
    "ddr_airways": 'airways.source("eurocontrol_ddr")',
    "ddr_freeroute": 'freeroute.source("eurocontrol_ddr")',
    "ddr_navaids": 'navaids.source("eurocontrol_ddr")',
    "eurofirs": 'airspaces.type("FIR")["LFBB"]',
}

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

    if name in _REMOVED:
        raise AttributeError(
            f"traffic.data.{name} has been removed: the AIRAC data are read "
            f"by the resolver (thrust), e.g. {_REMOVED[name]}"
        )

    if name == "nm_b2b":
        raise NotImplementedError(
            "This has been deprecated from traffic."
            "Please install optional library pyb2b instead."
        )

    if name == "AllFT":
        from .eurocontrol.ddr.allft import AllFT

        return AllFT

    raise AttributeError(f"module {__name__} has no attribute {name}")
