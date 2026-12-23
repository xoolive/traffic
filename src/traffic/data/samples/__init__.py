from __future__ import annotations

import types
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Union, cast

import pandas as pd

from ...core import Airspace, Flight, Traffic

if TYPE_CHECKING:
    from ..resolver.route import ResolvedRoute

_current_dir = Path(__file__).parent
# flights recorded on board, with their resolved flight plans: the
# ADS-B (DF17, DF18) and Comm-B (DF20, DF21) frames of the aircraft
_onboard = sorted(f.stem for f in (_current_dir / "onboard").glob("*.parquet"))

__all__ = [
    *sorted(f.stem[:-5] for f in _current_dir.glob("**/*.json.gz")),
    *_onboard,
    *(f"{name}_raw" for name in _onboard),
    # recorded on board, with all the decoded frames (no flight plan)
    *sorted(
        f.name.split(".")[0]
        for f in (_current_dir / "onboard").glob("*.jsonl.zst")
    ),
]


@lru_cache()
def get_flight(filename: str, directory: Path) -> Flight | Traffic:
    flight: Union[None, Flight, Traffic] = None
    if (fh := directory / f"{filename}.json.gz").exists():
        flight = Traffic.from_file(fh, dtype={"icao24": str})
    if (fh := directory / f"{filename}.jsonl").exists():
        flight = Traffic.from_file(fh, dtype={"icao24": str})
    if (fh := directory / f"{filename}.jsonl.zst").exists():
        flight = Traffic.from_file(fh, dtype={"icao24": str})
    if flight is None:
        raise RuntimeError(
            f"File {filename}.json[l,l.zst,.gz] not found in {directory}"
        )
    icao24 = set(flight.data.icao24) if "icao24" in flight.data.columns else []
    if len(icao24) <= 1:
        if Flight(flight.data).split("1h").sum() == 1:
            # easier way to cast...
            flight = Flight(flight.data)
    # -- Dealing with time-like features --
    if "hour" in flight.data.columns:
        flight = flight.assign(
            hour=lambda df: pd.to_datetime(df.hour * 1e9).dt.tz_localize("utc")
        )
    if "last_position" in flight.data.columns:
        last_pos = pd.to_datetime(flight.data.last_position.to_numpy() * 1e6)
        if last_pos.tz is None:
            last_pos = last_pos.tz_localize("utc")
        flight = flight.assign(last_position=last_pos)
    return flight


def category(directory: Path) -> tuple[list[str], Callable[[str], Any]]:
    """The names and the ``__getattr__`` function of a category of samples,
    e.g. ``samples.calibration``: one file per sample, and ``traffic`` for
    all the samples of the category in one Traffic."""
    names = sorted(f.stem[:-5] for f in directory.glob("*.json.gz"))

    def __getattr__(name: str) -> None | Flight | Traffic:
        if name.startswith("__"):  # e.g. __test__, looked up by doctest
            raise AttributeError(name)
        if name == "traffic":
            return Traffic.from_flights(
                cast(Flight, get_flight(elt, directory)).assign_id(elt)
                for elt in names
            )
        if name not in names:
            return None
        return get_flight(name, directory)

    return names, __getattr__


def get_sample(
    module: types.ModuleType, name: str
) -> Union[None, "Flight", "Traffic"]:
    return getattr(module, name)  # type: ignore


def assign_id(t: Union[Traffic, Flight], name: str) -> Union[Traffic, Flight]:
    if "flight_id" in t.data.columns:
        return t
    if isinstance(t, Traffic):
        return cast(Traffic, t.assign_id().eval())
    else:
        return t.assign(flight_id=name)


af162: OnboardFlight  # Paris to Tokyo Haneda, 15 November 2026
af279: OnboardFlight  # Tokyo Haneda to Paris, 20 November 2026
af333: OnboardFlight  # Boston to Paris, 17 September 2026
af342: OnboardFlight  # Paris to Montréal, 14 September 2025
af7402: Flight  # Paris to Toulouse, 6 July 2024, all frames decoded
airbus_tree: Flight
belevingsvlucht: Flight
elal747: Flight
lfbo_tma: Airspace
noisy_landing: Flight
quickstart: Traffic
switzerland: Traffic
texas_longhorn: Flight
zurich_airport: Traffic


def _onboard_route(name: str) -> ResolvedRoute:
    import json

    from ..resolver.route import ResolvedRoute

    spec = json.loads(
        (_current_dir / "onboard" / f"{name}.route.json").read_text()
    )
    return ResolvedRoute(spec["segments"], spec["route"])


def _onboard_raw(name: str) -> Any:
    from ..adsb.decode import RawData

    return RawData(
        pd.read_parquet(_current_dir / "onboard" / f"{name}.parquet")
    )


class OnboardFlight(Flight):
    """A flight recorded on board, with its flight plan resolved on the AIRAC
    cycle of the day (``route``), for the examples of the documentation.

    The flights derived from it (e.g. with ``.between()``) do not carry the
    route."""

    route: ResolvedRoute


def _onboard_flight(name: str) -> OnboardFlight:
    """The frames decoded, resampled every second."""
    decoded = _onboard_raw(name).decode()
    if decoded is None:
        raise RuntimeError(f"No message decoded in sample {name}")
    flight = Flight(decoded.data.sort_values("timestamp"))
    sample = OnboardFlight(flight.resample("1s").assign(flight_id=name).data)
    sample.route = _onboard_route(name)
    return sample


@lru_cache()
def __getattr__(name: str) -> Any:
    if name in _onboard:
        return _onboard_flight(name)
    if name.endswith("_raw") and name[:-4] in _onboard:
        return _onboard_raw(name[:-4])
    if name == "lfbo_tma":
        return Airspace.from_file(_current_dir / "airspaces" / "LFBOTMA.json")
    filelist = list(_current_dir.glob(f"**/{name}.json*"))
    if len(filelist) == 0:
        msg = f"File {name}.json.gz not found in available samples"
        raise AttributeError(msg)
    return get_flight(name, filelist[0].parent)
