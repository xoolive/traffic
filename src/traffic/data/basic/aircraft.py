# ruff: noqa: E501
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import re
import zipfile
from configparser import ConfigParser
from functools import reduce
from pathlib import Path
from typing import Any, ClassVar, Dict, Sequence, TypeVar

import rich.repr

import pandas as pd

from ...core import tqdm
from ...core.mixins import DataFrameMixin, FormatMixin
from .. import client

_log = logging.getLogger(__name__)

json_path = Path(__file__).parent / "patterns.json"

registration_patterns = list(
    dict(
        (k, int(v[2:], 16) if k in ["start", "end"] else v)
        for (k, v) in elt.items()
    )
    for elt in json.loads(json_path.read_text())["registers"]
)

# The description of aircraft types, after ICAO Doc 8643: a three-character
# code (e.g. L2J) for the category of aircraft, the number of engines (C for
# coupled engines driving a single propeller) and the type of engines.
# The table maps each type designator (typecode) to its description: see
# scripts/aircraft_types.py for how it is generated.
# Contributed by Miguel Pinto (#584), for issue #176.
aircraft_types_path = Path(__file__).parent / "aircraft_types.csv"

AIRCRAFT_CATEGORIES = {
    "L": "landplane",
    "S": "seaplane",
    "A": "amphibian",
    "G": "gyrocopter",
    "H": "helicopter",
    "T": "tiltrotor",
}
ENGINE_TYPES = {
    "J": "jet",
    "T": "turboprop",  # or turboshaft, for helicopters
    "P": "piston",
    "E": "electric",
    "R": "rocket",
}
TYPE_COLUMNS = ["type_description", "category", "engine_count", "engine_type"]
TYPE_PATTERN = r"([LSAGHT])([1-8C])([JTPER])"


def aircraft_types() -> pd.DataFrame:
    """The description of each type designator, decoded."""
    table = pd.read_csv(aircraft_types_path, keep_default_na=False)
    parts = table.type_description.str.extract(f"^{TYPE_PATTERN}$")
    return table.assign(
        category=parts[0].map(AIRCRAFT_CATEGORIES),
        engine_count=parts[1],  # a string: C for coupled engines
        engine_type=parts[2].map(ENGINE_TYPES),
    )


def enrich_type(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the description of the type of aircraft in the typecode column.

    Types not in the table (or no type) get empty values.
    """
    if "typecode" not in df.columns:
        raise ValueError("A typecode column is necessary")
    return df.drop(columns=[c for c in TYPE_COLUMNS if c in df.columns]).merge(
        aircraft_types(), on="typecode", how="left"
    )


def pia_candidate(df: pd.DataFrame) -> pd.DataFrame:
    """Returns subsets of dataframes which could be part of the PIA program.

    PIA stands for Private ICAO Address.
    Check https://doi.org/10.2514/1.I010938 for more details

    - registration should be between N41000 (0xA4D691) and N42 (0xA4F946)
    - callsign should start starts with DCM or FFL
    - registration number in the CAR is reserved by SBS PROGRAM OFFICE.

    """
    return (
        df.assign(_tmp=lambda df: df.icao24.apply(int, base=16))
        .query(
            "0xA4D691 <= _tmp < 0xA4F946 and "
            '(callsign.str.startswith("DCM") or callsign.str.startswith("FFL"))'
        )
        .drop(columns=["_tmp"])
    )


def country(reg: Dict[str, str]) -> Dict[str, Any]:
    # First, search the country based on the registered address intervals
    icao24 = int(reg["icao24"], 16)
    candidate = next(
        (
            elt
            for elt in registration_patterns
            if "start" in elt.keys() and elt["start"] <= icao24 <= elt["end"]
        ),
        None,
    )

    # If not found or suspicious (Unassigned), look at the tail number pattern
    candidate_country = (
        "" if candidate is None else str(candidate.get("country", ""))
    )
    if (
        candidate is None or candidate_country.startswith("Unassigned")
    ) and "registration" in reg.keys():
        candidate = next(
            (
                elt
                for elt in registration_patterns
                if "pattern" in elt
                and re.match(str(elt["pattern"]), reg["registration"])
            ),
            None,
        )

    # Still nothing? Give up...
    if candidate is None:
        return {"country": "Unknown", "flag": "🏳", "tooltip": "Unknown"}

    # It could be possible to be more specific with categories
    # Also some tail numbers are attributed to different countries within
    #   the same ICAO address range

    if "registration" in reg.keys() and "categories" in candidate.keys():
        categories = candidate.get("categories", [])
        if not isinstance(categories, list):
            categories = []
        precise = next(
            (
                elt
                for elt in categories
                if "pattern" in elt
                and re.match(str(elt["pattern"]), reg["registration"])
            ),
            None,
        )
        if precise is not None:
            candidate = {**candidate, **precise}

    return candidate


#: Where the OpenSky Network publishes its aircraft database
OPENSKY_METADATA = "https://s3.opensky-network.org/data-samples"
#: Where jetvision.de publishes its BaseStation database
BASESTATION_URL = "https://jetvision.de/resources/sqb_databases/basestation.zip"

#: The columns of a BaseStation database (table Aircraft), as in traffic
BASESTATION_COLUMNS = {
    "ModeS": "icao24",
    "Registration": "registration",
    "ICAOTypeCode": "typecode",
    "Type": "model",
    "Manufacturer": "manufacturername",
    "RegisteredOwners": "owner",
    "OperatorFlagCode": "operatoricao",
    "SerialNo": "serialnumber",
    "YearBuilt": "built",
}


def _normalized(frame: pd.DataFrame) -> pd.DataFrame:
    """The addresses in lower case and the type designators in upper case,
    as in the OpenSky database."""
    frame = frame.astype({"icao24": str})
    frame["icao24"] = frame["icao24"].str.strip().str.lower()
    if "typecode" in frame.columns:
        frame["typecode"] = frame["typecode"].fillna("").astype(str)
        frame["typecode"] = frame["typecode"].str.strip().str.upper()
    return frame


def read_basestation(path: str | Path) -> pd.DataFrame:
    """The aircraft of a BaseStation database (``basestation.sqb``, as
    jetvision.de publishes it), with the names of the columns of traffic
    (see ``BASESTATION_COLUMNS``)."""
    import sqlite3

    uri = f"file:{Path(path).expanduser().as_posix()}?mode=ro&immutable=1"
    columns = ", ".join(BASESTATION_COLUMNS)
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as connection:
        frame = pd.read_sql_query(f"SELECT {columns} FROM Aircraft", connection)
    return _normalized(frame.rename(columns=BASESTATION_COLUMNS))


def read_aircraft_file(
    path: str | Path, columns: None | dict[str, str] = None
) -> pd.DataFrame:
    """An aircraft database of the user: a BaseStation database (``.sqb``),
    or a table (``.csv``, ``.csv.gz``, ``.parquet``…), its columns renamed
    after ``columns`` (``{"icao": "icao24"}``)."""
    file = Path(path).expanduser()
    if file.suffix.lower() in (".sqb", ".sqlite", ".db"):
        return read_basestation(file)
    if file.suffix.lower() == ".parquet":
        frame = pd.read_parquet(file)
    elif ".csv" in file.suffixes:
        frame = pd.read_csv(file, dtype=str, keep_default_na=False)
    else:
        frame = DataFrameMixin.from_file(file).data  # type: ignore[union-attr]
    return _normalized(frame.rename(columns=columns or {}))


def merge_aircraft(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """The aircraft databases merged by address (``icao24``), in order: for
    each field, the first database which knows it wins."""
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["icao24", "registration", "typecode"])
    if len(frames) == 1:
        return frames[0]
    data = pd.concat(
        [f.astype(object).replace("", None) for f in frames], ignore_index=True
    )
    merged = data.groupby("icao24", sort=False).first().reset_index()
    # the columns of several databases, as text (e.g. the booleans of OpenSky)
    return merged.fillna("").astype(str)


@rich.repr.auto()
class Tail(Dict[str, str], FormatMixin):
    def __getattr__(self, name: str) -> None | str:
        if name in self.keys():
            return self[name]
        return None

    def __rich_repr__(self) -> rich.repr.Result:
        yield "icao24", self["icao24"]
        yield "registration", self["registration"]
        yield "typecode", self["typecode"]
        yield "flag", self["flag"]
        if "category" in self.keys():
            yield "category", self["category"]


T = TypeVar("T", bound="Aircraft")


class Aircraft(DataFrameMixin):
    """By default, the OpenSky aircraft database is downloaded from
    https://opensky-network.org/aircraft-database

    >>> from traffic.data import aircraft

    The database can be manually downloaded or upgraded (the operation can take
    up to five minutes with a slow Internet connection), with
    :meth:`~traffic.data.basic.aircraft.Aircraft.download_opensky`

    Basic requests can be made by the bracket notation, they return **a subset
    of the database, even if the result is unique**

    >>> aircraft["F-GFKY"]  # doctest: +SKIP
      icao24   registration   typecode   model             operator     owner
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
      391558   F-GFKY         A320       Airbus A320 211   Air France   Air France

    >>> aircraft["391558"]  # doctest: +SKIP
      icao24   registration   typecode   model             operator   owner
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
      391558   F-GFKY         A320       Airbus A320 211   Air France   Air France

    Only :meth:`~traffic.data.basic.aircraft.Aircraft.get` returns a
    :class:`~traffic.data.basic.aircraft.Tail` object.

    >>> aircraft.get("F-GFKY")
    Tail(icao24='391558', registration='F-GFKY', typecode='A320', flag='🇫🇷')

    !!! tip

        Your own files and the BaseStation database of jetvision.de may
        come before the OpenSky database: for each field, the first database
        which knows it wins (see :meth:`from_sources`). List them in the
        configuration file, with the names of their columns if they differ:

    .. parsed-literal::

        [aircraft]

        database = /home/user/Downloads/aircraft_db.csv
        basestation = /home/user/Downloads/basestation.sqb

        icao24 = icao
        registration = regid
        typecode = mdl
        model = type

    """

    cache_path: Path
    columns_options: ClassVar[dict[str, dict[str, Any]]] = dict(  # type: ignore
        icao24=dict(), registration=dict(), typecode=dict(), model=dict()
    )

    def __init__(self, data: None | pd.DataFrame = None) -> None:
        if data is None:
            self.data = self.opensky_db
        else:
            self.data = data
        other_columns = ["operator", "owner", "age"]
        for column in other_columns:
            if column in self.data.columns:
                if self.columns_options is not None:
                    self.columns_options[column] = dict(max_width=30)

    @classmethod
    def from_sources(
        cls,
        files: Sequence[tuple[str | Path, dict[str, str]]] = (),
        basestation: None | str | Path = None,
    ) -> "Aircraft":
        """The aircraft databases merged by address, in order: the files of
        the user (each with the renaming of its columns), the BaseStation
        database (``basestation``, a ``.sqb`` file, else the one downloaded
        by :meth:`download_basestation`, if any), then the OpenSky database.
        For each field, the first database which knows it wins.

        The merged database is kept in the cache, until one of its sources
        changes."""
        sources: list[tuple[str, Any]] = [
            ("file", (Path(path).expanduser(), columns))
            for path, columns in files
        ]
        if basestation is not None:
            sources.append(("basestation", Path(basestation).expanduser()))
        elif (cls.cache_path / "basestation.parquet").exists():
            sources.append(("parquet", cls.cache_path / "basestation.parquet"))
        if not sources:
            return cls()
        opensky = cls.cache_path / "opensky_db.parquet"
        if not opensky.exists():
            cls().download_opensky()
        sources.append(("parquet", opensky))

        def stamp(kind: str, spec: Any) -> str:
            path = spec[0] if kind == "file" else spec
            stat = path.stat()
            return f"{kind}:{spec}:{stat.st_mtime_ns}:{stat.st_size}"

        key = hashlib.sha1(
            "|".join(stamp(*s) for s in sources).encode()
        ).hexdigest()[:12]
        cached = cls.cache_path / f"aircraft_{key}.parquet"
        if cached.exists():
            _log.info("Loading the merged aircraft database")
            return cls(pd.read_parquet(cached))

        frames = []
        for kind, spec in sources:
            _log.info(f"Reading the aircraft of {spec}")
            if kind == "file":
                frames.append(read_aircraft_file(*spec))
            elif kind == "basestation":
                frames.append(read_basestation(spec))
            else:
                frames.append(_normalized(pd.read_parquet(spec)))
        merged = merge_aircraft(frames)
        for former in cls.cache_path.glob("aircraft_*.parquet"):
            former.unlink()
        merged.to_parquet(cached)
        return cls(merged)

    @classmethod
    def from_config(
        cls, config: ConfigParser, database: None | str = None
    ) -> "Aircraft":
        """The aircraft databases of the section ``[aircraft]`` of the
        configuration file (see :meth:`from_sources`): ``database``, the
        files of the user, one per line (or ``database``, e.g. the variable
        ``TRAFFIC_AIRCRAFTDB``), ``basestation``, a BaseStation database,
        and the renaming of the columns of the files (``icao24 = icao``)."""
        section = config["aircraft"] if config.has_section("aircraft") else {}
        if database is None:
            database = section.get("database", "")
        files = [line.strip() for line in database.splitlines() if line.strip()]
        columns = {
            value: key  # the name in the file, as the name in traffic
            for key, value in section.items()
            if key not in ("database", "basestation")
            and key not in config.defaults()
        }
        basestation = section.get("basestation", "").strip() or None
        return cls.from_sources([(f, columns) for f in files], basestation)

    @classmethod
    def download_basestation(cls) -> None:  # coverage: ignore
        """Downloads the BaseStation database of jetvision.de into the cache,
        where :meth:`from_sources` finds it (about 100 MB to download, 1.3
        million aircraft)."""
        _log.warning("Downloading the BaseStation database (jetvision.de)")
        response = client.get(BASESTATION_URL)
        response.raise_for_status()
        sqb = cls.cache_path / "basestation.sqb"
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            name = next(
                n for n in archive.namelist() if n.lower().endswith(".sqb")
            )
            sqb.write_bytes(archive.read(name))
        try:
            read_basestation(sqb).to_parquet(
                cls.cache_path / "basestation.parquet"
            )
        finally:
            sqb.unlink()

    def download_opensky(self) -> None:  # coverage: ignore
        """Downloads the latest version of the OpenSky aircraft database
        (``aircraft-database-complete-YYYY-MM.csv``).

        Reference: https://opensky-network.org/datasets/#metadata/

        """

        _log.warning("Downloading OpenSky aircraft database")
        listing = client.get(f"{OPENSKY_METADATA}?prefix=metadata/")
        names = re.findall(
            r"<Key>(metadata/aircraft-database-complete-[\d-]+\.csv)</Key>",
            listing.text,
        )
        name = max(names) if names else "metadata/aircraftDatabase.csv"
        f = client.get(f"{OPENSKY_METADATA}/{name}")
        total = int(f.headers["Content-Length"])
        buffer = io.BytesIO()
        for chunk in tqdm(
            f.iter_bytes(chunk_size=1024),
            total=total // 1024 + 1 if total % 1024 > 0 else 0,
            desc="download",
        ):
            buffer.write(chunk)

        buffer.seek(0)
        data = pd.read_csv(
            buffer,
            dtype=str,
            quotechar="'" if names else '"',
            engine="c",
            keep_default_na=False,
        )
        # the names of the columns of the former files
        renamed = {"icaoAircraftClass": "icaoaircrafttype"}
        self.data = _normalized(
            data.rename(
                columns=lambda c: (
                    renamed.get(c)
                    or (c if c == "categoryDescription" else c.lower())
                )
            ).query("icao24 != ''")
        )
        self.data.to_parquet(self.cache_path / "opensky_db.parquet")

    @property
    def opensky_db(self) -> pd.DataFrame:
        if not (self.cache_path / "opensky_db.parquet").exists():
            self.download_opensky()
        _log.info("Loading OpenSky aircraft database")
        return pd.read_parquet(self.cache_path / "opensky_db.parquet")

    def enrich_type(self: T) -> T:
        """Adds the description of the aircraft type, from its typecode.

        The description comes from ICAO Doc 8643, through a table shipped
        with traffic (generated by ``scripts/aircraft_types.py`` from the
        OpenSky aircraft database), so it works with any aircraft database
        with a ``typecode`` column:

        - ``type_description``: the code, e.g. ``L2J``;
        - ``category``: landplane, seaplane, amphibian, gyrocopter,
          helicopter or tiltrotor;
        - ``engine_count``: a string, as C stands for coupled engines;
        - ``engine_type``: jet, turboprop (or turboshaft), piston, electric
          or rocket.

        Unknown types (and gliders, balloons, etc.) get empty values.

        >>> from traffic.data import aircraft
        >>> enriched = aircraft.query('typecode == "EC35"').enrich_type()
        >>> enriched.data.category.unique().tolist()
        ['helicopter']
        """
        return self.__class__(enrich_type(self.data))

    def __getitem__(self: T, key: Any) -> Any:
        """Requests an aircraft by icao24 or registration (exact match)."""

        if isinstance(key, str):
            df = self.data[
                (self.data.icao24 == key.lower())
                | (self.data.registration == key.upper())
            ]
        elif isinstance(key, list):
            lower = {elt.lower() for elt in key}
            upper = {elt.upper() for elt in key}
            df = self.data[
                self.data.icao24.isin(lower)
                | self.data.registration.isin(upper)
            ]
        else:
            return super().__getitem__(key)

        if df.shape[0] == 0:
            return None
        return self.__class__(df)

    def get_unique(self, name: str) -> None | Tail:
        _log.warning("Use .get() function instead", DeprecationWarning)
        return self.get(name)

    def get(self, name: str) -> None | Tail:
        """Returns information about an aircraft based on its icao24 or
        registration information as a dictionary. Only the first aircraft
        matching the pattern passed in parameter is returned.

        Country information are based on the icao24 identifier, category
        information are based on the registration information.

        :param name: the icao24 identifier or the tail number of the aircraft

        >>> from traffic.data import aircraft
        >>> aircraft.get("F-GFKY")
        Tail(icao24='391558', registration='F-GFKY', typecode='A320', flag='🇫🇷')
        """
        df = self[name]
        if df is None:
            return None
        return Tail({**dict(df.data.iloc[0]), **country(dict(df.data.iloc[0]))})

    def operator(self: T, name: str) -> None | T:
        """Requests an aircraft by owner or operator (fuzzy match).

        :param name: the owner or operator of the aircraft

        >>> aircraft.operator("British Antarctic")  # doctest: +SKIP
          icao24   registration   typecode   model   operator
         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
          4241f4   VP-FBB         DHC6               British Antarctic Survey
          4241f5   VP-FBL         DHC6               British Antarctic Survey
          4241f6   VP-FAZ         DHC6               British Antarctic Survey
          43be5b   VP-FBQ         DHC7               British Antarctic Survey

        The name is searched (case insensitive) in the operator and owner
        columns, and compared with the ICAO code of the operator: in the
        OpenSky database, the operator column is often empty and the airline
        only appears in the other columns.

        """
        mask = pd.Series(False, index=self.data.index)
        for column in ["operator", "owner"]:
            if column in self.data.columns:
                mask |= (
                    self.data[column]
                    .astype(str)
                    .str.contains(name, case=False, regex=False)
                )
        if "operatoricao" in self.data.columns:
            mask |= self.data["operatoricao"].astype(str) == name.upper()
        if not mask.any():
            return None
        return self.__class__(self.data[mask])

    def stats(self: T, name: str) -> None | pd.DataFrame:
        """Computes stats of owned or operated aircraft (fuzzy match).

        :param name: the owner or operator of the aircraft

        >>> aircraft.stats("Air France")  # doctest: +SKIP
                                    model  icao24
        typecode
        A318              Airbus A318-111      16
        A319              Airbus A319-113      37
        A320              Airbus A320-214      48
        A321              Airbus A321-212      20
        A332              Airbus A330-203      15
        ...
        """
        subset = self.operator(name)
        if subset is None:
            return None
        return (
            subset.drop_duplicates("icao24")
            .groupby("typecode")
            .agg(dict(model="max", icao24="count"))
        )

    def model(self: T, name: str) -> None | T:
        """Requests an aircraft by model or typecode (fuzzy match).

        :param name: the model or the typecode of the aircraft

        >>> aircraft.model("A320")  # doctest: +SKIP
          icao24   registration   typecode   model         operator   owner
         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
          38005a   F-WWBA         A320       Airbus A320   Airbus     Airbus
          38009a   F-WWDA         A20N       Airbus A320   Airbus     Airbus
          38019a   F-WWIA         A20N       Airbus A320   Airbus     Airbus
          3801ba   F-WWIB         A20N       Airbus A320   Airbus     Airbus
          3801da   F-WWIC         A20N       Airbus A320   Airbus     Airbus
          3801fa   F-WWID         A20N       Airbus A320   Airbus     Airbus
          380d5a   F-WWBB         A20N       Airbus A320   Airbus     Airbus
          380d7a   F-WWBC         A20N       Airbus A320   Airbus     Airbus
          380d9a   F-WWBD         A20N       Airbus A320   Airbus     Airbus
          380dba   F-WWBF         A20N       Airbus A320   Airbus     Airbus
          ... (7021 more entries)

        """

        return self.query(
            f"model.str.contains('{name.upper()}') or "
            f"typecode.str.contains('{name.upper()}')"
        )

    def registration(self: T, name: str) -> None | T:
        """Requests an aircraft by registration (fuzzy match).

        :param name: the tail number of the aircraft
        """
        return self.query(f"registration.str.contains('{name}')")

    def query(
        self: T, query_str: str = "", *args: Any, **kwargs: Any
    ) -> None | T:
        """Combines several requests.

        :param query_str: (default: empty)
            if non empty, is passed to the :py:meth:`~pd.DataFrame.query` method

        :param kwargs: all keyword arguments correspond to the name of
            other methods which are chained if query_str is non empty

        >>> aircraft.query(registration="^F-ZB", model="EC45")  # doctest: +SKIP
          icao24   registration   typecode   model                     operator
         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
          3b780f   F-ZBQB         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b49   F-ZBQL         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b4a   F-ZBQK         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b50   F-ZBQI         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b51   F-ZBQH         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b52   F-ZBQG         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b8b   F-ZBQF         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b8c   F-ZBQF         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b8d   F-ZBQD         EC45       Airbus Helicopters H145   French Securite Civile
          3b7b8e   F-ZBQC         EC45       Airbus Helicopters H145   French Securite Civile
          ... (19 more entries)
        """
        if query_str != "":
            return super().query(query_str, *args, **kwargs)

        subs = [getattr(self, key)(value) for key, value in kwargs.items()]
        if any(elt is None for elt in subs):
            # one of the criteria matches no aircraft
            return None
        res = reduce(
            lambda a, b: a.merge(b, how="inner"),
            (elt.data for elt in subs if elt is not None),
        )
        if res.shape[0] == 0:
            return None
        return self.__class__(res)
