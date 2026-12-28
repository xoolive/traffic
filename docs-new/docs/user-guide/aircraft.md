# Aircraft information

The `aircraft` database matches the transponder address (`icao24`) of an
aircraft with its registration, its type and its model. By default, traffic
downloads the
[OpenSky aircraft database](https://opensky-network.org/aircraft-database)
the first time it is needed, then keeps it in the cache.

Keeping such a database up to date, and legally, is an arduous task: traffic
lets you add your own files, and the BaseStation database of
[jetvision.de](https://jetvision.de/), before the OpenSky database (see
[below](#several-databases)).

## Looking up an aircraft

`aircraft.get()` returns the aircraft matching a transponder address or a
registration:

```python
from traffic.data import aircraft

aircraft.get("F-GFKY")
```

<!-- output -->

```text
Tail(icao24='391558', registration='F-GFKY', typecode='A320', flag='🇫🇷')
```

<!-- /output -->

The bracket notation returns a subset of the database, even when the result
is unique, and `aircraft.query()` filters the database with regular
expressions on its columns, e.g. the EC145 helicopters registered in France:

```python
aircraft.query(registration="^F-", model="EC45").data.head()
```

<!-- output -->
<div class="dataframe" markdown>

| icao24   | registration | typecode | serial  | owner | operator | model                     | age        |
| -------- | ------------ | -------- | ------- | ----- | -------- | ------------------------- | ---------- |
| `3856fb` | `F-WJXL`     | `EC45`   |         |       |          |                           |            |
| `398492` | `F-HBES`     | `EC45`   | `21070` |       |          | `Airbus Helicopters H145` | `Jan 2021` |
| `398620` | `F-HBRA`     | `EC45`   | `21020` |       |          | `Airbus Helicopters H145` |            |
| `39880e` | `F-HCAO`     | `EC45`   | `21210` |       |          | `Airbus Helicopters H145` | `Jan 2023` |
| `3988f4` | `F-HCHU`     | `EC45`   | `20183` |       | `SAMU`   | `Airbus Helicopter H145`  |            |

</div>
<!-- /output -->

## Type of aircraft

The `typecode` column holds the ICAO aircraft type designator (`A320`,
`B738`, `EC35`). ICAO Doc 8643 also describes each type with a
three-character code: `L2J` for a landplane with two jet engines, `H1T` for
a helicopter with one turboshaft engine. `enrich_type()` adds this
description to any database with a `typecode` column:

- `type_description`: the code, e.g. `L2J`;
- `category`: landplane, seaplane, amphibian, gyrocopter, helicopter or
  tiltrotor;
- `engine_count`: a string, as `C` stands for coupled engines;
- `engine_type`: jet, turboprop (or turboshaft), piston, electric or rocket.

```python
types = aircraft.query('typecode in ["A320", "B738", "EC35", "C172", "DHC6"]')
types.enrich_type().data[
    ["registration", "typecode", "type_description", "category", "engine_count", "engine_type"]
].drop_duplicates("typecode")
```

<!-- output -->
<div class="dataframe" markdown>

| registration | typecode | type_description | category     | engine_count | engine_type |
| ------------ | -------- | ---------------- | ------------ | ------------ | ----------- |
| `HL8048`     | `B738`   | `L2J`            | `landplane`  | `2`          | `jet`       |
| `C9-ACE`     | `A320`   | `L2J`            | `landplane`  | `2`          | `jet`       |
| `ZS-AFI`     | `C172`   | `L1P`            | `landplane`  | `1`          | `piston`    |
| `SU-CBU`     | `EC35`   | `H2T`            | `helicopter` | `2`          | `turboprop` |
| `TS-LSF`     | `DHC6`   | `L2T`            | `landplane`  | `2`          | `turboprop` |

</div>
<!-- /output -->

The ICAO table may not be redistributed, but the OpenSky aircraft database
carries the same description for each aircraft. traffic ships a table which
maps each type designator to its most frequent description in the OpenSky
database (the description depends on the type designator alone, except for
a handful of typing errors). The script
[`scripts/aircraft_types.py`](https://github.com/xoolive/traffic/blob/master/scripts/aircraft_types.py)
explains how it is generated. The idea comes from a
[contribution](https://github.com/xoolive/traffic/pull/584) by Miguel Pinto.

On trajectories, `Traffic.enrich_type()` first looks up the typecode in the
aircraft database, if necessary. For instance, to count the trajectories of
the `switzerland` sample by category and type of engines, or to remove
helicopters:

```python
from traffic.data.samples import switzerland

enriched = switzerland.enrich_type()
(
    enriched.data.drop_duplicates(["icao24", "callsign"])
    .value_counts(["category", "engine_type"], dropna=False)
    .rename("trajectories")
    .reset_index()
)
```

<!-- output -->
<div class="dataframe" markdown>

| category     | engine_type | trajectories |
| ------------ | ----------- | -----------: |
| `landplane`  | `jet`       |         1197 |
|              |             |           37 |
| `landplane`  | `piston`    |            7 |
| `landplane`  | `turboprop` |            1 |
| `helicopter` | `turboprop` |            1 |

</div>
<!-- /output -->

```python
no_helicopters = enriched.query('category != "helicopter"')
```

## Several databases

The `aircraft` database may gather several databases, in order: your own
files, the BaseStation database, then the OpenSky database. For each
aircraft, each field comes from the first database which knows it: a
registration missing from your file is taken from BaseStation, an operator
missing from BaseStation from OpenSky. The merged database is kept in the
cache until one of its sources changes.

- Your files are listed in the `[aircraft]` section of the configuration
  file, one per line: BaseStation databases (`.sqb`), or any table pandas can
  open (`.csv`, `.csv.gz`, `.parquet`…) with at least the columns `icao24`
  (the hexadecimal transponder address), and `registration` or `typecode`
  (the ICAO aircraft type designator), and possibly `model`, `operator`,
  `owner`.
- The BaseStation database of [jetvision.de](https://jetvision.de/) (1.3
  million aircraft) is downloaded into the cache with
  `aircraft.download_basestation()`, or given by its path
  (`basestation = ...`), e.g. the copy of another application.
- The OpenSky database is downloaded the first time it is needed;
  `aircraft.download_opensky()` downloads its latest version.

If the columns of your files have other names, map them in the
configuration file:

```ini
[aircraft]
database = /home/user/Downloads/aircraft_db.csv
           /home/user/Downloads/my_aircraft.csv.gz
basestation = /home/user/Downloads/basestation.sqb

icao24 = icao
registration = regid
typecode = mdl
model = type
```
