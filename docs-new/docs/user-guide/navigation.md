# Navigation data

Aircraft navigate with many datasets: airports and their runways, navigation
points, airways and procedures. National authorities publish them in their
Aeronautical Information Publications (AIP), in different formats, updated
every AIRAC cycle (28 days). Building a consistent and up-to-date dataset is
therefore difficult; `traffic` gathers open sources that are good enough for
most uses, and can read the AIRAC files of EUROCONTROL and of the FAA.

!!! note "Background"

    The [aeronautical information](https://mode-s.org/aviationbook/chapters/data_sources/aeronautical-information.html)
    chapter of the aviation book explains how these data are published, and
    what [AIRAC cycles](https://mode-s.org/aviationbook/chapters/data_sources/aeronautical-information.html#airac-cycles)
    are.

This page covers three families of data:

- airports, with their runways and their surface infrastructure (see
  [airport information](airports.md));
- navigation points: radio navigation aids (VOR, DME, NDB) and fixes;
- airways and procedures (SID, STAR), which connect them.

Airspaces have their own page (see [airspace information](airspace.md)).

## Navigation points

Radio navigation aids (navaids) give an aircraft its bearing (VOR, NDB) or its
distance (DME) to a station on the ground; see
[conventional radio navigation](https://mode-s.org/aviationbook/chapters/background/conventional-radio-navigation.html).
Fixes are named positions, with no radio signal. Both are used as waypoints
(see [points and navigation aids](https://mode-s.org/aviationbook/chapters/data_sources/aeronautical-information.html#points-and-navigation-aids)).

```python
from traffic.data import navaids

navaids["TOU"]
```

<!-- output -->

```text
Navaid('TOU', type='VOR', latitude=43.68083333, longitude=1.30980556, altitude=574.0, description='TOULOUSE BLAGNAC VOR-DME', frequency='117.7MHz')
```

<!-- /output -->

```python
navaids["TOU"].map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-2.json"></div>
<!-- /output -->

Identifiers are not unique in the world: `KLO` is a VOR-DME in Zurich
(Kloten), and another one in the Philippines (Kalibo).

```python
navaids.search("KLO")
```

<!-- output -->
<div class="dataframe" markdown>

| name  | type  |    latitude |    longitude | altitude | frequency | magnetic_variation | description             |
| ----- | ----- | ----------: | -----------: | -------: | --------: | -----------------: | ----------------------- |
| `KLO` | `VOR` | 11.68355278 | 122.38328056 |     50.0 |     113.0 |               -1.0 | `KALIBO VOR-DME`        |
| `KLO` | `VOR` | 47.45713889 |   8.54558333 |   1410.0 |    114.85 |                2.0 | `KLOTEN ZURICH VOR-DME` |
| `KLO` | `DME` | 11.68355278 | 122.38328056 |     50.0 |     113.0 |                    | `KALIBO VOR-DME`        |
| `KLO` | `DME` | 47.45713889 |   8.54558333 |   1410.0 |    114.85 |                    | `KLOTEN ZURICH VOR-DME` |

</div>
<!-- /output -->

Without more information, the `resolver` picks one of them, Kalibo here, and
lists the others as alternatives:

```python
from traffic.data import resolver

result = resolver.resolve(navaid="KLO")
print(result.selected.payload["description"], len(result.alternatives))
```

<!-- output -->

```text
KALIBO VOR-DME 3
```

<!-- /output -->

## Airways

Airways are named routes between navigation points, which form the network of
en-route navigation (see
[routes and route segments](https://mode-s.org/aviationbook/chapters/data_sources/aeronautical-information.html#routes-and-route-segments)
and [the structure of airways](https://mode-s.org/aviationbook/chapters/background/airspace-structure.html#route-and-airway-structure)).
`L888` crosses western China, between Southeast Asia and Europe, over the
Himalayas:

```python
from traffic.data import airways

airways["L888"]
```

<!-- output -->
<div class="notebook-output"><h4><b>Route L888</b></h4><div style="white-space: nowrap"><svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="300" height="300" viewBox="-838190.7118521017 -1105576.7689518495 1852549.0129031236 2283502.379209084" preserveAspectRatio="xMinYMin meet"><g transform="matrix(1,0,0,-1,0,72348.84130538488)"><polyline fill="none" stroke="#66cc99" stroke-width="15223.349194727227" points="-753616.5496591727,1093351.4480643054 -501035.9060457568,897471.6374663896 -276215.67869122844,720155.1758232327 -149754.0816956992,625830.2777315625 120641.11921881953,428139.4127975633 206119.1725498502,367974.9140900443 418286.4376208516,223647.80712729116 656576.9499250043,66815.5258958291 753966.3121102647,5812.120053305082 762903.0862139926,-114287.43154820628 768306.6701733007,-186905.1348739857 787710.879560904,-447674.49298731936 803874.847895839,-664898.8881207852 836666.757837788,-758774.3184416486 840131.1325767151,-768935.2049962756 875626.6121264357,-869204.110124972 929784.1388580927,-1021002.6067589205" opacity="0.8" /></g></svg></div></div>
<!-- /output -->

```python
airways["L888"].map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-6.json"></div>
<!-- /output -->

`UN869` has 52 points, from Fuerteventura (`FTV`, Canary Islands) to Cheb
(`OKG`, Czechia):

```python
airways["UN869"].map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-7.json"></div>
<!-- /output -->

## North Atlantic Tracks

Over the North Atlantic, there is no radar coverage and no airway: every day,
Shanwick (EGGX) publishes westbound tracks for the day, and Gander (CZQX)
eastbound tracks for the night. The tracks are identified by a letter, and
are valid for a few hours; flight plans refer to them by `NAT` followed by
the letter (e.g. `NATD`).

[`NATracks`](../reference/api/traffic.data.basic.nat.md) fetches the
tracks in force from the public FAA feed; `resolve()`
places the named points with the navigation data. The feed only contains the
messages in force: the tracks of the past must be stored as they are
published.

```py
from traffic.data.basic.nat import NATracks

tracks = NATracks.fetch().resolve()  # (1)!
```

1.  `fetch()` returns the tracks in force when the page is read. This page
    shows the tracks published on 16 December 2026, stored as JSON, and
    loaded with
    `NATracks.from_json("../assets/data/nat-2026-12-16.json")`.

<!-- run
from traffic.data.basic.nat import NATracks

tracks = NATracks.from_json("../assets/data/nat-2026-12-16.json").resolve()
-->

```python
tracks.data[["ident", "direction", "valid_from", "valid_to", "route", "levels"]]
```

<!-- output -->
<div class="dataframe" markdown>

| ident | direction | valid_from                  | valid_to                    | route                                               | levels                      |
| ----- | --------- | --------------------------- | --------------------------- | --------------------------------------------------- | --------------------------- |
| `V`   | `east`    | `2026-12-17 01:00:00+00:00` | `2026-12-17 08:00:00+00:00` | `NEEKO 54/50 55/40 55/30 55/20 RESNO NETKI`         | 340 350 360 370 380 390 400 |
| `W`   | `east`    | `2026-12-17 01:00:00+00:00` | `2026-12-17 08:00:00+00:00` | `RIKAL 53/50 54/40 54/30 54/20 DOGAL BEXET`         | 340 350 360 370 380 390 400 |
| `X`   | `east`    | `2026-12-17 01:00:00+00:00` | `2026-12-17 08:00:00+00:00` | `SAXAN 5230/50 5330/40 5330/30 5330/20 NEBIN OLGON` | 340 350 360 370 380 390 400 |
| `Y`   | `east`    | `2026-12-17 01:00:00+00:00` | `2026-12-17 08:00:00+00:00` | `TUDEP 52/50 53/40 53/30 53/20 MALOT GISTI`         | 340 350 360 370 380 390 400 |
| `Z`   | `east`    | `2026-12-17 01:00:00+00:00` | `2026-12-17 08:00:00+00:00` | `ALLRY 51/50 52/40 52/30 52/20 LIMRI XETBO`         | 340 350 360 370 380 390 400 |
| `A`   | `west`    | `2026-12-16 11:30:00+00:00` | `2026-12-16 19:00:00+00:00` | `BALIX 61/20 63/30 64/40 63/50 MAXAR`               | 350 360 370 400             |
| `B`   | `west`    | `2026-12-16 11:30:00+00:00` | `2026-12-16 19:00:00+00:00` | `ERAKA 60/20 62/30 63/40 62/50 PIDSO`               | 350 360 370 400             |
| `C`   | `west`    | `2026-12-16 11:30:00+00:00` | `2026-12-16 19:00:00+00:00` | `GOMUP 59/20 61/30 62/40 61/50 SAVRY`               | 350 360 370 380 390 400     |
| `D`   | `west`    | `2026-12-16 11:30:00+00:00` | `2026-12-16 19:00:00+00:00` | `DINIM 50/20 47/30 44/40 42/50 42/60 DOVEY`         | 350 360 370 390 400         |
| `E`   | `west`    | `2026-12-16 11:30:00+00:00` | `2026-12-16 19:00:00+00:00` | `SOMAX 49/20 46/30 43/40 41/50 41/60 JOBOC`         | 350 360 370 390 400         |
| `F`   | `west`    | `2026-12-16 11:30:00+00:00` | `2026-12-16 19:00:00+00:00` | `BEDRA 48/20 45/30 42/40 40/50 40/60 SLATN`         | 350 360 370 390 400         |

</div>
<!-- /output -->

Each track is a [`Route`](../reference/api/traffic.core.structure.md):

```python
from ipyleaflet import Map

m = Map(center=(55, -35), zoom=3)
for route, row in zip(tracks, tracks.data.itertuples()):
    color = "#f58518" if row.direction == "east" else "#4c78a8"
    m.add(route, color=color, with_points=False)
for route in tracks:
    for point in route.navaids:
        if point.name.isalpha():  # named points, not coordinates (54/40)
            m.add(point)
m
```

<!-- style {"layers": [{"name": "eastbound (Gander)"}, {"name": "westbound (Shanwick)"}, {"name": "named points"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-9.json"></div>
<!-- /output -->

Flight plans refer to the tracks by their letter (e.g. `NATD`): see
[flight plans](flight-plans.md) to resolve such a route on the tracks of its
date.

## Sources of data

By default, `traffic` uses open sources, independent of any AIRAC cycle and
good enough for most uses: OurAirports for the airports, and the navigation
data of X-Plane for the navaids, fixes and airways. They are not updated
every cycle: when the data of a given date matter, add the AIRAC data of
EUROCONTROL, of the FAA, or of the states, described below.

!!! note "AIXM"

    The Aeronautical Information Exchange Model (AIXM) is the XML format in
    which aeronautical information services exchange their data: airports,
    runways, navaids, designated points, routes, procedures and airspaces,
    each with its period of validity. The data sets of EUROCONTROL and of
    China are published in AIXM 5.1, one data set per AIRAC cycle.

| Source             | Airports | Fix/Navaid | Airways | Airspaces |
| ------------------ | -------- | ---------- | ------- | --------- |
| `ourairports`      | yes      | no         | no      | no        |
| `xplane`           | no       | yes        | yes     | no        |
| `eurocontrol_aixm` | yes      | yes        | yes     | yes       |
| `eurocontrol_ddr`  | yes      | yes        | yes     | yes       |
| `eaipchina_aixm`   | yes      | yes        | yes     | yes       |
| `faa_nasr`         | yes      | yes        | yes     | yes       |
| `faa_arcgis`       | yes      | yes        | yes     | yes       |
| `aiploader`        | routes   | routes     | routes  | no        |

The data of `aiploader` are only used to resolve the routes of flight plans
(see [flight plans](flight-plans.md)).

### EUROCONTROL: AIXM and DDR

EUROCONTROL distributes two data sets to registered users, one per AIRAC
cycle:

- `eurocontrol_aixm` is the AIRAC data set in AIXM 5.1, one archive per
  feature (`AirportHeliport`, `Navaid`, `DesignatedPoint`, `Route`,
  `Airspace`, the procedures…): the aeronautical data as published, in
  detail over Europe and its neighbours. Airports and navaids of the rest of
  the world are included, with less precise coordinates.
- `eurocontrol_ddr` is the environment data of the Demand Data Repository
  (DDR2), in the text formats of the tools of the Network Manager: points
  (`.nnpt`), routes (`.routes`), airports (`.arp`), airspaces and sectors
  (`.are`, `.sls`), free route areas (`.frp`). These are the airspaces and
  sectors as used for air traffic flow management; the archives of past
  cycles are kept, which helps when studying past traffic.

`eurocontrol_aixm` is preferred when both are configured.

### FAA: NASR and ArcGIS

The FAA publishes the data of the United States in two forms:

- `faa_nasr` is the National Airspace System Resources (NASR) subscription,
  one archive per 28-day cycle, downloaded from the FAA for the cycle in
  effect at a given date: airports, navaids, fixes, airways, preferred routes
  and procedures (SID, STAR). The data of a past date can be read again.
- `faa_arcgis` are the layers of the FAA open data portal (ArcGIS):
  airports, navaids, designated points, airways and airspaces as GeoJSON,
  for the current data only, cached and downloaded again when expired.

### China

The AIP data set of China, published by its civil aviation authority on
[eaipchina.cn](https://www.eaipchina.cn/) as `CN_AIP-DS_*.zip` archives (one
per AIRAC cycle, for registered users), is read as `eaipchina_aixm`.

!!! warning "Terms of use"

    The AIP data set of China is distributed to registered users, and marked
    as a trial: it is not to be used for operations. Check its terms before
    publishing data derived from it.

### Other states: aiploader

Elsewhere, the ATS routes are only published in the AIP of each state, as
web pages (eAIP) or PDF documents.
[aiploader](https://github.com/xoolive/aiploader) downloads them and parses
them, the pages of eAIPs and the tables of the PDF documents, into a common
format: one archive per edition (`<root>/<country>/<date>.tar.zst`), with
the points, airports, routes and procedures of the edition. It covers Japan
(with the SIDs and STARs of its aerodromes), Korea, Kazakhstan, Uzbekistan,
Turkmenistan, Thailand, Malaysia and Singapore. For each country, the
edition in effect at the date of the flight is read.

### North Atlantic Tracks

The North Atlantic Tracks are not an AIRAC source: they are published every
day, valid for a few hours, and their points are placed with the sources
above (see [North Atlantic Tracks](#north-atlantic-tracks)).

### In the configuration file

The AIRAC data of each provider can be listed in the configuration file
(`traffic.conf`), one section per provider: the folder of all the cycles
(`root`), where the cycle of each file or folder is read in its name
(`AIRAC_2612`, `AIRAC 2111`, `_AIRAC2612_`), and/or the path of a cycle on
its own line (`2612 = ...`):

```ini
[airac.eurocontrol.aixm]
root = ~/Documents/data/airac/eurocontrol_aixm/
# 2612 = ~/Documents/data/airac/eurocontrol_aixm/AIRAC_2612

[airac.eurocontrol.ddr]
root = ~/Documents/data/airac/eurocontrol_ddr/

[airac.eaipchina]
root = ~/Documents/data/airac/eaipchina/

[airac.faa.nasr]
root = ~/.cache/traffic/nasr/

[airac.aiploader]
root = ~/Documents/data/airac/aiploader/
```

The NASR archives (`28DaySubscription_Effective_2026-11-26.zip`) are named
after their effective date; the archives of aiploader are selected by
country. The latest cycles are also those of `airports`, `navaids`,
`airways` and `airspaces` from EUROCONTROL (`aixm_airports`,
`ddr_airspaces`, etc.). The `aixm_path` and `ddr_path` keys of the
`[global]` section are no longer read.

Source-constrained access:

```py
airports.source("faa_nasr")["KLAX"]
airports.get("LFBO", source="eurocontrol_aixm")
```

`traffic` keeps a unified `Navaid` structure; fixes are represented as
`Navaid(type="FIX", ...)`.

```py
from traffic.data import navaids, fixes

navaids["BAF"]
fixes["NARAK"]

navaids.source("faa_nasr")["BAF"]
navaids.get_fix("NARAK")
navaids.get_navaid("BAF")
```

```py
airways.source("faa_nasr")["Q448"]
```

Airspaces:

```py
from traffic.data import airspaces

airspaces.source("eurocontrol_aixm")["LFBBCTA"]
airspaces.source("faa_arcgis")["ANCHORAGE, ALASKA, TERMINAL AREA"]
airspaces.type("fra")
airspaces.fra
airspaces.search("LFBB")
```

Free route area shortcut:

```py
from traffic.data import freeroute

freeroute
airspaces.source("eurocontrol_aixm").free_route_areas()
```

## Resolver structure

The bracket operators (`airports["LFBO"]`, `navaids["NARAK"]`) remain the
most direct access to one source. The `resolver` gathers all the sources
configured, and returns for a code the candidate of each source, the best
one first: `to_frame()` lists them.

With the open sources only, the fix `NARAK` comes from X-Plane:

```python
from traffic.data import resolver

resolver.resolve(fix="NARAK").to_frame()[
    ["source", "confidence", "latitude", "longitude"]
]
```

<!-- output -->
<div class="dataframe" markdown>

| source   | confidence |    latitude |  longitude |
| -------- | ---------: | ----------: | ---------: |
| `xplane` |       0.65 | 44.29527778 | 1.74888889 |

</div>
<!-- /output -->

The AIRAC data are added for a date, which selects the cycle in effect:

```py
resolver.eurocontrol(aixm="/data/airac/eurocontrol_aixm", when="2026-12-19")
resolver.faa(
    nasr="/data/airac/faa_nasr",
    nasr_policy="effective_date",
    effective_date="2026-11-26",
)
```

<!-- run
from pathlib import Path

_airac = Path.home() / "Documents/data/airac"
resolver.eurocontrol(aixm=_airac / "eurocontrol_aixm", when="2026-12-19")
resolver.faa(
    nasr=_airac / "faa_nasr",
    nasr_policy="effective_date",
    effective_date="2026-11-26",
)
-->

```python
resolver.sources_frame().query("family != 'other'")[["family", "label", "airac"]]
```

<!-- output -->
<div class="dataframe" markdown>

| family        | label              | airac  |
| ------------- | ------------------ | ------ |
| `eurocontrol` | `eurocontrol_aixm` | `2612` |
| `faa`         | `faa_nasr`         |        |

</div>
<!-- /output -->

The data of EUROCONTROL now come first, and X-Plane is an alternative:

```python
resolver.resolve(fix="NARAK").to_frame()[
    ["source", "confidence", "latitude", "longitude"]
]
```

<!-- output -->
<div class="dataframe" markdown>

| source             | confidence |          latitude |         longitude |
| ------------------ | ---------: | ----------------: | ----------------: |
| `eurocontrol_aixm` |       0.95 | 44.29527777777778 | 1.748888888888889 |
| `xplane`           |       0.65 |       44.29527778 |        1.74888889 |

</div>
<!-- /output -->

The VORTAC `BAF` (Barnes, Massachusetts) is in the data of EUROCONTROL,
of the FAA and of X-Plane (twice, as a VOR and as a DME):

```python
resolver.resolve(navaid="BAF").to_frame()[
    ["source", "confidence", "latitude", "longitude", "description"]
]
```

<!-- output -->
<div class="dataframe" markdown>

| source             | confidence |           latitude |         longitude | description                           |
| ------------------ | ---------: | -----------------: | ----------------: | ------------------------------------- |
| `eurocontrol_aixm` |       0.95 | 42.161944444444444 | -72.7161111111111 | `BARNES`                              |
| `faa_nasr`         |       0.85 |        42.16195908 |       -72.7161995 | `BARNES WESTFIELD/SPRINGFIELD VORTAC` |
| `xplane`           |       0.65 |        42.16195833 |          -72.7162 | `BARNES WESTFIELD/SPRINGFIELD VORTAC` |
| `xplane`           |       0.65 |        42.16195833 |          -72.7162 | `BARNES WESTFIELD/SPRINGFIELD VORTAC` |

</div>
<!-- /output -->

The sources may disagree. The airway `UN869` of X-Plane still runs from
Fuerteventura (`FTV`) to Cheb (`OKG`); in the AIRAC cycle 2612 of
EUROCONTROL, only its points in Morocco remain, around Agadir (`ADM`) and
Rabat (`RBT`):

```python
result = resolver.resolve(airway="UN869")
for candidate in (result.selected, *result.alternatives):
    codes = {point["code"] for point in candidate.payload["points"]}
    print(candidate.source, len(codes), "points")
```

<!-- output -->

```text
eurocontrol_aixm 7 points
xplane 52 points
```

<!-- /output -->

`source=` restricts the resolution to one source. Outside Europe, the
coordinates of airports in the data of EUROCONTROL are rounded:

```python
import pandas as pd

pd.concat(
    resolver.resolve(airport="KLAX", source=source).to_frame()
    for source in ["eurocontrol_aixm", "faa_nasr"]
)[["source", "name", "latitude", "longitude"]]
```

<!-- output -->
<div class="dataframe" markdown>

| source             | name               |    latitude |     longitude |
| ------------------ | ------------------ | ----------: | ------------: |
| `eurocontrol_aixm` | `LOS ANGELES`      |       33.95 |        -118.4 |
| `faa_nasr`         | `LOS ANGELES INTL` | 33.94249638 | -118.40804861 |

</div>
<!-- /output -->

FAA download policies for NASR source:

```py
resolver.faa(
    nasr="~/.cache/traffic/nasr",
    nasr_policy="auto_current",  # default
)

resolver.faa(
    nasr="~/.cache/traffic/nasr",
    nasr_policy="effective_date",
    effective_date="2026-02-19",
)

resolver.faa(
    nasr="~/.cache/traffic/nasr",
    nasr_policy="latest_cached_only",
)
```

The data of China (`resolver.eaipchina()`) and the archives of aiploader
(`resolver.aiploader()`) are added in the same way, and
`resolver.from_config(when=...)` adds the cycle of each provider of the
configuration file in effect at that date (or `airac=`, or the latest one;
when it is missing, the closest one, with a warning).

!!! note

    This resolver interface is currently in active development and the provider
    adapters are being migrated progressively.

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/navigation.md
-->
