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
Navaid('TOU', type='VOR-DME', latitude=43.68083333333333, longitude=1.3097222222222222, altitude=574.0, description='TOULOUSE', frequency='117.7MHz')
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

| name  | type  |     latitude |     longitude | altitude | frequency | magnetic_variation | description               |
| ----- | ----- | -----------: | ------------: | -------: | --------: | -----------------: | ------------------------- |
| `KLO` | `VOR` | 47.457138889 |   8.545583333 |   1410.0 |    114.85 |                2.0 | `KLOTEN (ZURICH) VOR/DME` |
| `KLO` | `DME` | 47.457138889 |   8.545583333 |   1410.0 |    114.85 |                    | `KLOTEN (ZURICH) VOR/DME` |
| `KLO` | `VOR` | 11.683552778 | 122.383280556 |     50.0 |     113.0 |               -1.0 | `KALIBO VOR/DME`          |
| `KLO` | `DME` | 11.683552778 | 122.383280556 |     50.0 |     113.0 |                    | `KALIBO VOR/DME`          |

</div>
<!-- /output -->

Without more information, the `resolver` picks one of them, Kloten here (in
the data of EUROCONTROL, ranked first), and lists the others as
alternatives:

```pycon
>>> from traffic.data import resolver
>>> result = resolver.resolve(navaid="KLO")
>>> result.selected.payload["description"]
'KLOTEN'
>>> len(result.alternatives)
6
```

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
<div class="notebook-output"><h4><b>Route L888</b></h4><div style="white-space: nowrap"><svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="300" height="300" viewBox="-838190.7117233184 -1105576.7685553897 1852549.012552082 2283502.3783898954" preserveAspectRatio="xMinYMin meet"><g transform="matrix(1,0,0,-1,0,72348.841279116)"><polyline fill="none" stroke="#66cc99" stroke-width="15223.34918926597" points="-753616.5495607298,1093351.447671917 -623449.4353731073,992947.9678325342 -501035.90621082776,897471.6370921587 -276215.6785515103,720155.1758063661 -190201.66043344047,656092.7797670361 -149754.0815474146,625830.2780872377 120641.11936702087,428139.4127895747 206096.24815754074,367880.7890798853 418286.4374592482,223647.80748407633 600677.9599211379,103153.79468911937 656576.9498030446,66815.52551005507 753966.3119641445,5812.120037062993 762898.4546098621,-114225.19033329713 768302.0409000835,-186842.9249978146 787706.2629127771,-447612.4528277135 791914.8553130626,-504170.89935203135 803874.8477396462,-664898.8881314402 836583.4460603026,-758780.7143964604 840131.1327494386,-768935.2049810245 859107.7125824743,-822667.6430762578 875540.0081833728,-869180.0288247431 920368.0897425212,-994735.7074787436 929784.1386661748,-1021002.606392801" opacity="0.8" /></g></svg></div></div>
<!-- /output -->

```python
airways["L888"].map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-5.json"></div>
<!-- /output -->

`UN869` runs from Tangier (`GALTO`) to `RUSIK`, off the Canary Islands:

```python
airways["UN869"].map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-6.json"></div>
<!-- /output -->

## Procedures

Standard instrument departures (SID) and arrivals (STAR) connect the runways
of an airport to the airways (see
[procedures](https://mode-s.org/aviationbook/chapters/data_sources/aeronautical-information.html#procedures)).
A procedure is a sequence of legs: each leg has a path terminator (`TF`, a
track to a fix; `DF`, direct to a fix; `CA`, a course to an altitude…), and
may constrain the altitude and the speed at its end. Their designator is not
unique: the same SID is often published for several runways of an airport,
sometimes for several airports.

The `resolver` resolves them from the sources which publish them:

- the AIXM data of EUROCONTROL (the legs with their vertical limits, without runway),
- the DDR (the points only),
- the NASR of the FAA (the points, the runways and the transitions),
- and the archives of aiploader (China, Japan…: the legs with all their
  attributes).

Not all sources give the same details: depending on the data set, a
procedure may come without its runways, its transitions or the constraints
of its legs.

In this example, Tianjin Binhai (`ZBTJ`) publishes `BOTPU3T`, to the
north-west, for its two runways `34L` and `34R`: without them, the resolver
cannot choose, and lists the candidates:

```python
from traffic.data import resolver

resolver.resolve(sid="BOTPU3T")
```

<!-- style {"raises": "AmbiguousProcedureError"} -->

<!-- output -->
<div class="traceback" markdown>

```text
Traceback (most recent call last):
  File "<stdin>", line 3, in <module>
    resolver.resolve(sid="BOTPU3T")
  ...
AmbiguousProcedureError: 2 procedures match BOTPU3T:
  - BOTPU3T/BOTP3T (SID, airport=ZBTJ, runway=34L) [aiploader_china]
  - BOTPU3T/BOTP3T (SID, airport=ZBTJ, runway=34R) [aiploader_china]
Select one with airport=... and/or runway=... (or transition=...)
```

</div>
<!-- /output -->

!!! warning "Procedures have two names"

    Navigation databases (ARINC 424) limit the designator of a procedure to
    six characters: a longer designator is shortened, its name cut so that
    the number and the letter fit (`BOTPU3T` becomes `BOTP3T`, `IDKEX5Y`
    becomes `IDKE5Y` in Beijing). When the procedure is named after a point
    whose name has more than five letters, the identifier of the point is
    used instead (`OSHIMA1A` becomes `XAC1A` in Tokyo, after the VORTAC of
    Oshima). Flight plans may contain either name, so both are kept and
    both resolve to the same procedure: see [flight plans](flight-plans.md).

The airport and the runway select one of them; `procedure` gives its legs,
with their constraints (here in metres, as published in China):

```python
sid = resolver.resolve(sid="BOTPU3T", airport="ZBTJ", runway="34L").procedure
sid
```

<!-- output -->

```text
Procedure(BOTPU3T/BOTP3T (SID ZBTJ RWY 34L), 11 legs)
```

<!-- /output -->

```python
sid.data
```

<!-- output -->
<div class="dataframe" markdown>

| sequence | path_terminator | fix     |   latitude |   longitude | altitude | speed      | course | turn | navigation |
| -------: | --------------- | ------- | ---------: | ----------: | -------- | ---------- | -----: | ---- | ---------- |
|        1 | `CA`            |         |            |             | `130 m`  | `≤ 205 kt` |  341.0 |      | `RNAV1`    |
|        2 | `DF`            | `TJ896` |       39.1 | 117.4930556 |          | `≤ 230 kt` |        | `R`  | `RNAV1`    |
|        3 | `TF`            | `TJ833` |    39.0875 | 117.7263889 |          |            |        |      | `RNAV1`    |
|        4 | `TF`            | `TJ834` | 38.9798056 | 117.7146111 |          | `≤ 250 kt` |        |      | `RNAV1`    |
|        5 | `TF`            | `TJ813` |   38.92475 | 117.3502778 |          |            |        |      | `RNAV1`    |
|        6 | `TF`            | `TJ836` | 39.1176667 | 117.1419444 | `3600 m` |            |        |      | `RNAV1`    |
|        7 | `TF`            | `TJ837` |     39.385 | 117.0233333 | `3900 m` |            |        |      | `RNAV1`    |
|        8 | `TF`            | `TJ839` | 39.6456389 | 117.0331667 |          |            |        |      | `RNAV1`    |
|        9 | `TF`            | `TJ851` | 39.9936111 | 116.9809444 | `5400 m` |            |        |      | `RNAV1`    |
|       10 | `TF`            | `TJ892` | 40.1249722 | 116.3683333 |          |            |        |      | `RNAV1`    |
|       11 | `TF`            | `BOTPU` | 39.9852778 |     115.475 | `4800 m` |            |        |      | `RNAV1`    |

</div>
<!-- /output -->

The first leg climbs on the runway heading (`CA`, course 341°) to 130 m,
below 205 kt, then turns right direct to `TJ896` (`DF`). The first leg ends
at an altitude, not at a point: the path on the map starts at `TJ896`. The
constraints show when hovering the points:

```python
sid.map_leaflet(color="#1f77b4")
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-10.json"></div>
<!-- /output -->

At Tokyo Haneda (`RJTT`), the arrival `OSHIMA1A` to the runways `34L` and
`34R` starts at the VORTAC of Oshima (`XAC`), which gives its name to the
procedure in the navigation databases (`XAC1A`). Either name gives the same
procedure; the AIP of Japan publishes the altitudes in feet:

```python
oshima = resolver.resolve(star="XAC1A", airport="RJTT").procedure
oshima
```

<!-- output -->

```text
Procedure(OSHIMA1A/XAC1A (STAR RJTT RWY 34R/34L), 9 legs)
```

<!-- /output -->

```python
oshima.data
```

<!-- output -->
<div class="dataframe" markdown>

| sequence | path_terminator | fix     |  latitude |  longitude | altitude   | speed    | course | navigation | distance |
| -------: | --------------- | ------- | --------: | ---------: | ---------- | -------- | -----: | ---------- | -------: |
|        1 | `IF`            | `XAC`   | 34.712253 | 139.414017 |            |          |        | `RNAV1`    |          |
|        2 | `TF`            | `ANZAC` | 34.841333 | 139.696306 | `13000 ft` | `230 kt` |   69.0 | `RNAV1`    |     15.9 |
|        3 | `TF`            | `TT450` | 34.881667 |    139.785 |            |          |   69.0 | `RNAV1`    |      5.0 |
|        4 | `TF`            | `TT451` |    34.838 | 139.959528 |            |          |  115.0 | `RNAV1`    |      9.0 |
|        5 | `TF`            | `TT452` | 34.853667 | 140.100028 |            |          |   90.0 | `RNAV1`    |      7.0 |
|        6 | `TF`            | `TT453` | 34.910694 | 140.223861 |            |          |   69.0 | `RNAV1`    |      7.0 |
|        7 | `TF`            | `WANDA` | 35.032028 | 140.331694 | `13000 ft` | `230 kt` |   44.0 | `RNAV1`    |      9.0 |
|        8 | `TF`            | `WEDGE` | 35.150111 | 139.979583 | `8000 ft`  |          |  300.0 | `RNAV1`    |     18.7 |
|        9 | `TF`            | `ARLON` | 35.257028 | 139.983278 |            |          |    9.0 | `RNAV1`    |      6.4 |

</div>
<!-- /output -->

```python
oshima.map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-13.json"></div>
<!-- /output -->

The data of EUROCONTROL give the legs of the procedures with their vertical
limits, but not their runway: see the departures `OPALE` from
Paris-Charles de Gaulle in [flight plans](flight-plans.md#runways). The same
procedures are expanded in routes, for the runway of the departure or the
arrival: `origin={"airport": "ZBTJ", "runway": "34L"}`.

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

1. `fetch()` returns the tracks in force when the page is read. This page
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
<div class="leaflet-map" data-src="../assets/maps/navigation-15.json"></div>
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

| Source                | Airports | Fix/Navaid | Airways | Airspaces | Access            |
| --------------------- | -------- | ---------- | ------- | --------- | ----------------- |
| `ourairports`         | yes      | no         | no      | no        | open              |
| `xplane`              | no       | yes        | yes     | no        | open              |
| `eurocontrol_aixm`    | yes      | yes        | yes     | yes       | limited           |
| `eurocontrol_ddr`     | yes      | yes        | yes     | yes       | limited           |
| `eaipchina_aixm`      | yes      | yes        | yes     | yes       | upon registration |
| `open_aixm_<country>` | yes      | yes        | yes     | yes       | open              |
| `sia_france`          | yes      | yes        | yes     | yes       | free account      |
| `faa_nasr`            | yes      | yes        | yes     | yes       | open              |
| `faa_arcgis`          | yes      | yes        | yes     | yes       | open              |
| `faa_cifp`            | no       | no         | no      | no        | open              |
| `aiploader`           | depends  | depends    | depends | depends   | depends           |

### EUROCONTROL

EUROCONTROL distributes two data sets, one per AIRAC cycle, to the users
it grants access to:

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

### Federal Aviation Administration (FAA)

The FAA publishes the data of the United States in three forms:

- `faa_nasr` is the National Airspace System Resources (NASR) subscription,
  one archive per 28-day cycle (`28DaySubscription_Effective_<date>.zip`):
  airports, navaids, fixes, airways, preferred routes, procedures (SID,
  STAR) and special use airspaces. The data of a past date can be read
  again.
- `faa_arcgis` are the layers of the FAA open data portal (ArcGIS):
  airports, navaids, designated points, airways and airspaces as GeoJSON,
  for the current data only.
- `faa_cifp` are the Coded Instrument Flight Procedures, one archive per
  cycle (`CIFP_YYMMDD.zip`), in ARINC 424: the SIDs, STARs and approaches
  with all the attributes of their legs (path terminator, altitude and
  speed constraints, course, turn…; the legs of the missed approach
  flagged `missed`), the runways of their bodies, their transitions. Their
  procedures come before those of the NASR, in `resolve()` and in the
  routes of `parse_route()`.

The navigation data of X-Plane (`xplane`) hold the procedures of each
airport in ARINC 424 too (`CIFP/<ICAO>.dat`): `resolver.xplane(path)`, or the
section `[airac.xplane]`, adds them after the official sources, in
`resolve()` (`resolve(sid="AFRI5A", runway="14R")`; without airport, the
airports with a procedure of this name are found in an index of the files,
built at the first query, in a fraction of a second) and in the routes of
`parse_route()` as their source of last resort: a route is resolved with
the other sources first, and only its points, airways, SIDs and STARs found
nowhere else are read from X-Plane (a route fully resolved otherwise does
not read X-Plane).

An approach is resolved by its ARINC 424 identifier
(`resolve(approach="I25L", airport="KLAX", transition="SEAVU")`).

The NASR files are downloaded into the folder where the resolver looks for
them, when the cycle asked for is not there; the ArcGIS layers on request
only ([below](#faa-downloads)).

### China

The AIP data set of China, published by its civil aviation authority on
[eaipchina.cn](https://www.eaipchina.cn/) as `CN_AIP-DS_*.zip` archives (one
per AIRAC cycle, for registered users), is read as `eaipchina_aixm`.

This data set gives the airports and their runways, the points, the navaids,
the ATS routes and the airspaces, but no procedure. The rest of the
information comes from aiploader, which parses the pages of the eAIP saved
for the airports of your choice (in this documentation: Tianjin Binhai): their
runways and declared distances, their SIDs and STARs with their legs, and
their airspaces (AD 2.17), in the source `aiploader_china` (see
[aiploader](#other-states-aiploader)).

!!! warning "Terms of use"

    The AIP data set of China is distributed to registered users, and marked
    as a trial: it is not to be used for operations. Check its terms before
    publishing data derived from it.

### France

The SIA (Service de l'Information Aéronautique) publishes for each AIRAC
cycle an export of its database, `export_xml_bd_sia_<date>-v<NN>.zip`,
free under the Licence Ouverte (a free account of its
[shop](https://www.sia.aviation-civile.gouv.fr/produits-numeriques-en-libre-disposition/les-bases-de-donnees-sia.html)
is needed). It is read as it is downloaded, as `sia_france`: aerodromes,
points, navaids, ATS routes and airspaces of France and its overseas
territories, from its AIXM 4.5 data set. Put the zip files in a folder,
directly or one sub-folder per cycle (`20261126/`); of several versions of
a cycle, the highest one is read.

The airspaces sharing a type and a designator are one airspace with several
volumes (the parts of a restricted area); the CTR and the TMA `LFBO` stay
apart. About 2000 airspaces (model flying, gliding, parachuting, balloons)
are published as a point only: their volumes have a `point` (longitude,
latitude) and no `coordinates`.

### States publishing AIXM: open_aixm

Some states publish their AIP data set in AIXM 5.1 for each AIRAC cycle,
free of charge:
[Germany](https://aip.dfs.de/datasets/rest/) (DFS),
[Spain](https://aip.enaire.es/AIP/DatosDigitales-es.html) (ENAIRE),
the [United Kingdom](https://nats-uk.ead-it.com/cms-nats/opencms/en/Publications/digital-datasets/)
(NATS) and [Georgia](https://ais.airnav.ge/en/aip-dataset). Laid out as the
data sets of EUROCONTROL, one folder per country and per cycle
(`<root>/<country>/AIRAC_2613/`, one archive per feature), they are read by
`resolver.open_aixm(root)`, or the section `[airac.open_aixm]`: one source
per country (`open_aixm_uk`, `open_aixm_germany`…), with its airports,
points, navaids, ATS routes and airspaces, in more detail than in the data
set of EUROCONTROL, and no procedure. Check the licence of each state
before publishing data derived from them.

### Other states: aiploader

Elsewhere, the ATS routes are only published in the AIP of each state, as
web pages (eAIP) or PDF documents.
[aiploader](https://github.com/open-aviation/aiploader) downloads them and parses
them, the pages of eAIPs and the tables of the PDF documents, into a common
format: one archive per edition
(`<root>/<region>/<country>/<date>.tar.zst`, e.g. `asia/japan/`), with
the points, airports, routes and procedures of the edition. Each country is
a source of its own (`aiploader_japan`, `aiploader_korea`…), with the
edition in effect at the date.

See its [documentation](https://mode-s.org/aiploader/) for the
states covered and the way to build the archives.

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
root = ~/Documents/data/airac/other_aixm/china/

[airac.open_aixm]
root = ~/Documents/data/airac/open_aixm/

[airac.sia_france]
root = ~/Documents/data/airac/other_aixm/france/

[airac.faa.nasr]
root = ~/Documents/data/airac/faa_nasr/

[airac.faa.arcgis]
root = ~/Documents/data/airac/faa_arcgis/

[airac.faa.cifp]
root = ~/Documents/data/airac/faa_cifp/

[airac.aiploader]
root = ~/Documents/data/airac/aiploader/
```

All the data found in the configuration file are added to the
[resolver](#resolver-structure) at its first use, every cycle of every
source; the data of a cycle are only read when a query needs them. Other
data can then be [added by hand](#adding-sources).

## Resolver structure

The `resolver` gathers the sources: the open sources (`ourairports`,
`xplane`…), and the AIRAC data of the configuration file, with all their
cycles. `sources_frame()` lists them, with their AIRAC cycle and the first
day of their data (`effective`); here, those of EUROCONTROL (AIXM), of the
FAA, and of aiploader for Japan, Korea and Singapore:

```py
from traffic.data import resolver

resolver.sources_frame()  # (1)!
```

1. The page shows the cycles 2606 and 2612 of EUROCONTROL (AIXM), the
   NASR of the FAA, and aiploader for Japan, Korea and Singapore:
   `resolver.sources_frame().query("(label == 'eurocontrol_aixm' and airac in ['2606', '2612']) or label in ['faa_nasr', 'aiploader_japan', 'aiploader_korea', 'aiploader_singapore']")[["family", "label", "airac", "effective"]]`

<!-- run with output
from traffic.data import resolver

resolver.sources_frame().query(
    "(label == 'eurocontrol_aixm' and airac in ['2606', '2612']) "
    "or label in ['faa_nasr', 'aiploader_japan', 'aiploader_korea', "
    "'aiploader_singapore']"
)[["family", "label", "airac", "effective"]]
-->

<!-- output -->
<div class="dataframe" markdown>

| family        | label                 | airac  | effective    |
| ------------- | --------------------- | ------ | ------------ |
| `eurocontrol` | `eurocontrol_aixm`    | `2606` | `2026-06-11` |
| `eurocontrol` | `eurocontrol_aixm`    | `2612` | `2026-11-26` |
| `faa`         | `faa_nasr`            | `2602` | `2026-02-19` |
| `faa`         | `faa_nasr`            | `2608` | `2026-08-06` |
| `faa`         | `faa_nasr`            | `2612` | `2026-11-26` |
| `faa`         | `faa_nasr`            | `2613` | `2026-12-24` |
| `aiploader`   | `aiploader_japan`     | `2612` | `2026-11-26` |
| `aiploader`   | `aiploader_japan`     | `2613` | `2026-12-24` |
| `aiploader`   | `aiploader_korea`     |        | `2026-12-10` |
| `aiploader`   | `aiploader_korea`     |        | `2026-12-23` |
| `aiploader`   | `aiploader_singapore` |        | `2026-12-10` |
| `aiploader`   | `aiploader_singapore` | `2613` | `2026-12-24` |

</div>
<!-- /output -->

For a code, the resolver returns the candidate of each source, the best one
first: the sources are ranked by confidence, from 0.95 for the AIXM data
sets of EUROCONTROL and of China to 0.65 for X-Plane. `to_frame()` lists
the candidates, with the columns filled by at least one of them:

```python
resolver.resolve(fix="NARAK").to_frame()
```

<!-- output -->
<div class="dataframe" markdown>

| source             | airac  | confidence | name    |          latitude |         longitude | identifier | point_type | region   | type  |
| ------------------ | ------ | ---------: | ------- | ----------------: | ----------------: | ---------- | ---------- | -------- | ----- |
| `eurocontrol_aixm` | `2613` |       0.95 |         | 44.29527777777778 | 1.748888888888889 | `NARAK`    | `ICAO`     |          |       |
| `eurocontrol_ddr`  | `2111` |        0.9 | `NARAK` |  44.2952777777778 |  1.74888888888889 | `NARAK`    | `WP`       |          |       |
| `sia_france`       | `2612` |        0.9 | `NARAK` |        44.2952778 |         1.7488889 | `NARAK`    | `ICAO`     | `france` |       |
| `aiploader_france` | `2612` |        0.9 | `NARAK` |        44.2952778 |         1.7488889 | `NARAK`    | `ICAO`     | `france` |       |
| `xplane`           |        |       0.65 | `NARAK` |      44.295277778 |       1.748888889 |            |            |          | `FIX` |

</div>
<!-- /output -->

With a reference position (`reference=(latitude, longitude)`), the
candidates close to it come first, as there are fixes of the same name in
different parts of the world.

### Resolution

The result of `resolve()` holds the best candidate (`selected`), and the
other ones (`alternatives`):

```pycon
>>> result = resolver.resolve(fix="NARAK")
>>> result.selected.source
'eurocontrol_aixm'
>>> result.selected.payload
{'name': None, 'latitude': 44.29527777777778, 'longitude': 1.748888888888889, 'identifier': 'NARAK', 'point_type': 'ICAO', 'description': None, 'region': None}
```

In practice, the bracket operators of the collections of `traffic.data`
resolve a code in the same way, and build an object from the best
candidate: a `Navaid` for `navaids` and `fixes`, an `Airport` for
`airports`, a `Route` for `airways`, an `Airspace` for `airspaces`. The
fields missing in the best candidate are completed with those of the other
sources at the same place: the navaids of EUROCONTROL have no frequency,
which X-Plane has.

```pycon
>>> from traffic.data import airports, airways, fixes, navaids
>>> fixes["NARAK"]
Navaid('NARAK', type='FIX', latitude=44.29527777777778, longitude=1.748888888888889)
>>> navaids["TOU"]
Navaid('TOU', type='VOR-DME', latitude=43.68083333333333, longitude=1.3097222222222222, altitude=574.0, description='TOULOUSE', frequency='117.7MHz')
>>> airports["LFBO"]
Airport(icao='LFBO', iata='TLS', name='Toulouse Blagnac Airport', country='France', latitude=43.635, longitude=1.3677777777777778, altitude=490)
>>> airways["UN869"]
Route('UN869', navaids=['GALTO', 'RBT', 'SLK', 'PELAX', 'MABAP', 'ADM', 'RUSIK'])
```

### AIRAC cycles

For each source, a query uses the cycle in effect at its date (`when=`),
or the most recent cycle without a date. The VOR of Agen (`AGN`) was
decommissioned between the cycles 2202 and 2404 of EUROCONTROL: only its
DME remains.

```pycon
>>> resolver.resolve(navaid="AGN", when="2022-03-01").selected.payload["point_type"]
'VOR_DME'
>>> resolver.resolve(navaid="AGN").selected.payload["point_type"]
'DME'
>>> navaids.get("AGN", when="2022-03-01")
Navaid('AGN', type='VOR-DME', latitude=43.88805555555555, longitude=0.8727777777777778, altitude=896.0, description='AGEN', frequency='114.8MHz')
>>> navaids["AGN"]
Navaid('AGN', type='DME', latitude=43.88805555555555, longitude=0.8727777777777778, altitude=896.0, description='AGEN', frequency='114.8MHz')
```

The symbol of the navaid changes with the date:

```python
{
    "2022-03-01 (AIRAC 2202)": navaids.get("AGN", when="2022-03-01"),
    "2024-05-01 (AIRAC 2404)": navaids.get("AGN", when="2024-05-01"),
}
```

<!-- style {"exclusive": true} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/navigation-18.json"></div>
<!-- /output -->

Flight plans are resolved in the same way, on the cycle in effect at the
date of the flight (see [flight plans](flight-plans.md)).

### Adding sources

Each method of the resolver adds a source: `eurocontrol()`, `faa()`,
`eaipchina()`, `sia_france()`, `aiploader()`, `xplane()`. With a folder, all the cycles in the folder
are added, or with `when=`, the cycle in effect at that date only:

```py
resolver.eurocontrol(aixm="~/Documents/data/airac/eurocontrol_aixm")
resolver.eurocontrol(
    aixm="~/Documents/data/airac/eurocontrol_aixm", when="2026-07-01"
)
resolver.aiploader("~/Documents/data/airac/aiploader", when="2026-12-19")
```

`resolver.from_config()` adds the data of the configuration file again,
after a change of the file.

### FAA downloads

The data of the FAA are downloaded into a folder, under their official
names:

```py
from traffic.data.resolver import (
    download_cifp,
    download_faa_arcgis,
    download_nasr,
)

download_nasr("~/Documents/data/airac/faa_nasr", airac="2612")
download_nasr("~/Documents/data/airac/faa_nasr")  # the current cycle
download_cifp("~/Documents/data/airac/faa_cifp")  # CIFP_261224.zip
download_faa_arcgis("~/Documents/data/airac/faa_arcgis")
```

The FAA keeps only the current and the next cycles of the CIFP online:
download each cycle while it is published to keep the former ones.

From Python 3.14, the layers of ArcGIS are written compressed with
Zstandard (`faa_class_airspace.json.zst`: 116 MB instead of 560 MB); the
`.json` files of an older download are read as well.

`faa(nasr=folder)` adds all the NASR subscription files of the folder (the
current cycle is downloaded into an empty folder). With `airac=` or
`when=`, it adds the file of this cycle (or of the cycle in effect at that
date): when it is not in the folder, it is downloaded there; if
this fails, the file in effect at that date is used (the latest one
effective then; before them all, the earliest one, with a warning). A
missing file of the official name (`28DaySubscription_Effective_<date>.zip`)
is downloaded into its folder. The NASR data are only downloaded into the
folder given (`[airac.faa.nasr]` in the configuration file, or `nasr=`),
never elsewhere; the ArcGIS layers are never downloaded by the resolver:

```py
resolver.faa(nasr="~/Documents/data/airac/faa_nasr", when="2026-02-19")
resolver.faa(arcgis="~/Documents/data/airac/faa_arcgis")
```

### Restricting to one source

`source=` restricts the resolution to one source:

```python
resolver.resolve(airport="KLAX", source="faa_nasr").to_frame()
```

<!-- output -->
<div class="dataframe" markdown>

| source     | airac  | confidence | name               | icao   |    latitude |     longitude |
| ---------- | ------ | ---------: | ------------------ | ------ | ----------: | ------------: |
| `faa_nasr` | `2613` |       0.85 | `LOS ANGELES INTL` | `KLAX` | 33.94249638 | -118.40804861 |

</div>
<!-- /output -->

The collections of `traffic.data` do the same with `source()`, or the
`source=` argument of `get()`; the candidate of this source is then
returned as it is:

```pycon
>>> airports.get("LFBO", source="eurocontrol_aixm")
Airport(icao='LFBO', iata='TLS', name='TOULOUSE BLAGNAC', latitude=43.635, longitude=1.3677777777777778)
>>> airports.source("faa_nasr")["KLAX"]
Airport(icao='KLAX', name='LOS ANGELES INTL', latitude=33.94249638, longitude=-118.40804861)
>>> navaids.source("faa_nasr")["BAF"]
Navaid('BAF', type='VORTAC', latitude=42.16195908, longitude=-72.7161995, altitude=0.0, description='BARNES WESTFIELD/SPRINGFIELD VORTAC', frequency='113.0MHz')
>>> navaids.get("BAF", source="xplane")
Navaid('BAF', type='VOR', latitude=42.161958333, longitude=-72.7162, altitude=267.0, description='BARNES (WESTFIELD/SPRINGF VORTAC', frequency='113.0MHz')
>>> airways.source("faa_nasr")["Q448"]
Route('Q448', navaids=['PTW', 'LANNA', 'DBABE', 'BASYE', 'TRIBS', 'BIGGO', 'BAF'])
```

## Differences between sources

The sources may give different candidates for the same code. The VORTAC
`BAF` (Barnes, Massachusetts) is in the data of EUROCONTROL (AIXM and DDR),
of the FAA and of X-Plane (twice):

```python
resolver.resolve(navaid="BAF").to_frame()[
    ["source", "confidence", "latitude", "longitude", "description"]
]
```

<!-- output -->
<div class="dataframe" markdown>

| source             | confidence |           latitude |         longitude | description                            |
| ------------------ | ---------: | -----------------: | ----------------: | -------------------------------------- |
| `eurocontrol_aixm` |       0.95 | 42.161944444444444 | -72.7161111111111 | `BARNES`                               |
| `eurocontrol_ddr`  |        0.9 |   42.1619444444444 | -72.7161111111111 | `BARNES`                               |
| `faa_nasr`         |       0.85 |        42.16195908 |       -72.7161995 | `BARNES WESTFIELD/SPRINGFIELD VORTAC`  |
| `xplane`           |       0.65 |       42.161958333 |          -72.7162 | `BARNES (WESTFIELD/SPRINGF VORTAC`     |
| `xplane`           |       0.65 |       42.161958333 |          -72.7162 | `BARNES (WESTFIELD/SPRINGF VORTAC DME` |

</div>
<!-- /output -->

!!! note "Navaids in X-Plane"

    The navigation data of X-Plane list each component of a station as a
    record of its own: a VOR-DME or a VORTAC is a VOR (with its magnetic
    variation), and a DME at the same place, with the same frequency. For a
    VORTAC, the DME is the distance part of the TACAN.

The airway `UN869` of X-Plane still runs from Fuerteventura (`FTV`) to Cheb
(`OKG`). In the DDR data of November 2021 (AIRAC 2111), it ran from
Fuerteventura to `NINTU`, near Geneva; in the AIRAC cycle 2612 of
EUROCONTROL, only its points in Morocco remain, from Tangier to the Canary
Islands:

```python
import textwrap

result = resolver.resolve(airway="UN869")
for candidate in (result.selected, *result.alternatives):
    codes = [point["code"] for point in candidate.payload["points"]]
    source = candidate.source.split("_")[0]  # eurocontrol, xplane
    cycle = f", AIRAC {candidate.airac}" if candidate.airac else ""
    print(f"{source}{cycle} ({len(codes)} points)")
    print(textwrap.fill(" ".join(codes), 76), end="\n\n")
```

<!-- output -->

```text
eurocontrol, AIRAC 2613 (7 points)
GALTO RBT SLK PELAX MABAP ADM RUSIK

eurocontrol, AIRAC 2111 (35 points)
NINTU MEBAK REPSI TITVA LERGA MOKDI MINSO ROMAK NASEP NARAK AGN MAQAB TIVLI
XOMBO ELSAP *ZAR EXEMU PISUS EDIMU ADUXO NUSGO OBIBO NASOS ANZAN BLN MGA
PIMOS GALTO *RBT1 SLK PELAX MABAP ADM RUSIK FTV

xplane (52 points)
OKG RONIG NOGRA KEPOM ANELA KEGOS AMOSA ODEGU DKB GUPIN TEDGO NATOR RINLI
OLBEN LUTIX BENOT NEMOS VEROX GVA10 MILPA NINTU MEBAK REPSI TITVA LERGA
MOKDI MINSO ROMAK NASEP NARAK AGN TIVLI XOMBO ELSAP ZAR EXEMU PISUS EDIMU
ADUXO NASOS ANZAN BLN MGA PIMOS GALTO RBT SLK PELAX MABAP ADM RUSIK FTV
```

<!-- /output -->

Outside Europe, the coordinates of airports in the data of EUROCONTROL are
rounded:

```python
resolver.resolve(airport="KLAX").to_frame()[
    ["source", "confidence", "name", "latitude", "longitude"]
]
```

<!-- output -->
<div class="dataframe" markdown>

| source             | confidence | name                                |    latitude |     longitude |
| ------------------ | ---------: | ----------------------------------- | ----------: | ------------: |
| `eurocontrol_aixm` |       0.95 | `LOS ANGELES INTL`                  |       33.95 |        -118.4 |
| `eurocontrol_ddr`  |        0.9 |                                     |       33.95 |        -118.4 |
| `faa_nasr`         |       0.85 | `LOS ANGELES INTL`                  | 33.94249638 | -118.40804861 |
| `flightradar24`    |        0.8 | `Los Angeles International Airport` |    33.94252 |   -118.406998 |
| `ourairports`      |        0.7 | `Los Angeles International Airport` |   33.942501 |   -118.407997 |

</div>
<!-- /output -->

!!! note

    This resolver interface is currently in active development and the provider
    adapters are being migrated progressively.

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/navigation.md
-->
