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
<div class="notebook-output"><h4><b>Route L888</b></h4><div style="white-space: nowrap"><svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="300" height="300" viewBox="-838190.7118521018 -1105576.768951851 1852549.012903124 2283502.379209087" preserveAspectRatio="xMinYMin meet"><g transform="matrix(1,0,0,-1,0,72348.84130538511)"><polyline fill="none" stroke="#66cc99" stroke-width="15223.349194727249" points="-753616.5496591727,1093351.448064307 -501035.90604575677,897471.637466391 -276215.67869122844,720155.1758232313 -149754.0816956992,625830.2777315639 120641.11921881954,428139.4127975619 206119.1725498502,367974.9140900429 418286.4376208515,223647.8071272926 656576.9499250042,66815.5258958291 753966.3121102647,5812.1200533036745 762903.0862139926,-114287.43154820768 768306.6701733005,-186905.13487398427 787710.8795609041,-447674.4929873208 803874.847895839,-664898.8881207866 836666.757837788,-758774.3184416486 840131.1325767151,-768935.2049962755 875626.612126436,-869204.1101249733 929784.138858093,-1021002.6067589219" opacity="0.8" /></g></svg></div></div>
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
tracks in force from the public FAA feed, parsed by `thrust`; `resolve()`
places the named points with the navigation data. The feed only contains the
messages in force: the tracks of the past must be stored as they are
published.

```py
from traffic.data.basic.nat import NATracks

tracks = NATracks.fetch().resolve()  # (1)!
```

1.  `fetch()` returns the tracks in force when the page is read. This page
    shows the tracks published on 16 December 2026, stored in the JSON format
    of `thrust`, and loaded with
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

Navigation data in `traffic` comes from several source families.

- Open data sources (not AIRAC-bound): `flightradar24`, `ourairports`, `xplane`
- AIRAC/cycle-oriented sources: `eurocontrol_aixm`, `eurocontrol_ddr`, `eaipchina_aixm`,
  `faa_nasr` (see [Other AIXM data](#other-aixm-data))
- FAA operational open data: `faa_arcgis` (cache-first, refreshed by expiration)
- North Atlantic Tracks: the public FAA feed of the tracks in force
  (`NATracks.fetch()`, see [North Atlantic Tracks](#north-atlantic-tracks)),
  parsed by `thrust`; no history, the tracks must be stored as they are
  published

In practice, open sources are convenient defaults, while AIRAC sources are used when
cycle-accurate resolution is required.

!!! TODO

    Parsing facilities for eAIP documents

We provide facilities with open sources (independent of any AIRAC), good enough for most easy use cases, and parsing facilities for Eurocontrol data, and FAA data.

Current source coverage and backend stack:

| Source             | Airports | Fix/Navaid | Airways | Airspaces | Backend                      |
| ------------------ | -------- | ---------- | ------- | --------- | ---------------------------- |
| `flightradar24`    | yes      | no         | no      | no        | Python                       |
| `ourairports`      | yes      | no         | no      | no        | Python                       |
| `xplane`           | no       | yes        | yes     | no        | Python                       |
| `eurocontrol_aixm` | yes      | yes        | yes     | yes       | Rust + Python binding        |
| `eurocontrol_ddr`  | yes      | yes        | yes     | yes       | Rust + Python binding        |
| `eaipchina_aixm`   | yes      | yes        | yes     | yes       | Rust + Python binding        |
| `faa_nasr`         | yes      | yes        | yes     | yes       | Rust + Python binding + WASM |
| `faa_arcgis`       | yes      | yes        | yes     | yes       | Rust + Python binding + WASM |

The North Atlantic Tracks are not an AIRAC source: they are published every
day, valid for a few hours, and their points are placed with the sources
above (`NATracks.resolve()`).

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

The existing bracket operators remain the most direct access for one source:

```py
from traffic.data import airports, navaids

airports["LFBO"]
navaids["NARAK"]
```

The resolver API is the place where multi-source and AIRAC-aware resolution
is configured.

```py
from traffic.data import resolver

resolver.eurocontrol(aixm="/data/AIRAC_2508").faa(
    nasr="/data/faa/NASR_2508_2025-08-07.zip"
)
```

The AIP data set of China is added with `resolver.eaipchina()`, and the cycle
of the data can be selected by date: see
[Other AIXM data](#other-aixm-data).

The object model is designed to expose:

- configured sources as a DataFrame (`resolver.sources_frame()`),
- a unified `resolve()` entry point,
- structured outputs with source and confidence metadata.

Resolution by entity type:

```py
resolver.resolve(airport="LFBO")
resolver.resolve(navaid="BAF")
resolver.resolve(fix="NARAK")
resolver.resolve(airway="UN869")
resolver.resolve(airspace="LFBBCTA")
```

Explicit source selection:

```py
resolver.resolve(airway="Q448", source="faa_nasr")
resolver.resolve(airspace="ANCHORAGE, ALASKA, TERMINAL AREA", source="faa_arcgis")
```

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

```py
result = resolver.resolve("NARAK", kind="fix")

result.selected
result.alternatives
```

!!! note

    This resolver interface is currently in active development and the provider
    adapters are being migrated progressively.

## Other AIXM data

The EUROCONTROL data cover Europe and part of its neighbours. The AIP data
set of China, published by its civil aviation authority on
[eaipchina.cn](https://www.eaipchina.cn/) as `CN_AIP-DS_*.zip` archives (one
per AIRAC cycle, for registered users), is read with `resolver.eaipchina()`:
an archive, or a folder of archives, of which the one in effect at `when` is
read (or the latest one).

In the same way, the path of the EUROCONTROL data (`aixm`) may be a folder of
AIRAC folders (`AIRAC_2611`, `AIRAC_2612`…): the cycle in effect at `when` is
read, or `airac`, or the latest one. The cycle read is in the `airac` column
of `resolver.sources_frame()`.

Points, airports, airways and airspaces are resolved from all the data, and a
route entering China from the EUROCONTROL area is resolved on both (see
[flight plans](flight-plans.md)):

```py
from traffic.data import resolver

resolver.eurocontrol(aixm="/data/airac", when="2026-11-15")
resolver.eaipchina("/data/eaipchina", when="2026-11-15")

resolver.sources_frame()
resolver.resolve(airport="ZBAA")
resolver.parse_route(route, when="2026-11-15", origin="LFPG", destination="ZBAA")
```

Elsewhere, ATS routes come from the AIPs of each state. The
aiploader tool writes them in a
common format, one archive per edition (`<root>/<country>/<date>.tar.zst`,
with the points, airports, routes and procedures of the edition): Japan (with
the SIDs and STARs of its aerodromes), Korea, Kazakhstan, Uzbekistan,
Turkmenistan, Thailand, Malaysia and Singapore. `resolver.aiploader()` reads,
for each country, the edition in effect at `when`:

```py
resolver.aiploader("~/Documents/data/airac/aiploader", when="2026-11-15")
resolver.parse_route(route, when="2026-11-15", origin="LFPG", destination="RJTT")
```

A route published in parts by two states (`N147`, from Uzbekistan to
Kazakhstan) is resolved across them; in their countries, the data of the
states are preferred to those of the EUROCONTROL data, which only cover
parts of them.

The NASR of the FAA (`resolver.faa(nasr=...)`) also resolves routes: the
airways of the United States (including Alaska: `R338`), the North American
Routes between an inland fix and the oceanic airspace (`N431B`: `ALLEX`
direct `ELSIR`), and the departure and arrival procedures (`LBSTA8` from
Boston).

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
country.

`resolver.from_config()` then adds the cycle of each provider in effect at
`when` (or `airac`, or the latest one; when it is missing, the closest one,
with a warning):

```py
from traffic.data import resolver

resolver.from_config(when="2026-11-15")
resolver.sources_frame()
```

The latest cycles are also those of `airports`, `navaids`, `airways` and
`airspaces` from EUROCONTROL (`aixm_airports`, `ddr_airspaces`, etc.). The
`aixm_path` and `ddr_path` keys of the `[global]` section are no longer read.

!!! warning "Terms of use"

    The AIP data set of China is distributed to registered users, and marked
    as a trial: it is not to be used for operations. Check its terms before
    publishing data derived from it.

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/navigation.md
-->
