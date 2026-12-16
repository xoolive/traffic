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
navaids["TOU"].leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../../assets/maps/navigation-2.json"></div>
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
<div class="notebook-output"><h4><b>Route L888</b></h4><div style="white-space: nowrap"><svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="300" height="300" viewBox="-838190.7246846338 -1105576.8079819016 1852549.0478482023 2283502.459900889" preserveAspectRatio="xMinYMin meet"><g transform="matrix(1,0,0,-1,0,72348.84393708594)"><polyline fill="none" stroke="#66cc99" stroke-width="15223.349732672594" points="-753616.5595031193,1093351.4867374732 -501035.8895400212,897471.6743209265 -276215.69266447285,720155.1769408913 -149754.0965252243,625830.2415953903 120641.10439992457,428139.4130292363 206119.15677427102,367974.9511938473 418286.4537864315,223647.7708851793 656576.9621304774,66815.56391404395 753966.3267337473,5812.121120350124 762903.1037703133,-114287.46755271632 768306.6850884125,-186905.13396755746 787710.8976124179,-447674.5291446487 803874.8635332457,-664898.8875989126 836666.8093999287,-758774.35208162 840131.115324203,-768935.2070618976 875626.6584402886,-869204.0704753723 929784.157982054,-1021002.6428003871" opacity="0.8" /></g></svg></div></div>
<!-- /output -->

```python
airways["L888"].leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../../assets/maps/navigation-6.json"></div>
<!-- /output -->

`UN869` has 52 points, from Fuerteventura (`FTV`, Canary Islands) to Cheb
(`OKG`, Czechia):

```python
airways["UN869"].leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../../assets/maps/navigation-7.json"></div>
<!-- /output -->

## Procedures and flight plan routes

Standard Instrument Departures (SID), Standard Terminal Arrival Routes (STAR)
and the routes of flight plans are described in [flight plans](flight-plans.md).

## Sources of data

Navigation data in `traffic` comes from several source families.

- Open data sources (not AIRAC-bound): `flightradar24`, `ourairports`, `xplane`
- AIRAC/cycle-oriented sources: `eurocontrol_aixm`, `eurocontrol_ddr`, `faa_nasr`
- FAA operational open data: `faa_arcgis` (cache-first, refreshed by expiration)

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
| `faa_nasr`         | yes      | yes        | yes     | yes       | Rust + Python binding + WASM |
| `faa_arcgis`       | yes      | yes        | yes     | yes       | Rust + Python binding + WASM |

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

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/navigation.md
-->
