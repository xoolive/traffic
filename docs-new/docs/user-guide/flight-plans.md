# Flight plans

The route of an ICAO flight plan (Field 15) combines speeds and levels,
procedures, airways, points and direct segments (`DCT`). Procedures are
Standard Instrument Departures (SID), from the airport to the airway network,
and Standard Terminal Arrival Routes (STAR), from the network to the approach
(see
[procedures](https://mode-s.org/aviationbook/chapters/data_sources/aeronautical-information.html#procedures)):

```text
N0430F300 FISTO7B FISTO DCT POI DCT PEPAX UT182 NIMER/N0401F240 UT182 KEPER KEPER9E
```

Turning it into a trajectory requires to split it into tokens, to resolve each
point, to expand airways between their entry and exit points, and to expand
the procedures: see
[planned route encoding](https://mode-s.org/aviationbook/chapters/data_sources/planned-route-encoding.html).

## Tokenization

The first step gives a meaning to each element of the route: speed and level,
procedure, point, airway or direct segment.
[`FlightPlan`](../reference/api/traffic.core.flightplan.md) does it in Python:

```python
from traffic.core import FlightPlan

route = (
    "N0430F300 FISTO7B FISTO DCT POI DCT PEPAX UT182 "
    "NIMER/N0401F240 UT182 KEPER KEPER9E"
)
for element in FlightPlan(route).decompose():
    print({type(element).__name__: element.name})
```

<!-- output -->

```text
{'SpeedLevel': 'N0430'}
{'SID': 'FISTO7B'}
{'Point': 'FISTO'}
{'Direct': 'DCT'}
{'Point': 'POI'}
{'Direct': 'DCT'}
{'Point': 'PEPAX'}
{'Airway': 'UT182'}
{'SpeedLevelChangePoint': 'NIMER'}
{'Airway': 'UT182'}
{'Point': 'KEPER'}
{'STAR': 'KEPER9E'}
```

<!-- /output -->

## Resolution

Open data (the navaids and airways above) are enough to resolve the points
and the airways of a route. For flight plans in Europe, AIRAC data from
EUROCONTROL (see [EUROCONTROL](navigation.md#eurocontrol)) are better: they also
contain the procedures, and they match the cycle of the flight plan. These
data are not public. With their path set in the configuration file (see
[the configuration file](navigation.md#in-the-configuration-file)), and the
`thrust` extra installed, `resolver.parse_route()` returns the segments of the
route, on the AIRAC cycle in effect at the date of the flight (`when=`):

```python
from traffic.data import resolver

resolved = resolver.parse_route(
    route, when="2025-08-15", origin="LFBO", destination="LFPG"
)
resolved.data
```

<!-- style {"rows": 30} -->

<!-- output -->
<div class="dataframe" markdown>

| name      | start             | end               |
| --------- | ----------------- | ----------------- |
| `FISTO7B` | `LFBO`            | `BO320`           |
| `FISTO7B` | `BO320`           | `BO322`           |
| `FISTO7B` | `BO322`           | `BO324`           |
| `FISTO7B` | `BO324`           | `FISTO`           |
| `DCT`     | `FISTO`           | `POI`             |
| `DCT`     | `POI`             | `PEPAX`           |
| `UT182`   | `PEPAX`           | `NIMER`           |
| `UT182`   | `NIMER`           | `KEPER`           |
| `KEPER9E` | `KEPER`           | `LUMAN`           |
| `KEPER9E` | `LUMAN`           | `ROMGO`           |
| `KEPER9E` | `ROMGO`           | `FF501`           |
| `KEPER9E` | `FF501`           | `NERKI`           |
| `KEPER9E` | `NERKI`           | `BANOX`           |
| `KEPER9E` | `BANOX`           | `SUBOX`           |
| `KEPER9E` | `SUBOX`           | `PG556`           |
| `KEPER9E` | `PG556`           | `490032N0021007E` |
| `KEPER9E` | `490032N0021007E` | `LFPG`            |

</div>
<!-- /output -->

The departure procedure `FISTO7B` is expanded from Toulouse-Blagnac, and the
arrival procedure `KEPER9E` to Paris-Charles de Gaulle: the same procedure is
also published for Paris-Le Bourget, and the departure and arrival airports
(`origin` and `destination`) select the procedures. On a map, with
`map_leaflet()` (hover the points for their connectors, and the segments for
their names; `leaflet()` gives the layer alone, to add to another map):

```python
resolved.map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/flight-plans-3.json"></div>
<!-- /output -->

A transatlantic route crosses the North Atlantic on a track of the day
(`NATD`), and enters North America on a North American Route (`N756C`). The
departure `ELCOB6B` from Paris-Charles de Gaulle is expanded from the
EUROCONTROL data; the tracks and the North American routes are not in these
data. The North American Routes are in the NASR of the FAA, with the airways,
departure and arrival procedures of the United States: with these data (in
the configuration file, or added with `resolver.faa(nasr=...)`), `N756C` goes
from `HOIST` to `ANATI` through the `YYR` VOR. The tracks are published every day for a few hours (see
[North Atlantic Tracks](navigation.md#north-atlantic-tracks)): the route is
resolved with the tracks registered with `resolver.nat()`, valid at the date
of the flight (`when`).

On 14 September 2025, AF342 from Paris to Montréal flew on track D. The
profile of the flight, as planned by the Network Manager of EUROCONTROL
(FTFM), gives the points of the track, stored in the JSON format of `thrust`:

```python
from traffic.data.basic.nat import NATracks

resolver.nat(NATracks.from_json("../assets/data/nat-2025-09-14-D.json"))

transatlantic = (
    "N0490F360 ELCOB6B ELCOB UT300 SENLO UN502 JSY DCT LIZAD DCT MOPAT "
    "DCT LUNIG DCT MOMIN DCT PIKIL/M084F380 NATD HOIST/N0490F380 N756C "
    "ANATI/N0441F340 DCT MIVAX DCT OBTEK DCT XORLO ROCKT2"
)
resolver.parse_route(
    transatlantic, when="2025-09-14 11:00", origin="LFPG", destination="CYUL"
).map_leaflet()
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/flight-plans-4.json"></div>
<!-- /output -->

Without a date, the track is not expanded (with a warning). `XORLO` and the
arrival procedure `ROCKT2` to Montréal are neither in the EUROCONTROL data nor
in the NASR, nor in the open navigation data (the Canadian procedures are
published in the Canada Air Pilot, which is not free): the route goes direct
from `OBTEK` to the destination airport (`destination`).

Routes crossing several data sets (e.g. entering China from the EUROCONTROL
area, or crossing Central Asia to Japan) are resolved on all of them: see
[Other AIXM data](navigation.md#in-the-configuration-file) to add these data, and to
select the AIRAC cycle by date.

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/flight-plans.md
-->
