# Point merge

Point merge is a method to sequence arrival flows towards an airport without
radar vectors. Each flow comes along a _sequencing leg_, an arc of circle
centred on a _merge point_, at a constant distance from it. Air traffic
controllers instruct each aircraft to leave its leg and fly _direct to_ the
merge point at the right time, so as to obtain the desired spacing with the
previous aircraft. Sequencing legs of different flows are separated
vertically, and the length of the arc flown by each aircraft absorbs the
delay.

The concept was developed at the EUROCONTROL Experimental Centre in 2006,
and first implemented in Oslo in 2011, then in Dublin in December 2012.
It is now used at many airports in Europe and in the world: EUROCONTROL
lists them in its
[point merge catalogue](https://www.eurocontrol.int/sites/default/files/2026-10/eurocontrol-point-merge-catalogue-july-2026.pdf)
(July 2026).

!!! note "References"

    The concept of point merge is presented in:

    Ludovic Boursier, Bruno Favennec, Eric Hoffman, Aymeric Trzmiel,
    François Vergne and Karim Zeghal. **Merging arrival flows without
    heading instructions.** _7th USA/Europe Air Traffic Management R&D
    Seminar_, 2007.
    [PDF](https://www.eurocontrol.int/archive_download/all/node/11782)

    The detection method of traffic was used to assess the inefficiencies
    of arrival flights in:

    Xavier Olive, Junzi Sun, Luis Basora and Enrico Spinielli.
    **Environmental inefficiencies for arrival flights at European
    airports.** _PLoS ONE_ 18(6), 2023.
    [doi:10.1371/journal.pone.0287612](https://doi.org/10.1371/journal.pone.0287612)

## Detecting a point merge

[`Flight.point_merge()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.point_merge)
([`PointMerge`](../reference/api/traffic.algorithms.navigation.md)) looks
for the two parts of the manoeuvre:

1. the segments of trajectory flying _direct to_ the merge point
   (`point_merge`), as in
   [`Flight.aligned()`](aligned.md);
2. in the ten minutes before each of these segments, a piece of trajectory
   at a constant distance from the centre of the arcs (by default, the
   merge point itself), lasting at least 90 seconds. The
   `distance_interval` parameter (in nautical miles) restricts the radius
   of the arcs, and `delta_threshold` (0.05 NM) the variation of the
   distance between two consecutive positions.

The _direct to_ segment must also come closer than 3 NM to the merge point
(`max_distance`): otherwise, a final approach aligned with a merge point
lying on the extended centreline of the runway, beyond the airport, would
match.

The method returns a [`FlightIterator`](../reference/api/traffic.core.iterator.md)
of the segments starting on the sequencing leg and ending at the end of the
_direct to_ segment.

## Dublin, runways 28L and 28R

The [`landing_dublin_2019`](../reference/api/traffic.data.datasets.md)
dataset contains 17,701 landings at Dublin airport (EIDW) in October and
November 2019. For runways 28L and 28R, the two sequencing legs are centred
on `LAPMO`, about 11 NM east of the runways, over the Irish Sea: the
northern leg, about 15 NM from `LAPMO`, for flows coming from the north and
the east, flown at 8,000 ft; the southern leg, about 16.5 NM from `LAPMO`,
for flows coming from the south, flown at 7,000 ft.

We look for point merge segments on the morning of 11 November 2019:

```python
from traffic.core import Flight
from traffic.data import navaids
from traffic.data.datasets import landing_dublin_2019


def point_merge(flight: Flight, *args, **kwargs) -> None | Flight:
    return flight.point_merge(*args, **kwargs).final()


subset = landing_dublin_2019.between("2019-11-11 06:00", "2019-11-11 10:00")
segments = (
    subset.iterate_lazy()
    .pipe(point_merge, "LAPMO", distance_interval=(14, 18))
    .eval()
)
print(f"{len(segments)} point merge segments among {len(subset)} landings")
```

<!-- output -->

```text
26 point merge segments among 46 landings
```

<!-- /output -->

```python
m = subset.map_leaflet(airport="EIDW", zoom=8, center=(53.4, -6.0))
for segment in segments:
    m.add(segment, color="#f58518")
m.add(navaids["LAPMO"])
m
```

<!-- style {"layers": [{"name": "EIDW"}, {"name": "landings", "color": "#79706e", "weight": 1, "opacity": 0.5}, {"name": "point merge", "weight": 2, "opacity": 0.8}, {"name": "LAPMO"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/point-merge-2.json"></div>
<!-- /output -->

Over the two months of the dataset, 4,130 landings (23%) go through one of
these sequencing legs. The others are vectored, or fly a shorter route at
quiet times.

## Dublin, runways 10L and 10R

For runways 10L and 10R, each flow has its own merge point, west of the
airport: `NEKIL` for flows from the north (at 8,000 ft), and `OSLEX` for
flows from the south (at 7,000 ft). Both sequencing legs are about 11 NM
from their merge point. From there, aircraft do not fly direct to the
merge point: they turn towards `RISAP`, on the extended centreline of the
runways.

The `secondary_point` parameter covers this situation: the arc is centred
on `secondary_point`, and the _direct to_ segment heads to `point_merge`. A
list of parameters looks for several structures, and adds a `point_merge`
column with the name of the centre of the arc. Runway 10 was in use on the
morning of 22 November 2019:

```python
params = [
    dict(point_merge="LAPMO", distance_interval=(14, 18)),
    dict(point_merge="RISAP", secondary_point="NEKIL", distance_interval=(10, 12)),
    dict(point_merge="RISAP", secondary_point="OSLEX", distance_interval=(10, 12)),
]

subset = landing_dublin_2019.between("2019-11-22 07:00", "2019-11-22 09:00")
segments = subset.iterate_lazy().pipe(point_merge, params).eval()

segments.data.groupby("flight_id").agg(
    start=("timestamp", "min"),
    point_merge=("point_merge", "first"),
    altitude=("altitude", "first"),
).sort_values("start").assign(start=lambda df: df.start.dt.strftime("%H:%M")).reset_index()
```

<!-- style {"rows": 20} -->

<!-- output -->
<div class="dataframe" markdown>

| flight_id       | start   | point_merge | altitude |
| --------------- | ------- | ----------- | -------: |
| `RYR153_13657`  | `07:07` | `NEKIL`     |   8000.0 |
| `DAL44_17782`   | `07:15` | `OSLEX`     |   7025.0 |
| `RYR94FZ_14209` | `07:18` | `OSLEX`     |   7000.0 |
| `RYR5JN_12043`  | `07:25` | `NEKIL`     |   8050.0 |
| `DLH976_1014`   | `07:35` | `NEKIL`     |   9000.0 |
| `RYR3KR_5264`   | `07:37` | `NEKIL`     |   8000.0 |
| `N988MM_17859`  | `07:56` | `NEKIL`     |   9000.0 |
| `CFE9TB_1545`   | `08:02` | `NEKIL`     |   8000.0 |
| `STK1K_9260`    | `08:05` | `OSLEX`     |   7025.0 |
| `LDM80A_1945`   | `08:09` | `NEKIL`     |  11750.0 |
| `AAL722_17466`  | `08:13` | `OSLEX`     |   8050.0 |
| `RYR77CF_2357`  | `08:19` | `NEKIL`     |   8000.0 |
| `BAW84W_1108`   | `08:20` | `NEKIL`     |   9775.0 |
| `RYR553_14003`  | `08:26` | `NEKIL`     |   9750.0 |

</div>
<!-- /output -->

```python
colors = dict(LAPMO="#f58518", NEKIL="#4c78a8", OSLEX="#54a24b")
m = subset.map_leaflet(airport="EIDW", zoom=8, center=(53.4, -6.4))
for name, color in colors.items():
    for segment in segments.query(f"point_merge == '{name}'") or []:
        m.add(segment, color=color)
for name in ["NEKIL", "OSLEX", "RISAP"]:
    m.add(navaids[name])
m
```

<!-- style {"layers": [{"name": "EIDW"}, {"name": "landings", "color": "#79706e", "weight": 1, "opacity": 0.5}, {"name": "arcs around LAPMO", "weight": 2, "opacity": 0.8}, {"name": "arcs around NEKIL", "weight": 2, "opacity": 0.8}, {"name": "arcs around OSLEX", "weight": 2, "opacity": 0.8}, {"name": "NEKIL"}, {"name": "OSLEX"}, {"name": "RISAP"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/point-merge-4.json"></div>
<!-- /output -->

Runway 10 is in use less often: over the whole dataset, 342 landings go
through the leg around `NEKIL`, and 220 through the leg around `OSLEX`.

## London City

The [`landing_londoncity_2019`](../reference/api/traffic.data.datasets.md)
dataset contains 4,364 landings at London City airport (EGLC) in October
and November 2019. Since 2016, arrivals from the east and the south-east
are sequenced on two legs centred on `RAVSA`, over the Thames estuary,
about 15 NM and 16.5 NM from it. Some trajectories of the dataset have
positions jumping far away from the aircraft: the
[consistency filter](filtering.md#consistency-filter) removes them first.

```python
from traffic.algorithms.filters.consistency import FilterConsistency
from traffic.data.datasets import landing_londoncity_2019

# some positions jump away from the trajectory: keep the consistent ones
subset = (
    landing_londoncity_2019.between("2019-11-22", "2019-11-23")
    .iterate_lazy()
    .filter(FilterConsistency())
    .eval()
)
segments = (
    subset.iterate_lazy()
    .pipe(point_merge, "RAVSA", distance_interval=(14, 17.5))
    .eval()
)
print(f"{len(segments)} point merge segments among {len(subset)} landings")
```

<!-- output -->

```text
15 point merge segments among 89 landings
```

<!-- /output -->

```python
m = subset.map_leaflet(airport="EGLC", zoom=8, center=(51.5, 0.6))
for segment in segments:
    m.add(segment, color="#f58518")
m.add(navaids["RAVSA"])
m
```

<!-- style {"layers": [{"name": "EGLC"}, {"name": "landings", "color": "#79706e", "weight": 1, "opacity": 0.5}, {"name": "point merge", "weight": 2, "opacity": 0.8}, {"name": "RAVSA"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/point-merge-6.json"></div>
<!-- /output -->

Over the whole dataset, 572 landings (13%) go through these legs.

## Tokyo Haneda

Tokyo Haneda airport (RJTT) introduced point merge in 2019. In the
north wind configuration, arrivals from the south to runway 34L are
sequenced on arcs centred on `WEDGE`, near the entrance of Tokyo Bay: the
published leg from `TT450` to `WANDA`, through `TT451`, `TT452` and `TT453`,
lies 18.7 NM from `WEDGE`, south of the bay. From the arc, aircraft are
cleared _direct to_ `UMUKI`, at the entrance of the bay, rather than to
`WEDGE`: their path to `UMUKI` passes about 1 NM from `WEDGE`, without
aligning with it. With `secondary_point`, the arc is centred on `WEDGE`
and the _direct to_ segment heads to `UMUKI`.

The `af162` sample trajectory, from Paris to Tokyo on 16 November 2026,
follows this structure before landing on runway 34L. These fixes are
not in the default navigation database, so we create them from their
coordinates:

```python
from traffic.core.structure import Navaid
from traffic.data.samples import af162

umuki = Navaid("UMUKI", "FIX", 35.205278, 139.813611, 0, None, None, None)
wedge = Navaid("WEDGE", "FIX", 35.150111, 139.979583, 0, None, None, None)
# the published sequencing leg, from TT450 to WANDA
leg = [
    (34.88167, 139.78500),
    (34.83800, 139.95953),
    (34.85367, 140.10003),
    (34.91069, 140.22386),
    (35.03203, 140.33169),
]

segment = af162.point_merge(umuki, secondary_point=wedge, distance_interval=(17, 21)).next()
print(f"{segment.start:%H:%M:%S} {segment.stop:%H:%M:%S}")
```

<!-- output -->

```text
02:12:17 02:24:20
```

<!-- /output -->

```python
from ipyleaflet import Polyline

m = af162.last("50 min").map_leaflet(airport="RJTT", zoom=9, center=(35.0, 139.95))
m.add(Polyline(locations=leg, color="#4c78a8", weight=2, fill=False, dash_array="6 6"))
m.add(segment, color="#f58518")
m.add(umuki)
m.add(wedge)
m
```

<!-- style {"layers": [{"name": "RJTT"}, {"name": "AF162", "color": "#79706e", "weight": 1.5}, {"name": "published arc"}, {"name": "point merge", "weight": 2.5}, {"name": "UMUKI"}, {"name": "WEDGE"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/point-merge-8.json"></div>
<!-- /output -->

All the arrivals of the same day, from the
[OpenSky Network](opensky.md), show how many aircraft follow the same
structure:

```python
from traffic.data import opensky

tokyo = opensky.history(
    "2026-11-16 01:00", "2026-11-16 03:00", bounds=(138.6, 34.0, 141.0, 36.0)
)


def landing_haneda(flight: Flight) -> None | Flight:
    if flight.landing("RJTT").has():
        return flight
    return None


landings = tokyo.iterate_lazy().pipe(landing_haneda).eval()
segments = (
    landings.iterate_lazy()
    .pipe(point_merge, umuki, secondary_point=wedge, distance_interval=(17, 21))
    .eval()
)
print(f"{len(segments)} point merge segments among {len(landings)} landings")
```

<!-- output -->

```text
27 point merge segments among 77 landings
```

<!-- /output -->

```python
m = landings.map_leaflet(airport="RJTT", zoom=8, center=(35.1, 139.9))
for segment in segments:
    m.add(segment, color="#f58518")
m.add(Polyline(locations=leg, color="#4c78a8", weight=2, fill=False, dash_array="6 6"))
m.add(umuki)
m.add(wedge)
m
```

<!-- style {"layers": [{"name": "RJTT"}, {"name": "landings", "color": "#79706e", "weight": 1, "opacity": 0.5}, {"name": "point merge", "weight": 2, "opacity": 0.8}, {"name": "published arc"}, {"name": "UMUKI"}, {"name": "WEDGE"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/point-merge-10.json"></div>
<!-- /output -->
