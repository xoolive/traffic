# Following the flight plan

Aircraft fly from point to point: along the legs of their flight plan, or
directly to a point further down the route when air traffic control clears
them to. Finding the points an aircraft flies to tells which route it
follows, where it takes a shortcut, and which parts of the flight plan it
skips.

[`Flight.aligned()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.aligned)
detects the segments of a trajectory aligned with navigation points. It
returns a [`FlightIterator`](../reference/api/traffic.core.iterator.md) (see
[iterating over segments of a flight](iteration.md#iterating-over-segments-of-a-flight)),
and offers two approaches:

- towards a point (`method="beacon"`, the default): the aircraft flies to the
  point, wherever it comes from;
- along the legs of a route (`method="offset"`): the aircraft follows the
  route from one point to the next, on its centreline or parallel to it,
  with a lateral offset.

## Four long-haul flights

The examples on this page come from four flights recorded on board, with
the frames of the aircraft (ADS-B and Comm-B) and its flight plan, resolved
on the AIRAC cycle of the day (see [flight plans](flight-plans.md)):

| Sample  | Flight                    | Date              |
| ------- | ------------------------- | ----------------- |
| `af342` | Paris to Montréal (NAT D) | 14 September 2025 |
| `af333` | Boston to Paris (NAT X)   | 17 September 2026 |
| `af162` | Paris to Tokyo Haneda     | 15 November 2026  |
| `af279` | Tokyo Haneda to Paris     | 20 November 2026  |

`af342` is the decoded trajectory (resampled every second), `af342_raw` the
frames, and `af342_route` the resolved flight plan:

```python
from traffic.data.samples import af342, af342_route

m = af342.map_leaflet(zoom=3)
m.add(af342_route.leaflet())
m
```

<!-- style {"layers": [{"name": "AF342"}, {"name": "route"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-1.json"></div>
<!-- /output -->

## Towards a point

The track of an aircraft flying to a point is equal to the bearing to this
point. `method="beacon"`
([`BeaconTrackBearingAlignment`](../reference/api/traffic.algorithms.navigation.md))
yields the segments where the two angles differ by less than one degree
(`angle_precision`), for at least 30 seconds (`min_time`), as the aircraft
comes within 80 NM of the point (`min_distance`). The name of the point is in
the `navaid` column.

Over Europe, the route of `af162` is a series of directs between points
(free route airspace). The aircraft flies to `TRA` and `GAMSA`, which lie on
the same line, but turns 12 NM before `GAMSA` and flies directly to `INVED`
(Hungary), past `UMVEG` (11 NM away). From `INVED`, it flies along the route
to `NERDI` and `ASNEL`:

```python
import pandas as pd
from traffic.data.samples import af162, af162_route

europe = af162.between("2026-11-15 13:40", "2026-11-15 15:50")
pd.DataFrame(
    {
        "navaid": segment.navaid_max,
        "start": segment.start.strftime("%H:%M"),
        "stop": segment.stop.strftime("%H:%M"),
    }
    for segment in europe.aligned(af162_route)
    if segment.longer_than("2 min")
)
```

<!-- output -->
<div class="dataframe" markdown>

| navaid  | start   | stop    |
| ------- | ------- | ------- |
| `TRA`   | `14:17` | `14:25` |
| `GAMSA` | `14:17` | `14:25` |
| `INVED` | `15:11` | `15:25` |
| `NERDI` | `15:11` | `15:42` |
| `ASNEL` | `15:11` | `15:49` |

</div>
<!-- /output -->

Over the Alps, the segments flown towards a point of the route (in orange),
and the route (in pink):

```python
def towards_the_route(flight):
    return flight.aligned(af162_route)


alps = af162.between("2026-11-15 14:00", "2026-11-15 15:20")
m = alps.map_leaflet(
    zoom=7, center=(47.5, 10.5), highlight={"#f58518": towards_the_route}
)
m.add(af162_route.leaflet())
m
```

<!-- style {"layers": [{"name": "AF162"}, {"name": "towards a point"}, {"name": "route"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-3.json"></div>
<!-- /output -->

This approach does not need the flight plan: any set of points works, for
instance all the navaids around the trajectory. It is the right approach for
directs, which are parallel to no leg of the route. With a resolved flight
plan, the points of the route are the points to fly to: after Boston, `af333`
flies directly to the entry point of the track (`50/50`), without passing
`ALLEX` and `ELSIR`, and after the ocean, directly to `MID` (Midhurst), four
points further down the route:

```python
from traffic.data.samples import af333, af333_route

segments = af333.aligned(af333_route)
pd.DataFrame(
    {
        "navaid": segment.navaid_max,
        "start": segment.start.strftime("%H:%M"),
        "minutes": round(segment.duration.total_seconds() / 60),
    }
    for segment in segments
    if segment.longer_than("10 min")
)
```

<!-- output -->
<div class="dataframe" markdown>

| navaid  | start   | minutes |
| ------- | ------- | ------: |
| `50/50` | `22:29` |      43 |
| `52/40` | `23:18` |      35 |
| `54/30` | `23:59` |      33 |
| `54/20` | `00:38` |      31 |
| `DOGAL` | `01:15` |      12 |
| `MORAG` | `01:35` |      35 |
| `MID`   | `02:11` |      21 |
| `SFD`   | `02:11` |      23 |
| `MOPAR` | `02:39` |      16 |
| `CH27R` | `03:17` |      10 |

</div>
<!-- /output -->

On the map, the segments flown towards a point of the route:

```python
def towards_its_route(flight):
    return flight.aligned(af333_route)


m = af333.map_leaflet(zoom=3, highlight={"#f58518": towards_its_route})
m.add(af333_route.leaflet())
m
```

<!-- style {"layers": [{"name": "AF333"}, {"name": "towards a point"}, {"name": "route"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-5.json"></div>
<!-- /output -->

## Along a route, with a lateral offset

Aircraft do not always fly on the centreline of their route. Over the ocean,
the Strategic Lateral Offset Procedure (SLOP) lets pilots fly parallel to the
route, 0.1 to 2 NM to its right, to reduce the risk of collision between
aircraft navigating with the same precision on the same tracks. Some routes
require an offset: in western China, aircraft fly 3 NM to the right of
several airways.

With an offset `d`, the bearing to the next point differs from the track by
`asin(d / D)`, at a distance `D` of the point: the angle grows as the
aircraft comes closer, and the first approach loses the alignment (with a
3 NM offset, 2° at 80 NM, 9° at 20 NM). The distance of the aircraft to the
leg stays equal to the offset instead.

`method="offset"`
([`LateralOffsetAlignment`](../reference/api/traffic.algorithms.navigation.md))
takes the route: the flight plan resolved by
[`resolver.parse_route()`](flight-plans.md), a
[`FlightPlan`](../reference/api/traffic.core.flightplan.md), or a sequence of
points. A segment is aligned on a leg (two consecutive points of the route)
when the aircraft is between the two points, flies parallel to the leg, and
stays at a constant distance from it. Legs are geodesics: over the North
Atlantic, a straight line between two points on a Mercator map departs from
the leg by about 6 NM halfway, so the maps draw the legs along the geodesic. The segments get the columns `previous`
and `navaid` (the points at both ends of the leg), `xtd` (the distance to the
leg, in NM, positive to the right) and `offset` (its median, rounded to
0.1 NM).

Over the North Atlantic, `af342` flies 0.5 NM to the right of track D, from
its entry point (`PIKIL`) to Canada, until `ANATI`, and on the centreline
before the ocean:

```python
segments = af342.query("altitude > 20000").aligned(
    af342_route, method="offset"
)
pd.DataFrame(
    {
        "previous": segment.previous_max,
        "navaid": segment.navaid_max,
        "offset": segment.offset_max,
        "minutes": round(segment.duration.total_seconds() / 60),
    }
    for segment in segments
    if segment.longer_than("5 min")
)
```

<!-- style {"rows": 20} -->

<!-- output -->
<div class="dataframe" markdown>

| previous | navaid  | offset | minutes |
| -------- | ------- | -----: | ------: |
| `MOPAT`  | `LUNIG` |    0.0 |       9 |
| `PIKIL`  | `57/20` |    0.5 |      12 |
| `57/20`  | `58/30` |    0.5 |      41 |
| `58/30`  | `58/40` |    0.5 |      41 |
| `58/40`  | `57/50` |    0.5 |      42 |
| `57/50`  | `HOIST` |    0.5 |      24 |
| `YYR`    | `ANATI` |    0.5 |      30 |
| `YYR`    | `ANATI` |    0.2 |      18 |

</div>
<!-- /output -->

Near `58/30`, the aircraft passes 0.5 NM to the right of the point, and turns
onto the next leg with the same offset:

```python
def offset(flight):
    return flight.aligned(af342_route, method="offset")


nat = af342.between("2025-09-14 11:45", "2025-09-14 12:05")
m = nat.map_leaflet(zoom=12, center=(58.0, -30.0), highlight={"#f58518": offset})
m.add(af342_route.leaflet())
m
```

<!-- style {"layers": [{"name": "AF342"}, {"name": "0.5 NM offset"}, {"name": "route"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-7.json"></div>
<!-- /output -->

From Xinjiang to Inner Mongolia, `af162` flies 3 NM to the right of the
airways, here along `W270` in the Gobi desert, at `NOLOM`:

```python
def offset(flight):
    return flight.aligned(af162_route, method="offset")


gobi = af162.between("2026-11-15 22:20", "2026-11-15 22:50")
m = gobi.map_leaflet(
    zoom=10, center=(41.6, 103.0), highlight={"#f58518": offset}
)
m.add(af162_route.leaflet())
m
```

<!-- style {"layers": [{"name": "AF162"}, {"name": "3 NM offset"}, {"name": "route"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-8.json"></div>
<!-- /output -->

The offset is only measured on the legs of the route: an aircraft on a
direct is parallel to no leg (a point of the route skipped by the direct may
lie close to it, but the distance to the legs on either side of this point
changes along the direct). Slow drifts to or from the centreline, as at the
end of an offset, are not offsets either: the distance to the leg must not
change by more than the tolerance (0.3 NM, `tolerance`) in 10 minutes.

The parameters are:

- `max_offset` (10 NM): the largest offset to detect;
- `side` (`"right"`): the side of the offset, as in the procedures, or
  `"both"`;
- `tolerance` (0.3 NM): how much the distance to the leg may vary;
- `angle_precision` (1°): the largest difference between the track and the
  direction of the leg.

!!! note "What the trajectories show"

    On long-haul flights recorded on board, with their flight plans:

    - over the North Atlantic, aircraft fly 1 NM to the right of the tracks
      (0.5 NM on some flights), from the oceanic entry point, and on the
      polar route through Alaska and the Arctic;
    - in western China (A343, B215, W188, W270), 3 NM to the right, for
      about 1,500 NM; over the Yellow Sea towards Korea, 5 NM;
    - elsewhere (Europe, Russia, Japan), on the centreline;
    - on directs, on the centreline of the direct.

## Which approach?

- To find the points an aircraft flies to, without its flight plan, or with
  directs: towards a point (`method="beacon"`).
- To follow a flight along its filed route, and measure the offsets: along
  the route (`method="offset"`).
