# Following the flight plan

Aircraft fly from point to point: along the legs of their flight plan, or
directly to a point further down the route when air traffic control clears
them to. Finding the points an aircraft flies to tells which route it
follows, where it takes a shortcut, and which parts of the flight plan it
skips.

The route of a flight plan (its
[Field 15](https://mode-s.org/aviationbook/chapters/data_sources/planned-route-encoding.html),
see the aviation book) is the route as filed, before
departure. It may change during the flight: air traffic control clears
directs and reroutes, vectors aircraft around weather or traffic, and the
crew may fly parallel to the route, with a lateral offset. The trajectory
tells which parts of the filed route were actually flown.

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

The examples on this page come from four long-haul flights recorded on
board: `af162` (Paris to Tokyo Haneda), `af279` (Tokyo Haneda to Paris),
`af333` (Boston to Paris) and `af342` (Paris to Montréal). For these samples
only, the `route` attribute holds the flight plan, resolved on the AIRAC
cycle of the day (see [flight plans](flight-plans.md)):

```python
from traffic.data.samples import af333

m = af333.route.map_leaflet(zoom=3)
m.add(af333)
m
```

<!-- style {"layers": [{"name": "route"}, {"name": "AF333"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-1.json"></div>
<!-- /output -->

## Towards a point

Three angles describe the direction of an aircraft (see
[navigation angles](https://mode-s.org/aviationbook/chapters/background/navigation-geometry.html#sec-navigation-angles)
in the aviation book):

- the **heading** is the direction the nose of the aircraft points to;
- the **track** is the direction of its motion over the ground: with wind,
  it differs from the heading by the drift angle;
- the **bearing** to a point is the direction from the aircraft to this
  point.

An aircraft flying to a point keeps its track (not its heading) equal to the
bearing to this point. `method="beacon"`
([`BeaconTrackBearingAlignment`](../reference/api/traffic.algorithms.navigation.md))
yields the segments where the track and the bearing differ by less than one
degree (`angle_precision`), for at least 30 seconds (`min_time`), as the
aircraft comes within 80 NM of the point (`min_distance`). The name of the
point is in the `navaid` column.

This approach does not need the flight plan: any set of points works, for
instance all the navaids around the trajectory. It is the right approach for
directs, which are parallel to no leg of the route. With a resolved flight
plan, the points of the route are the points to fly to. After the ocean,
`af333` flies from `MORAG` directly to `MID` (Midhurst), past `NUCHU` and
the points of `L18` (2 to 4 NM away), then towards `SFD`; over the Channel,
it leaves `UM605` (6 NM away) for `MOPAR`, on its arrival to Paris:

```python
import pandas as pd

europe = af333.after("2026-09-18 01:30")
table = pd.DataFrame(
    {
        "navaid": segment.navaid_max,
        "start": segment.start.strftime("%H:%M:%S"),
        "stop": segment.stop.strftime("%H:%M:%S"),
    }
    for segment in europe.aligned(af333.route)
    if segment.longer_than("1 min")
).sort_values("start")
table
```

<!-- style {"rows": 20} -->

<!-- output -->
<div class="dataframe" markdown>

| navaid  | start      | stop       |
| ------- | ---------- | ---------- |
| `BEXET` | `01:34:17` | `01:35:29` |
| `MORAG` | `01:35:50` | `02:10:40` |
| `MID`   | `02:11:03` | `02:31:44` |
| `SFD`   | `02:11:04` | `02:33:56` |
| `XIDIL` | `02:34:12` | `02:39:13` |
| `MOPAR` | `02:39:34` | `02:55:08` |
| `CRL`   | `02:55:43` | `03:00:43` |
| `BSN`   | `03:00:57` | `03:04:18` |
| `CH27R` | `03:17:35` | `03:27:45` |

</div>
<!-- /output -->

Several segments may overlap (`MID` and `SFD`, from 02:11): seen from the
aircraft, the points lie on the same line, and the aircraft flies towards
all of them. To keep one point at a time, group the overlapping segments (a
new group starts after the end of all the previous segments), and keep in
each group the first point in the order of the route, i.e. the next point
ahead (or the last one, `idxmax()`, to see how far a direct leads):

```python
names = [point.get("name") for point in af333.route.points()]
table = table.assign(
    rank=table.navaid.map(names.index),
    group=(table.start > table.stop.cummax().shift()).cumsum(),
)
table.loc[table.groupby("group")["rank"].idxmin()]
```

<!-- style {"rows": 20} -->

<!-- output -->
<div class="dataframe" markdown>

| navaid  | start      | stop       | rank | group |
| ------- | ---------- | ---------- | ---: | ----: |
| `BEXET` | `01:34:17` | `01:35:29` |   13 |     0 |
| `MORAG` | `01:35:50` | `02:10:40` |   14 |     1 |
| `MID`   | `02:11:03` | `02:31:44` |   19 |     2 |
| `XIDIL` | `02:34:12` | `02:39:13` |   23 |     3 |
| `MOPAR` | `02:39:34` | `02:55:08` |   27 |     4 |
| `CRL`   | `02:55:43` | `03:00:43` |   28 |     5 |
| `BSN`   | `03:00:57` | `03:04:18` |   29 |     6 |
| `CH27R` | `03:17:35` | `03:27:45` |   30 |     7 |

</div>
<!-- /output -->

On the map, the route (in pink), the trajectory, and the segments flown
towards a point of the route (in orange):

```python
m = af333.route.map_leaflet(zoom=7, center=(50.2, 0.0))
m.add(af333)
m.add(af333.aligned(af333.route), color="#f58518")
m
```

<!-- style {"layers": [{"name": "route"}, {"name": "AF333"}, {"name": "towards a point"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-4.json"></div>
<!-- /output -->

## Along a route, with a lateral offset

Aircraft do not always fly on the centreline of their route. Over the ocean,
the
[Strategic Lateral Offset Procedure](https://skybrary.aero/articles/strategic-lateral-offset-procedures-slop)
(SLOP) lets pilots fly parallel to the route, 0.1 to 2 NM to its right, to
reduce the risk of collision between aircraft navigating with the same
precision on the same tracks. Some routes require an offset: in western
China, aircraft fly 3 NM to the right of several airways.

With an offset `d`, the bearing to the next point differs from the track by
`asin(d / D)`, at a distance `D` of the point: the angle grows as the
aircraft comes closer, and the first approach loses the alignment (with a
3 NM offset, 2° at 80 NM, 9° at 20 NM). Over the North Atlantic, `af333`
flies 1 NM to the right of track X: towards a point, it is only aligned far
from the points of the track. The distance of the aircraft to the leg stays
equal to the offset instead.

`method="offset"`
([`LateralOffsetAlignment`](../reference/api/traffic.algorithms.navigation.md))
takes the route: the flight plan resolved by
[`resolver.parse_route()`](flight-plans.md), a
[`FlightPlan`](../reference/api/traffic.core.flightplan.md), or a sequence of
points. A segment is aligned on a leg (two consecutive points of the route)
when the aircraft is between the two points, flies parallel to the leg, and
stays at a constant distance from it. Legs are geodesics: over the North
Atlantic, a straight line between two points on a Mercator map departs from
the leg by about 6 NM halfway, so the maps draw the legs along the geodesic.
The segments get the columns `previous` and `navaid` (the points at both
ends of the leg), `xtd` (the distance to the leg, in NM, positive to the
right) and `offset` (its median, rounded to 0.1 NM).

Over the North Atlantic, `af342` flies 0.5 NM to the right of track D, from
its entry point (`PIKIL`) to Canada, until `ANATI`, and on the centreline
before the ocean:

```python
from traffic.data.samples import af342

segments = af342.query("altitude > 20000").aligned(
    af342.route, method="offset"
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
m = af342.route.map_leaflet(zoom=12, center=(58.0, -30.0))
m.add(af342)
m.add(af342.aligned(af342.route, method="offset"), color="#f58518")
m
```

<!-- style {"layers": [{"name": "route"}, {"name": "AF342"}, {"name": "offset"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-6.json"></div>
<!-- /output -->

From Xinjiang to Inner Mongolia, `af162` flies 3 NM to the right of the
airways, here along `W270` in the Gobi desert, around `NOLOM`:

```python
from traffic.data.samples import af162

m = af162.route.map_leaflet(zoom=7, center=(41.6, 103.0))
m.add(af162)
m.add(af162.aligned(af162.route, method="offset"), color="#f58518")
m
```

<!-- style {"layers": [{"name": "route"}, {"name": "AF162"}, {"name": "offset"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/aligned-7.json"></div>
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
