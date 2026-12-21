# Flight phases

Is the aircraft on the ground, climbing, descending, or flying level? The
altitude, the speed and the vertical rate of a trajectory tell it, minute
by minute.
[`Flight.phases()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.phases)
adds a `phase` column to the trajectory, with one of the labels `GROUND`,
`CLIMB`, `DESCENT`, `CRUISE`, `LEVEL`, or `NA` when no label applies.

!!! quote "Reference"

    The labels come from the fuzzy logic method of
    [OpenAP](https://openap.dev/), presented in:

    Junzi Sun, Joost Ellerbroek and Jacco M. Hoekstra.
    **Flight Extraction and Phase Identification for Large Automatic
    Dependent Surveillance–Broadcast Datasets.** _Journal of Aerospace
    Information Systems_ 14(10), 2017.
    [doi:10.2514/1.I010520](https://doi.org/10.2514/1.I010520)

## How phases are labelled

The trajectory is cut in time windows of one minute (`twindow=60`, in
seconds). In each window, the mean altitude, ground speed and vertical rate
are compared with fuzzy sets: an altitude is _on the ground_, _low_ or
_high_; a vertical rate is _zero_, _positive_ or _negative_; a speed is
_low_, _medium_ or _high_. Each set has a degree of membership between 0
and 1 rather than a hard threshold: 15,000 ft is somewhat low and somewhat
high. Five rules combine them:

| phase     | altitude  | vertical rate | speed  |
| --------- | --------- | ------------- | ------ |
| `GROUND`  | on ground | zero          | low    |
| `CLIMB`   | low       | positive      | medium |
| `DESCENT` | low       | negative      | medium |
| `CRUISE`  | high      | zero          | high   |
| `LEVEL`   | low       | zero          | medium |

The rule with the highest degree gives its label to all the points of the
window. The last window of the trajectory, often incomplete, keeps the
label `NA`.

A training flight around Amsterdam, with many approaches and climbs:

```python
import altair as alt
from traffic.data.samples import belevingsvlucht

belevingsvlucht.phases().resample("10s").chart().encode(
    alt.X("utchoursminutes(timestamp):T").title(None),
    alt.Y("altitude").scale(domainMin=0).title("altitude (in ft)"),
    alt.Color("phase")
    .scale(
        domain=["LEVEL", "CLIMB", "DESCENT", "NA"],
        range=["#b279a2", "#f58518", "#54a24b", "#bab0ac"],
    )
    .legend(orient="bottom"),
).mark_circle().properties(width=500)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/flight-phases-1.json"></div>
<!-- /output -->

The labels depend on the data in each window: missing altitudes or vertical
rates make the means meaningless. In particular, resampling a trajectory
across a gap may create points with no altitude, labelled `LEVEL` (see
[resampling](resampling.md)).

## Cruise or level flight

On a long-haul flight, `CRUISE` and `LEVEL` both describe level flight, at
high altitude and high speed for the former, at lower altitude and medium
speed for the latter, for instance in a holding pattern or on a
level-off during the climb. The step climb of `AF333`, from Boston to Paris,
from 39,000 ft to 40,000 ft, appears as a short climb in the middle of the
cruise:

```python
from traffic.data.samples import af333

af333.resample("10s").phases().chart().encode(
    alt.X("utcdayhoursminutes(timestamp):T").title(None),
    alt.Y("altitude").scale(domainMin=0).title("altitude (in ft)"),
    alt.Color("phase")
    .scale(
        domain=["CRUISE", "LEVEL", "CLIMB", "DESCENT", "NA"],
        range=["#e45756", "#b279a2", "#f58518", "#54a24b", "#bab0ac"],
    )
    .legend(orient="bottom"),
).mark_circle(size=12).properties(width=500)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/flight-phases-2.json"></div>
<!-- /output -->

## Segments of a given phase

Selecting the points of a phase with
[`Flight.query()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.query)
leaves gaps between them: [split](iteration.md#splitting-at-gaps) the result
to get a segment for each climb:

```python
phases = belevingsvlucht.phases()
climbs = phases.query('phase == "CLIMB"').split("1 min")
for climb in climbs:
    print(
        f"{climb.start:%H:%M} {climb.stop:%H:%M}",
        f"{climb.altitude_min:>6.0f} ft → {climb.altitude_max:>6.0f} ft",
    )
```

<!-- output -->

```text
15:21 15:27    224 ft →  11025 ft
16:08 16:11   2000 ft →   6000 ft
16:17 16:20   6000 ft →  12975 ft
16:23 16:24  13000 ft →  13825 ft
16:54 16:56   2000 ft →   6000 ft
17:01 17:07   6000 ft →  18000 ft
17:27 17:31   1975 ft →   6000 ft
17:35 17:37   6000 ft →   8999 ft
17:39 17:41   8999 ft →  10000 ft
17:46 17:48  10000 ft →  11000 ft
18:16 18:18   2000 ft →   6000 ft
18:22 18:24   6000 ft →   8999 ft
18:28 18:30   8999 ft →  13999 ft
19:12 19:15   1975 ft →   6000 ft
19:19 19:22   6025 ft →  14025 ft
19:49 19:50   1950 ft →   2800 ft
19:51 19:53   3050 ft →   6000 ft
19:59 20:01   6000 ft →   8999 ft
```

<!-- /output -->

On a map, each phase in its own colour:

```python
m = belevingsvlucht.map_leaflet(zoom=9)
for phase, color in [("CLIMB", "#f58518"), ("DESCENT", "#54a24b")]:
    m.add(phases.query(f"phase == '{phase}'").split("1 min"), color=color)
m
```

<!-- style {"layers": [{"name": "belevingsvlucht", "weight": 1.5}, {"name": "climb", "weight": 4}, {"name": "descent", "weight": 4}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/flight-phases-4.json"></div>
<!-- /output -->

Phases combine with other methods. The intersection operator `&` returns
the part of a trajectory belonging to both its operands: here, the part of
the first climb during the take-off from Amsterdam (see
[runway detection](runway-detection.md)):

```python
takeoff = belevingsvlucht.next('takeoff("EHAM")')
print((takeoff & climbs.next()).duration)
```

<!-- output -->

```text
0 days 00:00:23
```

<!-- /output -->

The take-off segment, from 300 ft to 1,250 ft, lies entirely within the
first climb, which goes on up to 11,000 ft.
