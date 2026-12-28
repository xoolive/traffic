# Runway detection

Which runway does an aircraft land on, or take off from? ADS-B trajectories
do not tell it directly, but the geometry does: on final approach, aircraft
fly along the extended centreline of the runway; at take-off, they
accelerate along the runway.

!!! note "Reference"

    The detection of landings and take-offs follows the rule-based methods
    presented in:

    Xavier Olive, Junzi Sun, Adrien Lafage and Luis Basora.
    **Detecting Events in Aircraft Trajectories: Rule-based and Data-driven
    Approaches.** _Proceedings of the 8th OpenSky Symposium_, 2020.
    [doi:10.3390/proceedings2020059008](https://doi.org/10.3390/proceedings2020059008)

## Landing runway

[`Flight.landing()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.landing)
yields the segments of a trajectory aligned with the runways of an airport
([`LandingAlignedOnILS`](../reference/api/traffic.algorithms.navigation.md)).
A segment is aligned with a runway when the aircraft flies towards the
threshold, less than 0.1 NM away from the extended centreline
(`angle_tolerance`), for at least one minute (`min_duration`), below 5,000 ft
above the airport (`max_ft_above_airport`). The name of the runway is in the
`ILS` column.

The method returns a [`FlightIterator`](../reference/api/traffic.core.iterator.md)
(see [iterating over segments of a flight](iteration.md#iterating-over-segments-of-a-flight)):
a trajectory may be aligned with several runways, one after the other.

```python
from traffic.data.samples import belevingsvlucht

for segment in belevingsvlucht.landing("EHAM"):
    print(f"runway {segment.ILS_max}, landing at {segment.stop:%H:%M}")
```

<!-- output -->

```text
runway 06, landing at 20:17
```

<!-- /output -->

Without the airport, `method="anywhere"`
([`LandingAnyAttempt`](../reference/api/traffic.algorithms.navigation.md))
first looks for the most plausible airport near each part of the trajectory
flown at low altitude. The `belevingsvlucht` sample trains approaches at
Lelystad before landing at Schiphol:

On a map, the final approach to runway 06, labelled with the runway:

```python
m = belevingsvlucht.map_leaflet(airport="EHAM", zoom=12, center=(52.285, 4.71))
m.add(belevingsvlucht.landing("EHAM").final(), color="#f58518")
m
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-2.json"></div>
<!-- /output -->

```python
for attempt in belevingsvlucht.landing(method="anywhere"):
    print(f"{attempt.airport_max} runway {attempt.ILS_max}")
```

<!-- output -->

```text
EHLE runway 23
EHLE runway 05
EHLE runway 23
EHLE runway 05
EHLE runway 23
EHAM runway 06
```

<!-- /output -->

## Take-off runway

[`Flight.takeoff()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.takeoff)
yields the segments of a trajectory taking off from a runway of an airport.
Two methods are available:

- `method="polygon_based"` (the default,
  [`PolygonBasedRunwayDetection`](../reference/api/traffic.algorithms.navigation.md)):
  a trapeze is drawn from the threshold of each runway, along its axis:
  50 m on each side of the threshold, 6 km long, opening by 5° on each
  side. The parts of the trajectory climbing or level below 2,000 ft above
  the airport are clipped in each trapeze; a candidate must reach 140 kts,
  and the longest one gives the runway;
- `method="track_based"`
  ([`TrackBasedRunwayDetection`](../reference/api/traffic.algorithms.navigation.md)):
  the positions within 5 NM of the airport, below 1,500 ft above it, and
  climbing faster than 257 ft/min. Their median track gives the runway
  with the closest bearing, within 10°; among parallel runways, the one
  closest to the trajectory.

The name of the runway is in the `runway` column:

```python
takeoff = belevingsvlucht.takeoff("EHAM").next()
print(f"runway {takeoff.runway_max} at {takeoff.start:%H:%M}")
```

<!-- output -->

```text
runway 36C at 15:21
```

<!-- /output -->

The `belevingsvlucht` sample starts in the air, at 224 ft, and turns right
right after take-off: the median track of its first climbing positions,
17.5°, is too far from the 3° axis of runway 36C, and the track-based method
finds nothing. On the trajectories of the `zurich_airport` sample, both
methods apply:

```python
from traffic.data.samples import zurich_airport

for callsign in ["ACA879", "SWR137H", "SWR5220"]:
    flight = zurich_airport[callsign]
    polygon = flight.takeoff("LSZH").next()
    track = flight.takeoff("LSZH", method="track_based").next()
    print(
        f"{callsign:<8} polygon_based: {polygon.runway_max:<3}",
        f"track_based: {track.runway_max}",
    )
```

<!-- output -->

```text
ACA879   polygon_based: 16  track_based: 16
SWR137H  polygon_based: 28  track_based: 28
SWR5220  polygon_based: 28  track_based: 28
```

<!-- /output -->

Both methods agree on the runway, but not on the segment. For `ACA879`,
the polygon-based method yields 1 min 49 s of trajectory, from the lift-off
(at 96 kts) until the aircraft leaves the trapeze of runway 16, at
3,225 ft. The trapezes of all the runways are drawn below (in orange), with
the segment (in red):

```python
from ipyleaflet import Polygon
from traffic.algorithms.navigation.takeoff import PolygonBasedRunwayDetection

flight = zurich_airport["ACA879"]
detection = PolygonBasedRunwayDetection("LSZH")
m = flight.map_leaflet(airport="LSZH", zoom=12, center=(47.44, 8.57))
for name, trapeze in detection.runway_polygons.items():
    locations = [(lat, lon) for lon, lat in trapeze.exterior.coords]
    m.add(Polygon(locations=locations, color="#f58518", weight=1, name=f"runway {name}"))
m.add(flight.takeoff("LSZH").next(), color="#e45756")
m
```

<!-- style {"layers": [{"name": "LSZH"}, {"name": "ACA879"}, {"name": "trapezes"}, {"name": "polygon_based"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-6.json"></div>
<!-- /output -->

The track-based method yields the 30 seconds of the initial climb below
1,500 ft above the airport (in green). Its median track gives the runway:

```python
from traffic.data import airports

segment = flight.takeoff("LSZH", method="track_based").next()
print(f"median track: {segment.data.track.median():.1f}°")
for runway in airports["LSZH"].runways.list:
    print(f"runway {runway.name}: {runway.bearing:.1f}°")
```

<!-- output -->

```text
median track: 155.0°
runway 10: 95.9°
runway 28: 275.9°
runway 14: 137.2°
runway 32: 317.3°
runway 16: 155.0°
runway 34: 335.0°
```

<!-- /output -->

```python
m = flight.map_leaflet(airport="LSZH", zoom=12, center=(47.44, 8.57))
m.add(segment, color="#54a24b")
m
```

<!-- style {"layers": [{"name": "LSZH"}, {"name": "ACA879"}, {"name": "track_based"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-8.json"></div>
<!-- /output -->

## Runway changes

An aircraft may change runways during its final approach, without climbing
in between. Two manoeuvres are common:

- a **sidestep**: the aircraft is established on the instrument approach
  (the localiser of the ILS) of a runway, and air traffic control clears it
  to land on a parallel runway. The aircraft leaves the approach path and
  lines up with the other runway, before or after it sees the runway;
- a **circle-to-land** (circling approach): the aircraft follows the
  instrument approach of a runway down to a minimum altitude, then
  manoeuvres visually to land on another runway, which has no suitable
  instrument approach or is better aligned with the wind.

`method="runway_change"`
([`LandingWithRunwayChange`](../reference/api/traffic.algorithms.navigation.md))
yields the pieces of trajectory aligned with two runways of the same
airport, not separated by a climbing phase. The `ILS` column holds the
runway the aircraft aligns with at each instant.

### Parallel runways

In the trajectories of the [getting started](../getting-started.md) page,
`AFR17YC` is established on the approach to runway 08R at Paris–Charles
de Gaulle, from 16.5 NM down to 9 NM from the threshold, at 2,900 ft. It
then moves to the parallel runway 08L, 390 m to the north, within 0.6 NM,
and follows its approach down to the runway:

```python
from traffic.data.samples import quickstart

flight = quickstart["AFR17YC"]
for segment in flight.landing("LFPG"):
    print(f"{segment.start:%H:%M:%S} {segment.stop:%H:%M:%S} {segment.ILS_max}")
```

<!-- output -->

```text
13:34:17 13:36:33 08R
13:36:35 13:39:59 08L
```

<!-- /output -->

On the map, `Map.add()` labels each segment with the runways of its `ILS`
column:

```python
first, second = flight.landing("LFPG")
m = flight.map_leaflet(airport="LFPG", zoom=11, center=(48.99, 2.42))
m.add(first, color="#f58518")
m.add(second, color="#54a24b")
m
```

<!-- style {"layers": [{"name": "LFPG"}, {"name": "AFR17YC"}, {"name": "08R"}, {"name": "08L"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-10.json"></div>
<!-- /output -->

### Circle-to-land

At Zurich, `AFR67FP` follows the approach to runway 14 down to 0.2 NM from
its threshold, about 400 ft above the airport. It then turns right by 18° to
line up with runway 16, whose threshold lies 840 m further south-east. Its
final alignment with runway 16 is short (38 seconds, from 1.3 NM): with the
default `min_duration` of one minute, only runway 14 is detected.

```python
from traffic.data.datasets import landing_zurich_2019

flight = landing_zurich_2019["AFR67FP_926"]
for segment in flight.landing("LSZH", min_duration="15s"):
    print(f"{segment.start:%H:%M:%S} {segment.stop:%H:%M:%S} {segment.ILS_max}")
```

<!-- output -->

```text
13:28:14 13:31:28 14
13:31:06 13:31:44 16
```

<!-- /output -->

```python
first, second = flight.landing("LSZH", min_duration="15s")
m = flight.map_leaflet(airport="LSZH", zoom=12, center=(47.5, 8.49))
m.add(first, color="#f58518")
m.add(second, color="#54a24b")
m
```

<!-- style {"layers": [{"name": "LSZH"}, {"name": "AFR67FP"}, {"name": "14"}, {"name": "16"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-12.json"></div>
<!-- /output -->

Such manoeuvres are rare: among the 19,480 landings at Zurich in the
`landing_zurich_2019` dataset (October and November 2019), this is the only
one aligned with runway 14 and landing on runway 16.

## Runway changes in the track signal

The rules above detect a runway change when the aircraft aligns with each
runway long enough. Another approach looks at the trajectories as signals:
the track angle of aircraft on their final approach, as a function of the
distance to the threshold, is nearly the same for all aircraft, and a
principal component analysis of these signals singles out the trajectories
which deviate most from the usual behaviour. Most of them change runway on
short final. Both approaches are complementary: the statistical one needs no
threshold on the duration of the alignment, and also reveals other unusual
approaches, such as late interceptions of the runway axis.

Runway changes on short final matter for safety. A runway excursion is an
aircraft leaving the runway surface during take-off or landing: it veers off
the side of the runway, or overruns its end. Most excursions happen at
landing, and unstable approaches are among their main precursors: an
aircraft which is not stabilised on the runway axis, on the glide path and
at the right speed when it reaches a few hundred feet above the runway
should go around. This section reproduces the analysis of the paper below
on the trajectories of the `landing_toulouse_2017` dataset.

!!! note "Reference"

    Xavier Olive and Pierre Bieber. **Quantitative Assessments of Runway
    Excursion Precursors using Mode S data.** _Proceedings of the 8th
    International Conference on Research in Air Transportation (ICRAT)_,
    2018.

### Final approaches on runway 32

The [`landing_toulouse_2017`](../reference/api/traffic.data.datasets.md)
dataset contains 6,684 trajectories landing at Toulouse–Blagnac airport
(LFBO) in February 2017. The airport has two close parallel runways,
14L/32R and 14R/32L, with staggered thresholds.

We keep the final approaches on runways 32L and 32R: the last segment of the
trajectory aligned with one of these runways (see
[above](#landing-runway)) gives the landing runway, and we
keep the last 8 nautical miles before its threshold. A `sequence` column
lists the runways the aircraft aligned with before landing.

```python
from traffic.core import Flight
from traffic.data import airports
from traffic.data.datasets import landing_toulouse_2017

thresholds = {runway.name: runway for runway in airports["LFBO"].runways.list}


def flight_id(flight: Flight) -> str:
    """An identifier for each trajectory: its callsign and start time."""
    return f"{flight.callsign}_{flight.start:%d%H%M}"


def final_approach(flight: Flight) -> None | Flight:
    segments = list(flight.landing("LFBO"))
    if len(segments) == 0 or segments[-1].ILS_max not in ("32L", "32R"):
        return None
    runway = segments[-1].ILS_max
    final = (
        flight.before(segments[-1].stop)
        .distance(thresholds[runway])  # in nautical miles
        .query("distance < 8")
    )
    if final is None:
        return None
    final = final.split("20s").final()  # the last continuous piece
    if final is None or final.distance_max < 7.5:
        return None
    return final.assign(
        flight_id=flight_id(flight),
        runway=runway,
        sequence=", ".join(dict.fromkeys(s.ILS_max for s in segments)),
    )


finals = landing_toulouse_2017.iterate_lazy().pipe(final_approach).eval()
print(f"{len(finals)} final approaches")
print(finals.data.groupby("flight_id").runway.first().value_counts().to_string())
```

<!-- output -->

```text
1433 final approaches
runway
32L    887
32R    546
```

<!-- /output -->

The track angle of these trajectories (300 of them on the plot), as a
function of the distance to the threshold, is close to the 323° axis of the runways, with a few
exceptions:

```python
import altair as alt

# 300 trajectories out of 1433, 15 points each: enough to see the shapes
resampled = finals.sample(300, seed=0).resample(15).eval()
alt.Chart(resampled.data[["flight_id", "distance", "track"]]).mark_line(
    color="#4c78a8", opacity=0.2, strokeWidth=0.5
).encode(
    alt.X("distance").scale(reverse=True).title("distance to threshold (in NM)"),
    alt.Y("track").scale(domain=[290, 360], clamp=True).title("track angle (in degrees)"),
    alt.Detail("flight_id"),
).properties(width=640)
```

<!-- style {"max_rows": 5000} -->

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/runway-detection-14.json"></div>
<!-- /output -->

### Functional principal component analysis

Each final approach is resampled to 50 points: its track angle, as a
deviation from the 323° axis of the runway, becomes a vector of 50 values,
and the dataset a matrix with one row per trajectory. We remove the few
signals with missing values, or deviating by more than 30° from the axis,
due to erroneous positions.
A principal component analysis finds the directions of this space along
which the trajectories vary most: they are _modes of variation_, functions
of the distance to the threshold, around the average signal. Each
trajectory is then described by its _scores_, its coordinates along these
modes.

??? info "Technical details"

    The principal component analysis is usually presented as the
    diagonalisation of the covariance matrix $C = X^\top X / (n - 1)$ of the
    centred data $X$. The singular value decomposition $X = U S V^\top$ gives
    the same result without computing $C$: since
    $C = V \, S^2 / (n - 1) \, V^\top$, the rows of $V^\top$ are the modes,
    $S^2 / (n - 1)$ their variances, and $X V$ the scores. `PCA` in
    scikit-learn computes exactly this decomposition; `numpy.linalg.svd` does
    the same with no other dependency than NumPy.

```python
import numpy as np

flight_ids = [flight.flight_id for flight in finals]
track = np.vstack([flight.resample(50).data.track.to_numpy() for flight in finals])
# deviation from the runway axis, between -180° and 180° (no jump at 360°)
X = (track - 323 + 180) % 360 - 180
# remove signals with missing values, or erroneous positions
keep = ~np.isnan(X).any(axis=1) & (np.abs(X) < 30).all(axis=1)
X, flight_ids = X[keep], [f for f, k in zip(flight_ids, keep) if k]

mean = X.mean(axis=0)
_, S, components = np.linalg.svd(X - mean, full_matrices=False)
variance = S**2 / (len(X) - 1)
scores = (X - mean) @ components.T

print(f"{len(X)} trajectories")
for i in range(4):
    print(f"component {i + 1}: {variance[i] / variance.sum():.0%} of the variance")
```

<!-- output -->

```text
1425 trajectories
component 1: 20% of the variance
component 2: 16% of the variance
component 3: 14% of the variance
component 4: 11% of the variance
```

<!-- /output -->

The plot below shows the average signal, and the signals obtained by moving
one standard deviation along each of the first three modes:

```python
import pandas as pd

distance = np.linspace(8, 0, 50)
modes = pd.concat(
    pd.DataFrame(
        dict(
            distance=distance,
            track=signal,
            signal=name,
            line=line,
            component=f"component {i + 1}",
        )
    )
    for i in range(3)
    for line, name, signal in [
        ("mean", "average", mean),
        ("plus", "± one standard deviation", mean + np.sqrt(variance[i]) * components[i]),
        ("minus", "± one standard deviation", mean - np.sqrt(variance[i]) * components[i]),
    ]
)

alt.Chart(modes).mark_line().encode(
    alt.X("distance").scale(reverse=True).title("distance to threshold (in NM)"),
    alt.Y("track").title("deviation from the runway axis (in degrees)"),
    alt.Color("signal").scale(range=["#f58518", "#4c78a8"]),
    alt.StrokeDash("signal").scale(range=[[1, 0], [4, 2]]),
    alt.Detail("line"),
).properties(width=190, height=180).facet(alt.Facet("component").title(None).header(labelFontSize=12, labelPadding=28))
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/runway-detection-16.json"></div>
<!-- /output -->

All modes vanish in the last 3 NM, where aircraft are established on the
runway axis. The first mode describes aircraft which join the axis late,
from one side, between 8 and 6 NM; the second and third modes have the
shape of an S, typical of a lateral offset: the aircraft leaves one axis
and joins a parallel one, around 6 NM and 5 NM from the threshold.

### Late runway changes

The paper selects the trajectories with the strongest scores along the
second mode: the 2% with the largest absolute value. Their runway sequence
shows how many of them aligned with both runways before landing, compared
to the whole dataset:

```python
second = np.abs(scores[:, 1])
selected_ids = [
    flight_id
    for flight_id, score in zip(flight_ids, second)
    if score > np.percentile(second, 98)
]
selected = finals[selected_ids]

sequences = finals.data.groupby("flight_id").sequence.first()
print(f"{len(selected_ids)} trajectories selected")
print(f"runway change, selected: {sequences[selected_ids].str.contains(',').mean():.0%}")
print(f"runway change, all: {sequences.str.contains(',').mean():.0%}")
```

<!-- output -->

```text
29 trajectories selected
runway change, selected: 97%
runway change, all: 17%
```

<!-- /output -->

```python
selected.data.groupby("flight_id").agg(
    final=("timestamp", "min"), runway=("runway", "first"), sequence=("sequence", "first")
).assign(final=lambda df: df.final.dt.strftime("%d %b %H:%M")).reset_index()
```

<!-- style {"rows": 30, "scroll": true} -->

<!-- output -->
<div class="dataframe scroll" markdown>

| flight_id        | final          | runway | sequence   |
| ---------------- | -------------- | ------ | ---------- |
| `AF100GN_210558` | `21 Feb 06:25` | `32R`  | `32L, 32R` |
| `AF100GN_280604` | `28 Feb 06:32` | `32R`  | `32L, 32R` |
| `AF102QS_060645` | `06 Feb 07:08` | `32R`  | `32L, 32R` |
| `AF108GP_090829` | `09 Feb 08:51` | `32R`  | `32L, 32R` |
| `AF120TC_191332` | `19 Feb 13:59` | `32R`  | `32L, 32R` |
| `AF124WC_261437` | `26 Feb 15:05` | `32R`  | `32L, 32R` |
| `AF128UU_091543` | `09 Feb 16:05` | `32R`  | `32L, 32R` |
| `AF132PE_201630` | `20 Feb 16:52` | `32R`  | `32L, 32R` |
| `AF146FZ_212025` | `21 Feb 20:51` | `32R`  | `32L, 32R` |
| `AF522VH_201445` | `20 Feb 15:12` | `32R`  | `32L, 32R` |
| `AF751RT_090944` | `09 Feb 10:07` | `32R`  | `32L, 32R` |
| `AF751RT_220940` | `22 Feb 10:05` | `32R`  | `32L, 32R` |
| `BEL4PG_031556`  | `03 Feb 16:24` | `32R`  | `32L, 32R` |
| `DLH73C_051013`  | `05 Feb 10:44` | `32R`  | `32L, 32R` |
| `EZY1726_261418` | `26 Feb 14:34` | `32R`  | `32L, 32R` |
| `EZY4019_240624` | `24 Feb 06:53` | `32R`  | `32L, 32R` |
| `EZY62FN_071144` | `07 Feb 12:17` | `32R`  | `32L, 32R` |
| `EZY694R_200857` | `20 Feb 09:23` | `32R`  | `32L, 32R` |
| `EZY74ZU_041029` | `04 Feb 10:55` | `32R`  | `32L, 32R` |
| `EZY74ZU_231030` | `23 Feb 11:01` | `32R`  | `32L, 32R` |
| `EZY74ZU_241002` | `24 Feb 10:26` | `32R`  | `32L, 32R` |
| `EZY915B_191418` | `19 Feb 14:44` | `32R`  | `32L, 32R` |
| `EZY94YZ_191435` | `19 Feb 14:51` | `32L`  | `32L`      |
| `FHPJL_051925`   | `05 Feb 19:50` | `32R`  | `32L, 32R` |
| `HOP12FV_090810` | `09 Feb 08:37` | `32R`  | `32L, 32R` |
| `HOP12FV_200802` | `20 Feb 08:27` | `32R`  | `32L, 32R` |
| `HOP15VJ_211638` | `21 Feb 17:07` | `32R`  | `32L, 32R` |
| `HOP48JC_031501` | `03 Feb 15:27` | `32R`  | `32L, 32R` |
| `RAM790T_221319` | `22 Feb 13:35` | `32R`  | `32L, 32R` |

</div>
<!-- /output -->

On a map, the whole trajectories of the 28 selected aircraft which change
runway (in grey) follow the approach to runway 32L, then move to runway 32R
in the last miles of their approach (in orange, from the moment they leave
the axis of runway 32L):

```python
from traffic.core import Traffic

changes = selected.query('sequence == "32L, 32R"')
ids = set(changes.flight_ids)
trajectories = Traffic.from_flights(
    flight.assign(flight_id=flight_id(flight))
    for flight in landing_toulouse_2017
    if flight_id(flight) in ids
)


def after_32L(flight):
    """The end of the approach, after leaving the axis of runway 32L."""
    return flight.after(flight.next('landing("LFBO")').stop)


m = trajectories.map_leaflet(airport="LFBO", zoom=10, center=(43.5, 1.5))
for flight in changes:
    segment = after_32L(flight)
    if segment is not None:  # the layer of the segment, with no label
        m.add(segment.leaflet(color="#f58518"))
m
```

<!-- style {"layers": [{"name": "LFBO"}, {"name": "selected trajectories", "color": "#79706e", "weight": 1, "opacity": 0.6}, {"name": "after leaving runway 32L", "weight": 2.5}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-19.json"></div>
<!-- /output -->

On these whole trajectories, [`method="runway_change"`](#runway-changes)
finds the 28 runway changes; on the last 8 NM only, it misses most of them.
The alignment with runway 32L starts further out, and what remains of it
within 8 NM often lasts less than the `min_duration` of one minute:

```python
import pandas as pd

for name, flights in [("whole trajectories", trajectories), ("last 8 NM", changes)]:
    found = [f for f in flights if f.has('landing("LFBO", method="runway_change")')]
    print(f"{name}: {len(found)} runway changes found out of {len(flights)}")

short = [
    f for f in changes
    if f.next('landing("LFBO", min_duration="1s")').duration < pd.Timedelta("1 min")
]
print(f"last 8 NM: {len(short)} alignments with runway 32L shorter than one minute")
```

<!-- output -->

```text
whole trajectories: 28 runway changes found out of 28
last 8 NM: 7 runway changes found out of 28
last 8 NM: 23 alignments with runway 32L shorter than one minute
```

<!-- /output -->

Such late manoeuvres are not unsafe in themselves, but a runway change on
short final leaves less time to stabilise the aircraft on the new runway
axis. The paper discusses how such statistics, computed on open Mode S
data, help quantify the occurrence of precursors of runway excursions.
