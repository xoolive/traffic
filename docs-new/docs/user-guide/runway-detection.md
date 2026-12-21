# Runway detection

Which runway does an aircraft land on, or take off from? ADS-B trajectories
do not tell it directly, but the geometry does: on final approach, aircraft
fly along the extended centreline of the runway; at take-off, they
accelerate along the runway.

!!! quote "Reference"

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

```python
first, second = flight.landing("LFPG")
m = flight.map_leaflet(airport="LFPG", zoom=12, center=(48.99, 2.42))
m.add(first, color="#f58518")
m.add(second, color="#54a24b")
m
```

<!-- style {"layers": [{"name": "LFPG"}, {"name": "AFR17YC"}, {"name": "08R"}, {"name": "08L"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-4.json"></div>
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
m = flight.map_leaflet(airport="LSZH", zoom=14, center=(47.478, 8.532))
m.add(first, color="#f58518")
m.add(second, color="#54a24b")
m
```

<!-- style {"layers": [{"name": "LSZH"}, {"name": "AFR67FP"}, {"name": "14"}, {"name": "16"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/runway-detection-6.json"></div>
<!-- /output -->

Such manoeuvres are rare: among the 19,480 landings at Zurich in the
`landing_zurich_2019` dataset (October and November 2019), this is the only
one aligned with runway 14 and landing on runway 16.

## Take-off runway

[`Flight.takeoff()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.takeoff)
yields the segments of a trajectory taking off from a runway of an airport.
Two methods are available:

- `method="polygon_based"` (the default,
  [`PolygonBasedRunwayDetection`](../reference/api/traffic.algorithms.navigation.md)):
  the segment which crosses the most a trapeze drawn from the runway
  threshold. It works best when few positions are received on the ground;
- `method="track_based"`
  ([`TrackBasedRunwayDetection`](../reference/api/traffic.algorithms.navigation.md)):
  a strong acceleration along the direction of a runway. It works best with
  many positions on the ground, with fewer wrong runways.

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
