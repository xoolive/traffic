# Trajectory simplification

ADS-B trajectories are often more detailed than needed. A receiver may record a
position every second, even when the aircraft flies a straight line for
minutes, or stays parked at the gate. All these points take memory, slow down
plots and geometric operations (intersections with airspaces, distances), and
carry no extra information about the shape of the trajectory.

Simplification removes the points that do not change the shape of the
trajectory. It keeps the points where the trajectory turns, and drops those
along straight lines.

The examples on this page use `texas_longhorn`, a sightseeing flight with 951
points:

```python
from traffic.data.samples import texas_longhorn
```

## The Douglas-Peucker algorithm

`Flight.simplify()` applies the
[Ramer-Douglas-Peucker](https://bost.ocks.org/mike/simplify/) algorithm. It
starts with a straight line between the first and the last points, then finds
the point furthest from this line:

- if this point is closer than a `tolerance`, all intermediate points are
  dropped;
- otherwise, the point is kept and the algorithm starts again on both sides.

The tolerance is a distance in meters. The larger it is, the fewer points are
kept:

```python
texas_longhorn.simplify(1e3)  # 1 km tolerance: 51 points
texas_longhorn.simplify(1e4)  # 10 km tolerance: 10 points
```

<div class="leaflet-map" data-src="../../assets/maps/simplification-map.json"></div>

With a 1 km tolerance, the shape of the trajectory is still recognisable with
only 5% of the points. With a 10 km tolerance, only the main turns remain.

Distances are computed on a conformal projection centred on the trajectory. If
the flight already has `x` and `y` columns (after `Flight.compute_xy()`), these
coordinates are used instead.

Lines without a position, frequent in data decoded from raw messages where
positions and velocities come on separate lines, are dropped. In 3D, lines
without an altitude are dropped as well.

## Taking the altitude into account

The algorithm only looks at the ground track by default. Along a straight line,
it may drop the points where the aircraft climbs or descends, and the altitude
profile is then lost.

Pass the name of the altitude column to run the algorithm in three dimensions:

```python
texas_longhorn.simplify(1e4, altitude="altitude", z_factor=30.48)
```

The `z_factor` sets the weight of the altitude compared with the horizontal
distance. The altitude, in feet, is multiplied by this factor before being
compared with the tolerance in meters:

- with the default value, 3.048, a 100 ft altitude change weighs as much as a
  300 m lateral deviation;
- with 30.48, it weighs as much as a 3 km lateral deviation.

<div class="vega-chart" data-src="../../assets/charts/simplification-altitude.json"></div>

In the first chart, the 2D simplification keeps 10 points and misses most of
the altitude changes. In the second one, the 3D simplification keeps 17 points
and follows the altitude profile much better. With the default `z_factor`, the
altitude of this flight (at most 2800 ft, so about 8.5 km once multiplied by
3.048) weighs less than the 10 km tolerance, and the 3D simplification keeps
10 points, like the 2D one.

## A tolerance per altitude band

A single tolerance is a compromise: 500 m is plenty in cruise, where the
trajectory is seen on a map of a whole country, but too coarse for an approach
or a holding pattern, seen on a map of an airport. The tolerance can change
along the flight: cut the flight where its altitude band changes, simplify each
part with its own tolerance, then put the parts back together.

```python
import numpy as np
import pandas as pd
from traffic.core import Flight


def simplify_by_altitude(
    flight: Flight, tolerances: tuple[float, ...] = (50, 150, 500)
) -> Flight:
    """One tolerance below FL100, between FL100 and FL250, above FL250."""
    data = flight.data.dropna(subset=["altitude"]).reset_index(drop=True)
    band = np.digitize(data.altitude, [10_000, 25_000])  # 0, 1 or 2
    start = np.flatnonzero(np.diff(band, prepend=-1))  # first point of each part
    stop = np.r_[start[1:], len(data)]
    parts = [
        # each part starts at the last point of the previous one
        Flight(data.iloc[max(a - 1, 0) : b]).simplify(tolerances[band[a]]).data
        for a, b in zip(start, stop)
    ]
    return Flight(pd.concat(parts).drop_duplicates("timestamp"))
```

`np.digitize(values, bins)` gives, for each value, the number of bin edges it
is greater than or equal to: here 0 below 10000 ft, 1 from 10000 to 25000 ft,
and 2 from 25000 ft. This number is used as an index in `tolerances`.

```pycon
>>> np.digitize([3_000, 10_000, 18_000, 36_000], [10_000, 25_000])
array([0, 1, 1, 2])
```

`np.diff(band, prepend=-1)` is not zero where the band changes (and on the
first point), so `start` lists the first point of each part.

The example is an Amsterdam to Manchester flight on 15 July 2026, from OpenSky
state vectors resampled to one point per second (4357 points). Before
landing, it flies two loops of a [holding pattern](holding-patterns.md)
between 8000 and 10000 ft. With a 500 m tolerance everywhere, 50 points are
kept and the loops become polygons. With 50, 150 and 500 m per band, 133
points are kept: nearly all of them below FL100, where the loops keep their
shape.

<div class="leaflet-map" data-src="../../assets/maps/simplification-bands.json"></div>

On a whole day of traffic, the gain adds up: over Europe, on 15 July 2026
between 12:00 and 14:00 UTC, these tolerances kept 318,586 points out of
29,184,940 (1.1%), for 9222 flights. Most of the points kept were below FL100.

## When not to simplify

The simplified trajectory keeps the original points, at their original
timestamps, but the time between two points becomes irregular: a few seconds in
turns, several minutes along straight lines. Other features, like the speed or
the vertical rate, are not considered at all.

- Detect [holding patterns](holding-patterns.md), [go-arounds](go-around.md)
  or other manoeuvres before simplifying: most methods expect regular time
  series, and loops lose their shape.
- To draw a trajectory or compute its intersection with an airspace, simplify.
- To compare trajectories with each other, or to feed them to a model expecting
  regular time series, [resample](resampling.md) instead.
