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

<div class="vega-chart" data-src="../../assets/charts/simplification-map.json"></div>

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

## When not to simplify

The simplified trajectory keeps the original points, at their original
timestamps, but the time between two points becomes irregular: a few seconds in
turns, several minutes along straight lines. Other features, like the speed or
the vertical rate, are not considered at all.

- To draw a trajectory or compute its intersection with an airspace, simplify.
- To compare trajectories with each other, or to feed them to a model expecting
  regular time series, [resample](resampling.md) instead.

## Many trajectories

`Traffic.simplify()` applies the same simplification to every flight. Like other
methods on collections, it is evaluated lazily:

```python
from traffic.data.samples import quickstart

quickstart.simplify(1e3).eval()
```
