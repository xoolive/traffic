# Trajectory interpolation

A trajectory only contains values at the times messages were received. Yet we
often need values at other times:

- the position of an aircraft at a given time, for instance to compare it with
  another aircraft at the same time;
- values on every line, when positions, altitudes and speeds come from
  different messages;
- values on a regular time grid, after [resampling](resampling.md).

Interpolation estimates these values from the measured ones. The estimates can
be good or poor, depending on the time between the measurements and on how the
aircraft moved in between.

## Interpolation when resampling

`Flight.resample()` interpolates the missing values after placing the points on
a regular time grid. The `how` parameter controls how each column is filled:

```python
from traffic.data.samples import texas_longhorn

# the default: interpolate numbers, repeat the last value of other columns
texas_longhorn.resample("1s", how="interpolate")

# repeat the last known value in every column
texas_longhorn.resample("1s", how="ffill")

# choose per column; columns not listed are left with missing values
texas_longhorn.resample(
    "1s",
    how={
        "interpolate": ["latitude", "longitude", "altitude"],
        "ffill": ["callsign"],
    },
)

# leave all missing values
texas_longhorn.resample("1s", how=None)
```

Repeating the last value (`ffill`) suits values that change in steps, like the
squawk code or the selected altitude. Interpolation suits continuous values,
like the position or the altitude.

The interpolation is linear by default. Other methods of
[`pandas.DataFrame.interpolate()`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.interpolate.html)
can be passed with `interpolate_kw`:

```python
texas_longhorn.resample(
    "1s", interpolate_kw={"method": "polynomial", "order": 3}
)
```

Polynomial and spline methods give smoother curves, but may overshoot between
distant points: check the result before using them.

## Gaps in the data

Interpolation has no information about what happened during a gap: it draws a
straight line between the last point before the gap and the first point after.

In the following example, the middle 40% of the `elal747` flight is removed, as
if the aircraft had flown out of receiver coverage. During that time, the
aircraft drew the shape of a Boeing 747 in the sky. The resampled trajectory
crosses the gap in a straight line, and the drawing is lost.

<div class="vega-chart" data-src="../../assets/charts/interpolation-gap.json"></div>

Over a few seconds, a straight line is a good estimate. Over several minutes, it
may be very wrong, and nothing in the result tells the interpolated points from
the measured ones. Before resampling, split the trajectory where data is missing
for too long (see [splitting at gaps](iteration.md#splitting-at-gaps)), and
resample each part separately:

```python
from traffic.data.samples import elal747

for part in elal747.split("10 min"):
    resampled = part.resample("1s")
```

## Great circles

By default, latitudes and longitudes are interpolated independently, which
gives a straight line on a map in longitude and latitude. Aircraft fly closer to
great circles, the shortest path on the Earth. The difference is small over a
few minutes, but large across a long gap.

The `projection` parameter interpolates projected coordinates instead, then
computes back the latitudes and longitudes:

```python
elal747.resample("5 min", projection="lcc")
```

With `projection="lcc"`, a Lambert Conformal Conic projection is centred on the
trajectory, so that the interpolated path is close to the great circle. Any
other projection can be passed, from `pyproj` or `cartopy`.

The following example interpolates between two positions only, at Paris and New
York airports:

<div class="vega-chart" data-src="../../assets/charts/interpolation-great-circle.json"></div>

## Position at a given time

`Flight.at()` returns the point recorded at a given time, as a `Position`:

```python
texas_longhorn.at("2017-09-17 21:38:29")  # a recorded timestamp
texas_longhorn.at()  # the last recorded position
```

If nothing was recorded at that exact time, the method logs a warning and
returns `None`. Resample first to get a value at any second:

```python
texas_longhorn.resample("1s").at("2017-09-17 21:38:30")
```

`Flight.at_ratio()` returns the point at a fraction of the duration of the
flight: `at_ratio(0)` is the first point, `at_ratio(0.5)` the point recorded
at mid-flight, `at_ratio(1)` the last point. It is useful to place a label or a
marker on a trajectory in a plot.

## Interpolating after filtering

[Filters](filtering.md) remove wrong values and leave missing values in their
place. The `strategy` parameter of `Flight.filter()` decides how to fill them,
and interpolation is often a good choice:

```python
from traffic.data.samples import noisy_landing

noisy_landing.filter(
    strategy=lambda df: df.assign(**df.select_dtypes("number").interpolate())
)
```

The same limits apply: an interpolated value is only an estimate, and it is
less reliable when the gap is long.
