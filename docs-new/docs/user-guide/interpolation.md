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

<div class="leaflet-map" data-src="../../assets/maps/interpolation-gap.json"></div>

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
computes back the latitudes and longitudes. See
[following great circles](resampling.md#following-great-circles) for an example
on a flight across the Atlantic.

## Filling the values removed by a filter

[Filters](filtering.md) remove wrong values and leave missing values in their
place. The `strategy` parameter of `Flight.filter()` decides how to fill them.
By default, each missing value takes the next value, or the previous one at the
end of the flight (a backward fill followed by a forward fill). This creates
steps in the signal.

The strategy can be changed. `strategy=None` keeps the missing values, and
interpolation draws a straight line between the values on each side:

```python
from traffic.data.samples import noisy_landing


def interpolate(df):
    numbers = df.select_dtypes("number").astype("float64")
    return df.assign(**numbers.interpolate(limit_direction="both"))


noisy_landing.filter(strategy=interpolate)
```

See [filtering](filtering.md#filtering-a-flight) for an explanation of each
step.

A [Kalman smoother](filtering.md#kalman-filters) can replace both the filter and
the strategy. It down-weights the measurements too far from its prediction
([outliers](filtering.md#outliers)), so it needs no other filter first, and it
estimates every feature on every line from a motion model, including the lines
where a value is missing. Over a gap, the estimate follows the last speeds and
vertical rates instead of a straight line between two values.

Repeated positions should still be removed first. Resampling with `how=None`
does it: on OpenSky state vectors, the positions repeated on several lines
(the `last_position` column) are removed, and the missing values are left
for the smoother to estimate. The smoother works on positions in metres:

```python
from traffic.algorithms.filters.kalman import KalmanSmoother6D

projection = noisy_landing.projection()
smoothed = (
    noisy_landing.resample("1s", how=None)  # one line per second, no repeats
    .compute_xy(projection)
    .filter(KalmanSmoother6D(), strategy=None)
    .compute_latlon_from_xy(projection)  # the smoother only updates x and y
)
```

Do not interpolate before the smoother: it would take the straight lines drawn
by the interpolation for measurements.

On `noisy_landing` and `noisy_takeoff`, the smoother alone already ignores the
wrong altitudes. Removing the repeated positions brings the smoothed
trajectory closer to the actual position updates: within 50 m instead of 65 m
for 95% of them on `noisy_landing`.

The smoother also changes the values that were not removed: it smooths the
whole trajectory, where interpolation only fills the gaps.

In both cases, a filled value is only an estimate, and it is less reliable when
the gap is long.
