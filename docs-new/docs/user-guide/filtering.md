# Trajectory filtering

ADS-B trajectories are noisy. Positions, altitudes and velocities are broadcast
in different messages, at different rates, and are decoded independently: some
values are wrong (decoding errors, glitches in the source), some are missing,
and all of them carry measurement noise. Filtering replaces these values with
plausible estimates before further analysis.

## Filtering a flight

`Flight.filter()` takes either the name of a predefined filter or a filter
object:

```python
from cartes.crs import EuroPP
from traffic.algorithms.filters.kalman import KalmanSmoother6D
from traffic.data.samples import noisy_landing

noisy_landing.filter()  # same as filter("default")
noisy_landing.filter("aggressive")
noisy_landing.compute_xy(EuroPP()).filter(KalmanSmoother6D())
```

Each filter below is illustrated on `noisy_landing`, together with the raw
data.

| Filter                                      | How it works                                         | Best for                                    |
| ------------------------------------------- | ---------------------------------------------------- | ------------------------------------------- |
| `"default"` (`FilterAboveSigmaMedian`)      | removes values far from a rolling median             | a quick clean-up of each feature on its own |
| `"aggressive"`                              | median, derivative and clustering filters, then mean | smooth curves                               |
| `FilterConsistency`                         | keeps the longest sequence of consistent points      | trajectories with many wrong values         |
| `KalmanFilter6D`, `KalmanSmoother6D`, `EKF` | a motion model combines all the features             | consistent positions, speeds and altitudes  |

The statistical filters (the first three) process each feature on its own and
remove the values they consider wrong. The removed values become NaN and are
then filled by the `strategy` parameter of `Flight.filter()`, by default a
backward fill followed by a forward fill. Filling with the previous value
creates steps, visible on the altitude with the default filter; interpolation is often a
better choice:

```python
noisy_landing.filter(
    strategy=lambda df: df.assign(**df.select_dtypes("number").interpolate())
)
```

Use `strategy=None` to keep the NaN values.

The Kalman filters estimate every feature at every point from a motion model,
so they leave no gap to fill. Since positions and velocities are estimated
together, the speed, the track and the positions remain consistent with each
other.

## Statistical filters

### Default filter

`FilterAboveSigmaMedian` applies a median filter to each feature, then computes
how far each value is from the median compared with the typical spread on a
sliding window. Values that are too far are removed.

Default kernel sizes are provided for the most common features (altitude,
track, groundspeed, vertical rate, airspeeds, etc.). Other values may be passed
as keyword arguments, for one kernel or for a cascade of kernels:

```python
# this cascade of filters appears to work well on altitude
flight.filter(altitude=17).filter(altitude=53)

# this is equivalent to the default value
flight.filter(altitude=(17, 53))
```

<div class="vega-chart" data-src="../../assets/charts/filtering-default.json"></div>

### Aggressive filter

`"aggressive"` is a composition of four filters:

```python
from traffic.algorithms.filters import FilterMean, FilterMedian
from traffic.algorithms.filters.aggressive import (
    FilterClustering,
    FilterDerivative,
)

aggressive = (
    FilterMedian() | FilterDerivative() | FilterClustering() | FilterMean()
)
noisy_landing.filter(aggressive)
```

- `FilterMedian` and `FilterMean` are rolling median and mean filters.
- `FilterDerivative` removes points where the first or second derivative of a
  feature exceeds a threshold.
- `FilterClustering` groups points close in time and value, and removes small
  groups.

The `|` operator composes any filters deriving from `FilterBase`: each filter is
applied to the output of the previous one.

<div class="vega-chart" data-src="../../assets/charts/filtering-aggressive.json"></div>

### Consistency filter

`FilterConsistency` checks pairs of nearby points against each other: the
altitude change must match the vertical rate, the distance must match the
groundspeed and the direction must match the track. It keeps the longest
sequence of points consistent with each other. It suits trajectories with many
wrong values, where a median is not robust enough.

```python
from traffic.algorithms.filters.consistency import FilterConsistency

noisy_landing.filter(FilterConsistency())
```

<div class="vega-chart" data-src="../../assets/charts/filtering-consistency.json"></div>

## Kalman filters

A Kalman filter combines all measurements with a motion model: each estimated
point is consistent with the measurements around it and with the way an
aircraft can move. `traffic` provides three of them:

```python
from traffic.algorithms.filters.ekf import EKF
from traffic.algorithms.filters.kalman import KalmanFilter6D, KalmanSmoother6D
```

| Filter             | State                                             | Uses future points |
| ------------------ | ------------------------------------------------- | ------------------ |
| `KalmanFilter6D`   | x, y, altitude and their derivatives              | no                 |
| `KalmanSmoother6D` | x, y, altitude and their derivatives              | yes                |
| `EKF`              | x, y, altitude, track angle, speed, vertical rate | yes, by default    |

`KalmanFilter6D` only uses past measurements, so it can run on a live feed, but
it lags behind the aircraft in turns and accelerations. The smoothers estimate
each point from all measurements, before and after. Prefer them for analysis.

### Usage

The filters work on projected coordinates, so compute x and y first. Any
conformal projection is suitable; the example uses `EuroPP`.

```python
from cartes.crs import EuroPP
from traffic.data.samples import noisy_landing

flight = noisy_landing.compute_xy(EuroPP())
filtered = flight.filter(KalmanSmoother6D())
```

The filters need the `x`, `y`, `altitude`, `groundspeed`, `track` and
`vertical_rate` columns. They return the same flight with these columns
replaced by their estimates.

The time step between two points follows the timestamps, so the trajectory does
not need to be resampled. Missing values are not used. A flight decoded from raw
messages can therefore be filtered directly, with positions and velocities on
separate lines.

With `KalmanFilter6D`, the estimates lag a little behind the measurements in
the turns:

<div class="vega-chart" data-src="../../assets/charts/filtering-kalman.json"></div>

With `KalmanSmoother6D`, the estimates follow the speed changes and the turns,
and isolated wrong measurements are ignored:

<div class="vega-chart" data-src="../../assets/charts/filtering-smoother.json"></div>

### Outliers

Each measurement is compared with the prediction of the filter. When the
difference exceeds `reject_sigma` standard deviations (3 by default), the
measurement is down-weighted rather than ignored. One outlier has little effect.
A lasting change, for instance after a gap in the data, still brings the filter
back to the measurements after a few points.

The comparison is made per group of measurements: horizontal position,
altitude, horizontal velocity and vertical rate. A wrong altitude does not
affect the horizontal position.

In the following figure, 5,000 ft are added to 30 random altitude
measurements. The filters ignore them.

<div class="vega-chart" data-src="../../assets/charts/filtering-outliers.json"></div>

Scroll to zoom on the chart, and drag to move along the time axis.

### Parameters

The filters have two kinds of parameters.

`acceleration_std` describes how the aircraft may move. Larger values follow
manoeuvres more closely, smaller values give smoother trajectories.

- For the 6D filters, it holds the standard deviations of the accelerations along
  the track, across the track and vertically, in m/s². The default is
  `(0.5, 3.0, 0.5)`: aircraft turn more often than they change speed.
- `EKF` uses `turn_rate_std` (in °/s) and an `acceleration_std` along the track
  and vertically.

`measurement_std` describes the noise on the measurements. It is estimated on
each trajectory by default: every feature is fitted locally by a quadratic
function of time, and the noise is the spread of the residuals. Give explicit
values when you know the quality of the source:

```python
KalmanSmoother6D(measurement_std=(15, 8, 1.5, 0.5))
```

These are the standard deviations on the horizontal position (m), the altitude
(m), the horizontal velocity (m/s) and the vertical rate (m/s).

### Projections and north

The ADS-B track angle is measured from true north. Projected coordinates follow
the north of the projection grid, which differs by an angle called grid (or
meridian) convergence. This angle depends on the projection and on the
position. Over France, it is about 1° in Lambert 93 but about 5° in `EuroPP`.
Left uncorrected, a 5° difference at 450 kts is a velocity error of 20 m/s.

The filters estimate this angle from the latitude, longitude, x and y columns,
so no projection needs to be given. The velocities are rotated before
filtering, and the estimated track is rotated back to true north.

<div class="vega-chart" data-src="../../assets/charts/filtering-convergence.json"></div>

The `positions` points are the angle between the motion of the projected
positions and the ADS-B track. They stay close to the `estimated` convergence
along the flight. The gaps are in
turns, where differences of positions lag behind the track.

### Building blocks

The three filters share the functions of
`traffic.algorithms.filters.kalman_core`:

- `kalman_filter()` runs the forward pass with real time steps, missing
  values, the outlier down-weighting and optional constraints;
- `rts_smoother()` runs the backward Rauch-Tung-Striebel pass;
- `measurement_noise()` estimates the measurement noise;
- `ConstantVelocity` is the motion model of the 6D filters.

A new filter only needs a model with a `measurement_matrix`, a
`transition(x, dt)` method returning the predicted state and its Jacobian, and a
`process_noise(x, dt)` method.

The constraints are pseudo-measurements: a function receives the index of the
measurement and the predicted state, and returns linear measurements
`(H, z, R)` that the state must satisfy, or `None`. They are meant to
keep surface trajectories on the taxiways.

## Writing your own filter

Any object with an `apply()` method taking and returning a `pandas.DataFrame`
can be passed to `Flight.filter()`. Derive from `FilterBase` to compose it with
other filters using `|`:

```python
import pandas as pd
from traffic.algorithms.filters import FilterBase


class ClipVerticalRate(FilterBase):
    def apply(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.assign(vertical_rate=data.vertical_rate.clip(-6000, 6000))


noisy_landing.filter(ClipVerticalRate() | FilterMean())
```

## Charts

The charts on this page are generated by
`docs-new/tools/generate_filtering_charts.py`:

```bash
uv run --no-sync docs-new/tools/generate_filtering_charts.py
```
