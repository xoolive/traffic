# Trajectory filtering

ADS-B trajectories are noisy. Positions, altitudes and velocities are broadcast
in different messages, at different rates, decoded independently and collected
by receivers of various quality: some values are wrong, some are missing, and
all of them carry measurement noise. Filtering detects the wrong values and
replaces them with plausible estimates before further analysis.

!!! quote "Reference"

    This page follows the paper that describes the filters of `traffic`:

    Xavier Olive, Jan Krummen, Benoit Figuet and Richard Alligier.
    **Filtering Techniques for ADS-B Trajectory Preprocessing.**
    _Journal of Open Aviation Science_, 2(2), 2025.
    [doi:10.59490/joas.2024.7882](https://doi.org/10.59490/joas.2024.7882)

    Please cite it if you use these filters in your research.

## Where the noise comes from

Before choosing a filter, it helps to know which kind of error to expect.

- **Wrong timestamps.** Mode S messages carry no time: receivers timestamp
  them at reception, with clocks of various quality. Data merged from many
  receivers may contain messages at the wrong time (see
  [trajectory cleaning](cleaning.md#positions-received-in-batches)).
- **Wrong altitudes.** The altitude is sent in several downlink formats
  (DF 4, DF 17, DF 20). Merged into state vectors, the altitudes from DF 4 and
  DF 20 replies are prone to erratic values.
- **Quantization.** Altitudes are encoded in steps of 25 ft (or 100 ft with
  Gillham code). A level flight may look noisy because the value hesitates
  between two steps.
- **Wrongly decoded Comm-B messages.** DF 20 and DF 21 replies do not say what
  they contain: BDS 5,0 (track and turn) and BDS 6,0 (heading and speed) are
  easily confused, which gives wrong airspeeds.
- **Noisy derived quantities.** The barometric altitude rate is a derivative
  of the static pressure, and amplifies its noise. The inertial vertical
  velocity, also sent in ADS-B, is much smoother.
- **Wrong positions.** On the ground, GNSS positions suffer from multipath;
  in the air, from jamming and spoofing (see
  [GNSS interference](gnss-interference.md)). Positions are also encoded in
  CPR format, from pairs of messages: decoding them with outdated messages
  gives positions far from the trajectory.
- **Post-processing.** OpenSky state vectors repeat the last known value of
  each field (see [trajectory cleaning](cleaning.md#repeated-positions)).
  Other providers deliver trajectories already filtered, which hides the
  original errors.

The altitude of `noisy_landing` shows several of these errors at once: values
above 25000 ft during a descent below 15000 ft, and spikes of a few hundred
feet all along. All values are multiples of 25 ft.

```python
from traffic.data.samples import noisy_landing

noisy_landing.data[["timestamp", "altitude"]]
```

<div class="vega-chart" data-src="../../assets/charts/filtering-landing-altitude.json"></div>

There are two families of filters. The first one detects wrong values and
removes them: rolling windows, derivative, clustering and consistency filters.
The second one, Kalman filters, combines all measurements with a model of the
motion of the aircraft.

## Filtering a flight

`Flight.filter()` takes either the name of a predefined filter or a filter
object:

```python
from cartes.crs import EuroPP
from traffic.algorithms.filters.kalman import KalmanSmoother6D

noisy_landing.filter()  # same as filter("default")
noisy_landing.filter("aggressive")
noisy_landing.compute_xy(EuroPP()).filter(KalmanSmoother6D())
```

<div class="filter-table" markdown>

| Filter                                      | How it works                                                                                        |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `"default"` (`FilterAboveSigmaMedian`)      | removes values far from a rolling median<br>**Best for** a quick clean-up of each feature           |
| `"aggressive"`                              | median, derivative and clustering filters<br>**Best for** groups of wrong values                    |
| `FilterConsistency`                         | keeps the longest sequence of consistent points<br>**Best for** many wrong values                   |
| `KalmanFilter6D`, `KalmanSmoother6D`, `EKF` | a motion model combines all the features<br>**Best for** consistent positions, speeds and altitudes |

</div>

The first filters process each feature on its own and remove the values they
consider wrong. The removed values become NaN and are then filled by the
`strategy` parameter of `Flight.filter()`, by default a backward fill followed
by a forward fill. Filling with the previous value creates steps;
interpolation is often a better choice:

```python
def interpolate(df):
    numbers = df.select_dtypes("number").astype("float64")
    return df.assign(**numbers.interpolate(limit_direction="both"))


noisy_landing.filter(strategy=interpolate)
```

The strategy is a function: it receives the table of the trajectory after
filtering, and returns it with the missing values filled.

- `select_dtypes("number")` keeps the numerical columns: altitude, speeds,
  positions, etc. Text (the callsign), booleans and timestamps cannot be
  interpolated.
- `astype("float64")` converts these columns to NumPy floats. On the
  pyarrow-backed columns used by traffic, pandas only fills the first missing
  value of each run: `[1, NA, NA, 4]` becomes `[1, 2, NA, 4]`.
- `interpolate()` draws a straight line between the values on each side of the
  missing values. It counts lines, not seconds: the result is right when the
  lines are regularly spaced in time.
- `limit_direction="both"` also fills the missing values at the start and at the
  end, with the first or the last value.
- `df.assign(**numbers)` puts the columns back in the table. `**` passes each
  column as a keyword argument, as in `df.assign(altitude=..., track=...)`.
  The other columns are left as they are.

Use `strategy=None` to keep the NaN values.

Filters are composed with the `|` operator: each filter is applied to the
output of the previous one, and the strategy is applied once at the end.

## Rolling windows

A rolling window filter moves a window (the kernel) along the signal, and
replaces each value with the mean or the median of the values in the window.
Both smooth the noise. The median is robust to large outliers, while the mean
is pulled towards them: around 17:57, a single wrong value lifts the moving
mean over the whole window. The size of the kernel is the main parameter:
larger kernels smooth more.

```python
from traffic.algorithms.filters import FilterMean, FilterMedian

noisy_landing.filter(FilterMean(altitude=11))
noisy_landing.filter(FilterMedian(altitude=11))
```

<div class="vega-chart" data-src="../../assets/charts/filtering-rolling.json"></div>

### The default filter

The default filter, `FilterAboveSigmaMedian`, does not replace values with an
average. It applies a median filter, compares each value with the median, and
removes the values whose squared difference exceeds the typical spread
computed on a sliding window. The values it keeps are untouched.

Default kernel sizes are provided for the most common features (altitude,
track, groundspeed, vertical rate, airspeeds, etc.). Other values may be passed
as keyword arguments, for one kernel or for a cascade of kernels:

```python
# this cascade of filters appears to work well on altitude
noisy_landing.filter(altitude=17).filter(altitude=53)

# this is equivalent to the default value
noisy_landing.filter(altitude=(17, 53))
```

<div class="vega-chart" data-src="../../assets/charts/filtering-default.json"></div>

## Derivative filter

A median filter only removes a group of consecutive wrong values if the group
is shorter than half the kernel. In the following example, 20000 ft are
added to a group of 4 and a group of 10 consecutive altitudes of a clean
flight. With a kernel of 11, the median removes the first group, but follows
the second one.

`FilterDerivative` computes the absolute first and second derivatives of each
feature: for the altitude, the vertical speed and the vertical acceleration.
Points where one of them exceeds a threshold are wrong, and so are all the
points between two wrong points closer than the kernel (in seconds). Since the
thresholds are physical quantities, they are easy to set: no aircraft climbs
at 200 ft per second.

```python
from traffic.algorithms.filters.aggressive import FilterDerivative

# default values for the altitude
FilterDerivative(altitude=dict(first=200, second=150, kernel=10))
```

<div class="vega-chart" data-src="../../assets/charts/filtering-derivative.json"></div>

The derivative filter removes both groups, together with a few correct points
just after each group, where the second derivative is still large.

## Clustering filter

When the wrong values are at the beginning or at the end of the trajectory,
there is only one jump in the derivatives, and the derivative filter keeps
them. Here, 20000 ft are added to the first 15 altitudes.

`FilterClustering` cuts the signal where two consecutive points are far apart,
in time (`time_threshold`, 60 s by default) or in value (`value_threshold`),
and removes the clusters with at most `group_size` points:

```python
from traffic.algorithms.filters.aggressive import FilterClustering

# default values for the altitude
FilterClustering(altitude=dict(group_size=15, value_threshold=500))
```

<div class="vega-chart" data-src="../../assets/charts/filtering-clustering.json"></div>

The derivative filter (top) keeps the 15 wrong values, and removes the correct
points just after the jump instead. The clustering filter (bottom) removes the
whole group.

### The aggressive filter

`"aggressive"` chains the rolling median, the derivative and the clustering
filters:

```python
from traffic.algorithms.filters import FilterMedian
from traffic.algorithms.filters.aggressive import (
    FilterClustering,
    FilterDerivative,
)

aggressive = FilterMedian() | FilterDerivative() | FilterClustering()
noisy_landing.filter(aggressive)  # same as filter("aggressive")
```

<div class="vega-chart" data-src="../../assets/charts/filtering-aggressive.json"></div>

## Consistency filter

The previous filters look at one feature at a time. Two features may each look
plausible but contradict each other: an altitude that drops while the vertical
rate is positive.

`FilterConsistency` checks pairs of points. Between times $t_i$ and $t_j$, the
change of a value $v$ must match its derivative:

$$
\left| v_j - v_i - \frac{t_j - t_i}{2} \left( \dot v_i + \dot v_j \right) \right|
\leq \varepsilon \, (t_j - t_i)
$$

The altitude is checked against the vertical rate, and the positions against
the groundspeed and the track. When two points are inconsistent, one of them
is wrong, but which one? Starting from the first point and moving forward
fails if the first point is wrong. Instead, the filter builds a graph: each
point is a node, with an edge from $i$ to $j$ ($t_i < t_j$) when they are
consistent. Every path in this graph is a consistent sequence of points, and
the filter keeps the longest one. It removes as few points as possible.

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

### How it works

The state of the aircraft is its position in metres and its velocity:
$X = [x, y, z, \dot x, \dot y, \dot z]$. Between two measurements, separated
by $\Delta t$, the model assumes a constant velocity: $x_{k+1} = x_k + \dot x_k
\Delta t$. The aircraft may still accelerate: the process noise $Q$ describes
how much, from the standard deviation of the accelerations.

At each measurement, the filter predicts the state, compares the prediction
with the measurement, and corrects the state. The correction weighs the
uncertainty of the prediction against the uncertainty of the measurement
(the measurement noise $R$). Latitude, longitude, groundspeed, track, altitude
and vertical rate are all measurements of this state, so each one improves the
estimate of the others.

`KalmanFilter6D` only uses past measurements, so it can run on a live feed, but
it lags behind the aircraft in turns and accelerations. The smoothers add a
backward pass (Rauch-Tung-Striebel): each point is estimated from all
measurements, before and after. Prefer them for analysis.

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

The `latitude` and `longitude` columns are not changed: a map of the filtered
flight still shows the measured positions. Compute them again from `x` and
`y`, with the same projection:

```python
filtered = filtered.compute_latlon_from_xy(EuroPP())
```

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

### Positions in metres

The motion model needs positions in metres, so the latitude and longitude are
first projected on a plane with `compute_xy()`. On this plane, the velocity
is obtained from the groundspeed and the track: $\dot x = v \sin(\text{track})$
and $\dot y = v \cos(\text{track})$.

There is a catch: the track angle is measured from true north (the direction
of the North Pole), while the $y$ axis of the projection points to the north of
the grid. The two only coincide on the central meridian of the projection.
Elsewhere, they differ by an angle called the grid convergence. Over France,
it is about 1° with Lambert 93, and about 5° with `EuroPP`. Left as is, a 5°
difference at 450 kts gives a velocity 20 m/s off, sideways.

You do not need to do anything about it: the filters estimate this angle at
each point, from the latitude, longitude, x and y columns, and rotate the
velocities accordingly. The chart shows, for a flight over France in `EuroPP`,
the angle between the motion of the projected positions and the ADS-B track
(points), and the angle estimated by the filters (line).

<div class="vega-chart" data-src="../../assets/charts/filtering-convergence.json"></div>

Projections also distort distances: one kilometre on the ground is a little
more or a little less than one kilometre on the plane, depending on where you
are. This is not corrected. `EuroPP` is fine over Central Europe, but around
Porto, distances on the plane are 2.5% too long: the projected positions then
move faster than the groundspeed says. With no argument, `compute_xy()` uses a
projection centred on the flight, where distances are almost exact; this is
the safest choice for long flights (see
[below](#positions-received-in-batches)).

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

## Filtering the noisy samples

The [cleaning](cleaning.md) page shows two samples with wrong data. Filters do
not replace cleaning: remove first the data you know is wrong, then filter.

### Wrong altitudes on the ground

Applied to `noisy_takeoff` as it comes, before any cleaning:

```python
from traffic.data.samples import noisy_takeoff

flight = noisy_takeoff.compute_xy()
```

During the taxi (shaded), most decoded altitudes are about 36000 ft, and the
others are missing:

- `"default"` and `"aggressive"` keep them: the wrong values are the majority
  in their windows, so they look normal; the strategy then fills the missing
  values with them;
- `FilterConsistency()` and `KalmanSmoother6D()` remove them: they do not
  match the vertical rate.

<div class="vega-chart" data-src="../../assets/charts/filtering-noisy-takeoff-altitude.json"></div>

Cleaning first solves the problem for all filters: after keeping one line per
received position, as on the [cleaning](cleaning.md#cleaning) page, no altitude
above 30000 ft is left during the taxi.

```python
cleaned = noisy_takeoff.drop_duplicates("last_position").assign(
    timestamp=lambda df: df.last_position
)
```

The groundspeed is missing during the taxi (see
[cleaning](cleaning.md#groundspeed)). The default `strategy` fills all missing
values, not only those removed by the filter: `"default"`, `"aggressive"` and
`FilterConsistency()` give the whole taxi the first groundspeed in the air,
157 kts. The Kalman smoother estimates the speed from the positions instead,
around 15 kts, with a few peaks.

<div class="vega-chart" data-src="../../assets/charts/filtering-noisy-takeoff-groundspeed.json"></div>

Pass `strategy=None` when a filter is followed by another one. For example,
after `flight.filter(FilterPosition())` (see [cleaning](cleaning.md#removing-wrong-positions)) with the default strategy, a Kalman
smoother trusts the filled groundspeed of 157 kts during the taxi, and ends up
18 km away from the airport.

### Positions received in batches

In `noisy_time_issue`, the same position is repeated over several lines
(see [cleaning](cleaning.md#positions-received-in-batches)). The Kalman
smoother takes these repeated positions as measurements: the aircraft seems to
stop, then to jump forward. Remove them first:

```python
from traffic.data.samples import noisy_time_issue

flight = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
```

After landing in Zurich, the groundspeed stays at 102 kts, the track and the
vertical rate do not change anymore: like on the ground at takeoff, the
velocity is not updated, and the last values are repeated. Remove them as
well, from their last change:

```python
last = flight.data.timestamp[flight.data.groundspeed.diff() != 0].max()
flight = flight.assign(
    groundspeed=lambda df: df.groundspeed.where(df.timestamp < last),
    track=lambda df: df.track.where(df.timestamp < last),
    vertical_rate=lambda df: df.vertical_rate.where(df.timestamp < last),
)
```

The flight goes from Porto to Zurich: project it with a projection centred on
the flight (see [Positions in metres](#positions-in-metres)), then compute the
latitude and longitude again:

```python
projection = flight.projection()  # the default of compute_xy()
smoothed = (
    flight.compute_xy(projection)
    .filter(KalmanSmoother6D())
    .compute_latlon_from_xy(projection)
)
```

The chart shows how far the smoothed positions are from the measured ones
(the maximum over 30 seconds):

- with `EuroPP`, the smoothed positions are up to 5 km behind over Spain and
  France, where distances on the plane are too long;
- with the centred projection, they stay within a few hundred metres, except
  after landing, where the smoother follows the repeated groundspeed;
- once the repeated velocity is removed, they stay within 340 m.

<div class="vega-chart" data-src="../../assets/charts/filtering-noisy-time-issue.json"></div>

On the map, compare the measured positions (blue, one point per
position) with the smoothed trajectory in the centred projection (solid line)
and in `EuroPP` (dashed line). Over northern Spain, the dashed line is several kilometres
behind the measured positions. Each trajectory can be hidden from the control
at the bottom right.

<div class="leaflet-map" data-src="../../assets/maps/filtering-noisy-time-issue.json"></div>

On the ground in Zurich, the velocity is removed, and the smoother only follows
the positions. With 30 positions in 93 seconds, and no position at all for 16
seconds, it cuts the corner where the aircraft leaves the runway: half of its
positions are more than 15 m away from the centrelines. `KalmanTaxiway` adds a
constraint to the filter: the position must lie on a runway or a taxiway of the
airport, as described in [OpenStreetMap](https://www.openstreetmap.org/).
Apply it to the ground part only, from the last change of the velocity:

```python
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway

ground = flight.after(last, strict=False)
local = ground.projection()  # centred on Zurich
snapped = (
    ground.resample("1s", how=None)  # one line per second, as expected
    .compute_xy(local)
    .filter(KalmanTaxiway(airport="LSZH", projection=local), strategy=None)
    .compute_latlon_from_xy(local)
)
```

The constrained positions stay within 4 m of the centrelines, and within 4 m
of the measured positions for half of them (36 m for the smoother). The
constraint does not know the path taken during the gap: near Dock E, it follows
the closest taxiway, which is not the one of the next measured positions.

<div class="leaflet-map" data-src="../../assets/maps/filtering-noisy-time-issue-zurich.json"></div>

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

<!--
Charts on this page are generated by docs-new/tools/generate_filtering_charts.py:

    uv run --no-sync docs-new/tools/generate_filtering_charts.py
-->
