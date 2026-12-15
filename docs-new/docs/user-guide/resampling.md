# Trajectory resampling

ADS-B data is not sampled regularly. Each feature arrives in its own messages,
at its own rate, and some messages are lost. The time between two points of a
trajectory may be half a second or several minutes, and on each line some
features may be missing.

Many analyses need regular data instead:

- comparing two trajectories point by point, at the same timestamps;
- computing statistics that should not depend on how many messages were
  received in a given phase of flight;
- reducing the size of a dataset by keeping one point every minute;
- feeding trajectories to a model that expects vectors of the same length.

Resampling builds a new trajectory with points at regular times, and estimates
the values of every feature at these times.

The examples on this page use `texas_longhorn`, a sightseeing flight with
points recorded every 6 to 9 seconds, and a gap of more than 8 minutes:

```python
from traffic.data.samples import texas_longhorn
```

## Resampling at a given frequency

`Flight.resample()` takes a frequency, written as a
[pandas offset alias](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases):

```python
texas_longhorn.resample("1s")  # the default
texas_longhorn.resample("1 min")
texas_longhorn.resample("5 min")
```

Resampling happens in two steps:

1. The time axis is cut into regular intervals (here 1 second, 1 minute or 5
   minutes). Each interval takes the first value recorded within it, or no value
   if nothing was recorded. The new point is timestamped at the start of the
   interval: with 5 minutes, a value recorded at 21:38 is placed at 21:35.
2. The missing values are then filled. Numerical features are interpolated
   linearly; other features, like the callsign, take the last known value.

Track and heading angles are unwrapped before the interpolation, so that the
interpolation between 359° and 1° goes through 0°, not through 180°.

<div class="vega-chart" data-src="../../assets/charts/resampling-altitude.json"></div>

At 1 minute, the altitude profile is preserved. At 5 minutes, only the general
trend remains: the variations shorter than 5 minutes are lost.

Resampling and [simplification](simplification.md) solve different problems:

- simplification keeps the shape of the trajectory, with irregular times;
- resampling keeps regular times, but cuts corners when the frequency is low.

!!! note "Downsampling and upsampling"

    Resampling at a lower frequency than the data (downsampling) keeps one
    measured value per interval. Resampling at a higher frequency (upsampling)
    creates new values between the measurements: these values are estimates, not
    measurements. See [trajectory interpolation](interpolation.md) for how they
    are computed and how to control them.

## Resampling to a number of points

Machine learning models often expect each trajectory as a vector of fixed
length. Pass an integer to get that many points, evenly spaced in time between
the first and the last timestamp:

```python
texas_longhorn.resample(50)  # 50 points, whatever the duration
```

With an integer, values are not interpolated: each new point takes the values of
the nearest recorded point in time.

In the following example, final approaches to Paris-Orly airport are resampled
to 30 points each. The x-axis is the distance to the runway threshold: all
points are evenly spaced in time, but not in distance, because the aircraft fly
at different speeds.

```python
from traffic.data.samples import quickstart

landing_lfpo = (
    quickstart.assign_id()
    .next("aligned_on_ils('LFPO')")
    .cumulative_distance(reverse=True)
    .query("cumdist < 10")
    .resample(30)
    .eval()
)
```

<div class="vega-chart" data-src="../../assets/charts/resampling-landing.json"></div>

`Traffic.resample()` applies the same resampling to every flight. Like other
methods on collections, it is evaluated lazily, hence the final `.eval()`.

## Resampling across gaps

By default, resampling fills every interval, including those where nothing
was received. Within a gap, the interpolated values are a straight line
between the last report before the gap and the first report after it. They
look like measurements, but they are not.

This matters when the resampled trajectory is used to detect events. Around
12:15 UTC, flight MSR799 in the `quickstart` sample descends, levels off near
11,000 ft for about 30 seconds, then descends again. If the reports between
12:15:16 and 12:16:16 are missing, the interpolation replaces the level-off
with a continuous descent:

```python
import pandas as pd
from traffic.data.samples import quickstart

flight = quickstart["MSR799"]

# remove the 59 reports between 12:15:16 and 12:16:16
start = pd.Timestamp("2021-10-07 12:15:16Z")
stop = pd.Timestamp("2021-10-07 12:16:16Z")
with_gap = flight.query(f"timestamp <= '{start}' or timestamp >= '{stop}'")

filled = with_gap.resample("1s")  # a descent through the gap
kept = with_gap.resample("1s", how=None)  # missing values in the gap
```

<div class="vega-chart" data-src="../../assets/charts/resampling-gap.json"></div>

With `how=None`, the points of the gap are still created, at regular times,
but their values stay missing. The reports before and after the gap keep their
values. A level-off detector, or any other analysis, then sees that it has no
evidence in the gap instead of a made-up descent.

This also requires the analysis to treat missing values as missing. For
instance, `Flight.phases()` labels the points with a missing altitude as
`LEVEL`: check the result, or [split](iteration.md#splitting-at-gaps) the
trajectory at the gaps before resampling each part.

`how=None` leaves all missing values, including the callsign or the
coordinates on lines where they were not received. To fill only what was
measured around each point, see [trajectory interpolation](interpolation.md).

## Pitfalls

- **Gaps.** Resampling fills every interval, including long gaps in the data
  (see [above](#resampling-across-gaps)). Split the trajectory at the gaps first
  (see [splitting at gaps](iteration.md#splitting-at-gaps)), keep the missing
  values with `how=None`, or read
  [trajectory interpolation](interpolation.md#gaps-in-the-data).
- **Noise.** Resampling does not remove noise or outliers: a wrong value is
  interpolated like any other. [Filter](filtering.md) the trajectory before
  resampling it.
- **Repeated positions.** When the latest position is repeated on every line
  (the `last_position` column of OpenSky state vectors), only the lines where
  the position was actually updated are used before interpolating.
