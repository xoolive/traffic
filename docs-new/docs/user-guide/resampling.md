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
   linearly; other features, like the callsign or `onground`, take the last
   known value.

Track and heading angles are unwrapped before the interpolation, so that the
interpolation between 359° and 1° goes through 0°, not through 180°. The
unwrapped angles are kept in the result, in the `track_unwrapped` and
`heading_unwrapped` columns: they grow or decrease continuously, beyond 360° or
below 0°, without the jump from 359° to 0°. Use them to plot a turn, or to
compute a rate of turn with a difference between two points.

<div class="vega-chart" data-src="../../assets/charts/resampling-altitude.json"></div>

At 1 minute, the altitude profile is preserved. At 5 minutes, only the general
trend remains: the variations shorter than 5 minutes are lost.

<div class="leaflet-map" data-src="../../assets/maps/resampling-map.json"></div>

On the map, the flight draws the outline of Texas. At 1 minute (dashed), the
resampled trajectory follows the drawing. At 5 minutes, the straight lines
between the points cut its corners. In the 8-minute gap east of Columbus, where
the original line is cut, both resampled trajectories draw a straight line.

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

With an integer, values are not interpolated: each new point copies the line
recorded nearest in time.

In raw ADS-B data, each line only carries some of the features: positions,
velocities and altitudes are sent in different messages. The nearest line may
then have no position or no altitude. In that case, or if timestamps are
repeated, the trajectory is first resampled at 1 second, and a warning is
raised:

```python
from traffic.data.samples import full_flight_short

full_flight_short.resample(100)
# UserWarning: Some features are missing on some lines, or timestamps are
# repeated: resampling at 1s before keeping 100 points.
```

To resample every flight of a `Traffic` collection, for instance all final
approaches to an airport, see [lazy iteration](iteration.md#lazy-iteration).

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

## Following great circles

By default, latitudes and longitudes are interpolated independently. Across a
gap, the interpolated positions follow a straight line in longitude and
latitude. Aircraft fly closer to
[great circles](https://en.wikipedia.org/wiki/Great-circle_navigation), the
shortest path on the Earth. The difference is small over a few minutes, but
large across an ocean.

Flight AFR006 from Paris to New York on 15 July 2026 is out of receiver coverage
over the Atlantic. No position was received between 13:49, west of Ireland, and
17:48, over the Gulf of Saint Lawrence: 3,360 km in four hours.

```python
from traffic.data import opensky

flight = opensky.history(
    "2026-07-15 11:00", "2026-07-15 23:00",
    callsign="AFR006", return_flight=True,
)

flight.resample("1 min")  # straight line in longitude and latitude
flight.resample("1 min", projection="lcc")  # close to the great circle
```

With `projection`, the positions are projected, interpolated in x and y, then
projected back to latitudes and longitudes. With `projection="lcc"`, a
[Lambert conformal conic](https://en.wikipedia.org/wiki/Lambert_conformal_conic_projection)
projection is centred on the trajectory. Any other projection can be passed,
from `pyproj` or `cartopy`.

<div class="leaflet-map" data-src="../../assets/maps/resampling-great-circle.json"></div>

Over the Atlantic, the straight line in longitude and latitude (dashed) is up
to 310 km from the great circle. With `projection="lcc"` (solid), the
interpolated positions are within 18 km of the great circle.

The great circle remains an estimate: over the North Atlantic, aircraft follow
[organised tracks](https://en.wikipedia.org/wiki/North_Atlantic_Tracks), which
change every day with the winds.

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
