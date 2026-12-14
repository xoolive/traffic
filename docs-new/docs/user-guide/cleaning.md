# Trajectory cleaning

Raw trajectories often need some cleaning before any analysis. Typical problems
are:

- gaps in the data, or several flights recorded under the same identifier;
- positions repeated at every timestamp until a new one is received;
- positions inconsistent with the decoded speed and track;
- invalid callsigns, from wrongly decoded messages;
- noise and outliers on every feature.

This page covers the first four. Noise and outliers are handled by
[trajectory filtering](filtering.md).

## Gaps and legs

`Flight.split()` iterates over the parts of a trajectory separated by a gap
without data, 10 minutes by default. `Flight.max_split()` returns the longest
of these parts:

```python
from traffic.data.samples import noisy_time_issue

noisy_time_issue.split("1 min").sum()  # number of parts: 2
noisy_time_issue.max_split("1 min")  # the longest part
```

The gap may be expressed in the pandas style (`"10 min"`) or in the NumPy style
(`split(10, "m")`). A `condition` function decides whether two consecutive
parts are actually split, for instance not below a given altitude:

```python
from traffic.data.samples import belevingsvlucht


def no_split_below_5000ft(f1, f2):
    first = f1.data.iloc[-1].altitude >= 5000
    second = f2.data.iloc[0].altitude >= 5000
    return first or second


belevingsvlucht.query("altitude > 2000").split("1 min").sum()  # 7 parts
belevingsvlucht.query("altitude > 2000").split(
    "1 min", condition=no_split_below_5000ft
).sum()  # 1 part
```

Iterating over a `Traffic` object uses the same splitting, with a 10-minute gap
by default, so `Traffic.assign_id()` gives each part its own `flight_id`.

## Repeated positions

State vectors from the OpenSky Network are sampled every second, but positions
are not received every second. The latest position is repeated until a new one
arrives, and the `last_position` column holds the time at which the position
was actually received.

`Flight.cumulative_distance()` adds a `cumdist` column (in nautical miles) and,
by default, two columns computed from consecutive positions: `compute_gs` (in
kts) and `compute_track` (in degrees). Comparing them with the decoded
`groundspeed` and `track` is a good way to check the positions.

With repeated positions, `compute_gs` alternates between zero (the position did
not change) and very large values (the aircraft jumps to its new position in one
second). Keeping one point per received position, timestamped with
`last_position`, gives a computed speed consistent with the groundspeed:

```python
from traffic.data.samples import noisy_takeoff

cleaned = noisy_takeoff.drop_duplicates("last_position").assign(
    timestamp=lambda df: df.last_position
)
cleaned.cumulative_distance()
```

<div class="vega-chart" data-src="../../assets/charts/cleaning-repeated-positions.json"></div>

The other features (altitude, speeds) keep their own update rates: removing
rows also removes their values at these timestamps.

## Positions inconsistent with the speed

Without a `last_position` column, repeated positions can still be removed with
`drop_duplicates(["latitude", "longitude"])`. This is not always enough: when
positions are timestamped at reception and received in batches, the computed
speed remains scattered around the groundspeed.

```python
noisy_time_issue.drop_duplicates(["latitude", "longitude"]).cumulative_distance()
```

<div class="vega-chart" data-src="../../assets/charts/cleaning-time-issue.json"></div>

In such cases, the positions are right but their timestamps are not. Resampling
or a [Kalman filter](filtering.md#kalman-filters), which weights positions
against the decoded velocities, gives a more consistent trajectory than
removing points.

Positions that are really wrong produce isolated peaks in `compute_gs`, on the
segments before and after the wrong point. Once repeated positions are removed,
they can be removed with a query:

```python
cleaned.cumulative_distance().query(
    "abs(compute_gs - groundspeed) < 100 or groundspeed.isna()",
    engine="python",
)
```

Without the `groundspeed.isna()` condition, the points with no decoded
groundspeed (here the beginning of the taxi) would be removed as well.

`FilterPosition` removes, twice by default, the points whose `compute_gs` is
more than three standard deviations above its mean:

```python
from traffic.algorithms.filters import FilterPosition

cleaned.filter(FilterPosition())
```

## Invalid callsigns

Data downloaded from the OpenSky Impala shell often contains wrong callsigns,
from messages decoded with errors. They appear as many callsigns with very few
points each for the same `icao24` address.

`Traffic.clean_invalid()` keeps the `(icao24, callsign)` pairs with more than
`threshold` distinct positions (10 by default), based on the `last_position`
column:

```python
traffic.clean_invalid()
traffic.clean_invalid(threshold=50)
```

The method does nothing when the `last_position` or `callsign` columns are
missing.

## Charts

The charts on this page are generated by
`docs-new/tools/generate_cleaning_charts.py`:

```bash
uv run --no-sync docs-new/tools/generate_cleaning_charts.py
```
