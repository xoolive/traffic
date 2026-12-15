# Trajectory cleaning

Raw trajectories often need some cleaning before any analysis. Typical problems
are:

- positions repeated at every timestamp until a new one is received;
- positions inconsistent with the decoded speed and track;
- invalid callsigns, from wrongly decoded messages;
- noise and outliers on every feature.

This page covers the first three. Noise and outliers are handled by
[trajectory filtering](filtering.md). Gaps in the data, or several flights
recorded under the same identifier, are handled by
[splitting the trajectory](iteration.md#splitting-at-gaps).

## Repeated positions

### What is wrong with the data

The `noisy_takeoff` sample is a takeoff from Zurich, downloaded from the
OpenSky Network. At first sight, nothing looks wrong: there is one line per
second, with a position, an altitude and a groundspeed.

A good way to check positions is to compute the speed between consecutive
positions, and compare it with the decoded `groundspeed`.
`Flight.cumulative_distance()` adds a `cumdist` column (the distance flown,
in nautical miles) and, by default, two columns computed from consecutive
positions: `compute_gs` (in kts) and `compute_track` (in degrees).

```python
from traffic.data.samples import noisy_takeoff

noisy_takeoff.cumulative_distance()
```

<div class="vega-chart" data-src="../../assets/charts/cleaning-repeated-raw.json"></div>

The decoded groundspeed (dashed) is smooth, but the computed speed is not.
During the taxi, it stays at zero for long periods, then jumps to a few hundred
knots. After the takeoff, it oscillates around the groundspeed, and peaks
above 800 kts.

### Where it comes from

State vectors from the OpenSky Network are sampled every second, but positions
are not received every second. The latest position is repeated until a new one
arrives, and the `last_position` column holds the time at which it was
actually received:

```python
noisy_takeoff.data[["timestamp", "last_position", "latitude", "longitude"]]
```

| timestamp | last_position | latitude  | longitude |
| --------- | ------------- | --------- | --------- |
| 17:45:42  | 17:45:41.937  | 47.388840 | 8.035057  |
| 17:45:43  | 17:45:42.361  | 47.388840 | 8.034233  |
| 17:45:44  | 17:45:42.361  | 47.388840 | 8.034233  |
| 17:45:45  | 17:45:42.361  | 47.388840 | 8.034233  |
| 17:45:46  | 17:45:45.948  | 47.388931 | 8.026405  |

Between 17:45:43 and 17:45:45, the aircraft does not move: the computed speed
is zero. At 17:45:46, it covers in one second the distance of more than three
seconds: the computed speed is above 1,000 kts.

Even when positions are not repeated, they are received at irregular times,
between 0.5 and 1.5 seconds apart, but are timestamped at the next full
second. The distance between two positions does not match the one-second
interval between their timestamps, hence the oscillations.

Plotting the distance flown over 30 seconds shows both effects. With the
timestamps, the aircraft moves by steps; with the reception times, it moves
at a constant speed:

<div class="vega-chart" data-src="../../assets/charts/cleaning-repeated-zoom.json"></div>

### Cleaning

Keeping one point per received position, timestamped with `last_position`,
gives a computed speed consistent with the groundspeed:

```python
cleaned = noisy_takeoff.drop_duplicates("last_position").assign(
    timestamp=lambda df: df.last_position
)
cleaned.cumulative_distance()
```

<div class="vega-chart" data-src="../../assets/charts/cleaning-repeated-cleaned.json"></div>

The other features (altitude, speeds) keep their own update rates: removing
rows also removes their values at these timestamps.

## Positions inconsistent with the speed

The `noisy_time_issue` sample has no `last_position` column. Here, the same
position is sometimes repeated for several seconds, up to a minute, then the
aircraft jumps to a new one: the computed speed (top) alternates between zero
and very large values.

Repeated positions can still be removed with
`drop_duplicates(["latitude", "longitude"])`. This is not always enough: when
positions are received in batches and timestamped at reception, the computed
speed remains scattered around the groundspeed (bottom).

```python
from traffic.data.samples import noisy_time_issue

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

<!--
Charts on this page are generated by docs-new/tools/generate_cleaning_charts.py:

    uv run --no-sync docs-new/tools/generate_cleaning_charts.py
-->
