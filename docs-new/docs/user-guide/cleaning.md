# Trajectory cleaning

Raw trajectories often need some cleaning before any analysis. Typical problems
are:

- positions repeated at every timestamp until a new one is received;
- positions received in batches, inconsistent with the decoded speed;
- invalid callsigns, from wrongly decoded messages;
- noise and outliers on every feature.

This page covers the first three. Noise and outliers are handled by
[trajectory filtering](filtering.md). Gaps in the data, or several flights
recorded under the same identifier, are handled by
[splitting the trajectory](iteration.md#splitting-at-gaps).

## Repeated positions

### Looking at the data

The `noisy_takeoff` sample is a takeoff from Zurich, downloaded from the
OpenSky Network. There is one line per second, with a position, an altitude
and a groundspeed. A few seconds of data show where the problem is:

```python
from traffic.data.samples import noisy_takeoff

columns = ["icao24", "timestamp", "last_position", "latitude", "longitude"]
noisy_takeoff.data[[*columns, "altitude", "groundspeed", "track"]]
```

<div class="dataframe" markdown>

| icao24   | timestamp  | last_position  |  latitude | longitude | altitude | groundspeed | track |
| -------- | ---------- | -------------- | --------: | --------: | -------: | ----------: | ----: |
| `3946e4` | `17:45:41` | `17:45:40.447` | 47.388828 |  8.038260 |    17450 |         294 | 270.8 |
| `3946e4` | `17:45:42` | `17:45:41.937` | 47.388840 |  8.035057 |    17450 |         316 | 270.9 |
| `3946e4` | `17:45:43` | `17:45:42.361` | 47.388840 |  8.034233 |    17100 |         317 | 270.9 |
| `3946e4` | `17:45:44` | `17:45:42.361` | 47.388840 |  8.034233 |    17200 |         318 | 270.9 |
| `3946e4` | `17:45:45` | `17:45:42.361` | 47.388840 |  8.034233 |    17275 |         319 | 270.9 |
| `3946e4` | `17:45:46` | `17:45:45.948` | 47.388931 |  8.026405 |    17525 |         320 | 270.9 |

</div>

The aircraft climbs at about 300 kts, but the lines of 17:45:43, 17:45:44 and
17:45:45 have the same position, while the altitude and the groundspeed keep
changing. Then, between 17:45:45 and 17:45:46, the longitude changes by
0.008°, about three times more than between the previous lines.

On the map, each dot is a position. At a constant speed and with one line per
second, dots should be evenly spaced. Instead, the red circles mark positions
repeated on several lines (the larger, the more lines), and each one is
followed by a larger step. Zoom in to see the dots, and hover them to read
the timestamps. During the taxi, the same position is sometimes repeated for
more than 30 seconds.

<div class="leaflet-map" data-src="../../assets/maps/cleaning-takeoff.json"></div>

### Altitude

The altitude is not clean either, but its problems are different:

- during the taxi, it is mostly missing, and for about a minute in total it
  reads around 36000 ft;
- during the climb, two isolated values reach 38000 ft;
- from one second to the next, it moves by 175 ft (median), up to almost
  1000 ft, when the aircraft climbs at less than 50 ft per second.

These are outliers and noise, not repeated values: they are handled by
[trajectory filtering](filtering.md).

<div class="vega-chart" data-src="../../assets/charts/cleaning-altitude.json"></div>

### Groundspeed

The groundspeed is smooth, but it is missing until the aircraft leaves the
ground (shaded area). On the ground, aircraft broadcast surface position
messages, which include a speed and a track, but OpenSky state vectors do not
fill the `groundspeed` and `track` columns with them. The
[OpenSky Network](opensky.md) page explains how to get them from the raw
messages.

<div class="vega-chart" data-src="../../assets/charts/cleaning-groundspeed.json"></div>

### Where it comes from

The OpenSky Network provides state vectors: every second, each column holds
the last value received for this field. Positions are not received every
second: some messages are lost, and a position needs two messages to be
decoded. Until a new position arrives, the previous one is repeated. The
`last_position` column holds the time at which the position was actually
received.

This produces two effects:

- **Repeated positions.** Between 17:45:43 and 17:45:45, the aircraft does not
  move. At 17:45:46, it covers in one second the distance of more than three
  seconds.
- **Rounded timestamps.** Even when positions are not repeated, they are
  received at irregular times, between 0.5 and 1.5 seconds apart, but are
  timestamped at the next full second. The distance between two positions does
  not match the one-second interval between their timestamps.

Plotting the distance flown over 30 seconds shows both effects. With
`timestamp`, the aircraft moves by steps; with `last_position`, it moves at a
constant speed:

<div class="vega-chart" data-src="../../assets/charts/cleaning-repeated-zoom.json"></div>

### Recomputing the speed from the positions

The groundspeed is not computed from the positions. It is broadcast in
velocity messages, different from the position messages, and estimated by the
navigation system of the aircraft. The two are independent measurements of
the same motion: if positions and their timestamps are right, the distance
between two consecutive positions divided by the time between them should be
close to the groundspeed.

`Flight.cumulative_distance()` computes this. It adds a `cumdist` column (the
distance flown, in nautical miles) and two columns computed from consecutive
positions, `compute_gs` (in kts) and `compute_track` (in degrees):

```python
noisy_takeoff.cumulative_distance()
```

<div class="vega-chart" data-src="../../assets/charts/cleaning-repeated-raw.json"></div>

Recomputed from the state vectors, the speed inherits both effects above.
During the taxi, it stays at zero for long periods, then jumps to a few
hundred knots. After the takeoff, it oscillates around the groundspeed, and
peaks above 800 kts. The point is not to get a speed, since there is one
already, but to check the positions: the same comparison finds wrong
positions, [below](#removing-wrong-positions).

This matters beyond this check: resampling, interpolation, distances or
[Kalman filters](filtering.md#kalman-filters) all use positions together with
their timestamps.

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

### Removing wrong positions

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
groundspeed (here the whole taxi) would be removed as well.

`FilterPosition` removes, twice by default, the points whose `compute_gs` is
more than three standard deviations above its mean:

```python
from traffic.algorithms.filters import FilterPosition

cleaned.filter(FilterPosition())
```

## Positions received in batches

### Looking at the data

The `noisy_time_issue` sample is a flight of more than two hours, from Porto
to Zurich, with one line per second and no `last_position` column.
On the map, the red circles mark positions repeated on several lines: from
time to time, the same position is repeated for several seconds, up to a
minute.

```python
from traffic.data.samples import noisy_time_issue
```

<div class="leaflet-map" data-src="../../assets/maps/cleaning-batches.json"></div>

### Recomputing the speed

Between 12:30 and 12:45, the speed computed from the positions (top, on a
logarithmic scale)
alternates between zero and very large values. Repeated positions can be
removed with `drop_duplicates(["latitude", "longitude"])`, but this is not
enough: positions are received in batches and timestamped at reception, so the
computed speed remains scattered around the groundspeed (bottom).

```python
noisy_time_issue.drop_duplicates(["latitude", "longitude"]).cumulative_distance()
```

<div class="vega-chart" data-src="../../assets/charts/cleaning-time-issue.json"></div>

In such cases, the positions are right but their timestamps are not. Resampling
or a [Kalman filter](filtering.md#kalman-filters), which weights positions
against the decoded velocities, gives a more consistent trajectory than
removing points. The [filtering](filtering.md#positions-received-in-batches)
page shows how to prepare this flight for a Kalman smoother.

## Invalid callsigns

The callsign is broadcast in identification messages, eight characters long.
When a message is decoded with an error that goes undetected, the callsign
becomes a random string. Data downloaded from the OpenSky Network, through the
Impala shell or Trino, often contains such values. Each wrong callsign appears
in a few messages only, but since `Traffic` objects separate flights by
`icao24` and `callsign`, each one becomes a tiny flight of its own.

Counting the lines for each pair of `icao24` and `callsign` shows them. For
the aircraft `02008b`, in a dataset with invalid callsigns:

```python
t.data.groupby(["icao24", "callsign"]).size()
```

<div class="dataframe" markdown>

| icao24   | callsign   | count |
| -------- | ---------- | ----: |
| `02008b` | `0  221`   |     8 |
|          | `2AM2R1`   |     4 |
|          | `2N D`     |     1 |
|          | `3DYCI`    |     1 |
|          | `3N    I8` |     1 |
|          | `3Q G9 E`  |     1 |
|          | `6  V X`   |     1 |
|          | …          |       |

</div>

These callsigns contain digits in first position, spaces in the middle, and
are seen on one to eight lines: they cannot be real flights.

`Traffic.clean_invalid()` removes them. It keeps the pairs of `icao24` and
`callsign` with more than `threshold` distinct positions (10 by default),
counted with the `last_position` column:

```python
t.clean_invalid()
t.clean_invalid(threshold=50)  # stricter
```

The method does nothing when the `last_position` or `callsign` columns are
missing. Call it before `assign_id()` or any other processing, so that the
invalid callsigns do not become flights.

<!--
Charts on this page are generated by docs-new/tools/generate_cleaning_charts.py:

    uv run --no-sync docs-new/tools/generate_cleaning_charts.py
-->
