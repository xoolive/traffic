# Trajectory iteration

Most analyses repeat the same steps on many trajectories: select the flights
landing at an airport, keep the last minutes before touchdown, compute a few
statistics. They also look for events inside one trajectory: the landing
attempts, the holding patterns, the runway changes.

`traffic` provides two kinds of iteration for these questions:

- iterating over the **flights of a `Traffic`** collection;
- iterating over the **segments of a `Flight`**, with a `FlightIterator`.

The [declarative processing tutorial](../tutorials/declarative.md) shows how
to combine them on a complete example. This page explains how each one works.

## Iterating over a `Traffic` collection

### How flights are separated

A `Traffic` object stores all trajectories in one table. Iterating over it
yields one `Flight` at a time:

```python
from traffic.data.samples import quickstart

for flight in quickstart:
    print(flight.callsign, flight.start, flight.duration)
    break
# MSR799 2021-10-07 12:12:53+00:00 0 days 00:21:29
```

How the table is cut into flights depends on the columns available:

- if a `flight_id` column exists, each value of `flight_id` is one flight;
- otherwise, the data is grouped by `icao24` and `callsign`, and each group is
  split where more than 10 minutes pass without data.

The second rule is a heuristic. In `quickstart`, the 236 pairs of `icao24` and
`callsign` give 238 flights: `PEA501` and `FMY8055` each appear twice, with
more than 10 minutes between their two trajectories. The heuristic fails when the same callsign is used twice within
10 minutes, or when coverage is lost for more than 10 minutes during a flight.
[Splitting at gaps](#splitting-at-gaps) explains how to split
trajectories with other rules.

The parameters of this heuristic (the duration of the gaps, the columns
identifying a flight) can be changed with
[`Traffic.iterate()`](../reference/api/traffic.core.traffic.md#traffic.core.traffic.Traffic.iterate), but this is rarely needed: assigning an
identifier, below, is usually simpler.

### Assigning an identifier

Once flights are separated as you want, store the separation in a
`flight_id` column with [`assign_id()`](../reference/api/traffic.core.traffic.md#traffic.core.traffic.Traffic.assign_id). Later iterations, and the indexing of
the collection, use that column and no longer depend on the heuristic:

```python
t = quickstart.assign_id().eval()
t.flight_ids[:3]  # ['ABR471_198', 'ACA871_237', 'AEA1297_010']
t["MSR799_000"]  # a Flight
```

By default, the identifier is the callsign followed by the position of the
flight in the iteration. Another template can be passed, for instance
`assign_id(name="{self.icao24}_{idx}")`.

### Indexing

A `Traffic` can also be [indexed](../reference/api/traffic.core.traffic.md#traffic.core.traffic.Traffic.__getitem__) without iterating explicitly:

```python
quickstart["TAR722"]  # a Flight, selected by callsign (or icao24, or flight_id)
quickstart[0]  # the first Flight
quickstart[:10]  # a Traffic with the first 10 flights
quickstart[["AFR83HQ", "AFR83PX"]]  # a Traffic with these flights
```

### Collecting the results

A `for` loop is the most explicit way to process flights. To build a new
`Traffic` from the results, pass a generator to
[`Traffic.from_flights()`](../reference/api/traffic.core.traffic.md#traffic.core.traffic.Traffic.from_flights), which
ignores `None` values:

```python
from traffic.core import Traffic

Traffic.from_flights(
    flight.last("10 min")
    for flight in quickstart
    if flight.landing_at("LFPG")
)
```

## Lazy iteration

Writing loops for every step of a processing chain quickly becomes tedious.
`Traffic` objects accept most `Flight` methods directly: the method is applied
to every flight, but only when `eval()` is called.

```python
lazy = quickstart.has('landing("LFPG")').last("10 min")
type(lazy)  # traffic.core.lazy.LazyTraffic: nothing is computed yet

result = lazy.eval()  # a Traffic with 48 flights
```

### What gets stacked

A `Flight` method called on a `Traffic` is **stacked** when it returns a
`Flight`, `None` or a boolean. The [`LazyTraffic`](../reference/api/traffic.core.lazy.md#traffic.core.lazy.LazyTraffic) object only stores
the list of operations. [`eval()`](../reference/api/traffic.core.lazy.md#traffic.core.lazy.LazyTraffic.eval) iterates once over the flights and applies all
operations to each of them:

- a `Flight` result is passed to the next operation;
- `None` or `False` discards the flight;
- `True` passes the flight as it is to the next operation.

Methods computed on the whole table are not stacked: `query()`,
`between()` or `compute_xy()` return a `Traffic` immediately. They can still
appear in a chain, before or after stacked operations:

```python
(
    quickstart.query("altitude < 10000")  # Traffic, computed at once
    .assign_id()  # LazyTraffic: stacked
    .resample("10s")  # stacked
    .eval()  # a single iteration applies both stacked operations
)
```

If a `Traffic` method is called on a `LazyTraffic`, `eval()` is appended
automatically, with a warning. Call it explicitly to choose its options.

### Example: final approaches

The following chain selects the final approaches to Paris-Orly airport, keeps
the last 10 nautical miles, and [resamples](resampling.md) each of them to 30
points, evenly spaced in time:

```python
from traffic.data.samples import quickstart

landing_lfpo = (
    quickstart.assign_id()  # stacked
    .next("aligned_on_ils('LFPO')")  # stacked: the first ILS segment
    .cumulative_distance(reverse=True)  # stacked: distance to the threshold
    .query("cumdist < 10")  # stacked, because called on a LazyTraffic
    .resample(30)  # stacked
    .eval()  # a Traffic with 27 flights of 30 points
)
```

<div class="vega-chart" data-src="../../assets/charts/iteration-landing.json"></div>

The x-axis is the distance to the runway threshold: the points are evenly spaced
in time, but not in distance, because the aircraft fly at different speeds.

### Your own functions

[`pipe()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.pipe) stacks any function taking a `Flight`. For simple
conditions, [`feature_gt()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.feature_gt) and `feature_lt()` compare an aggregated feature, such as
`altitude_max`, to a value:

```python
def climbs_high(flight):
    return flight.altitude_max > 30000


quickstart.pipe(climbs_high).eval()
quickstart.feature_gt("altitude_max", 30000).eval()  # the same 53 flights
```

A `lambda` works too, as long as the flights are processed in a single
process: `quickstart.pipe(lambda f: f.altitude_max > 30000).eval()`. With
several processes (`max_workers` above 1, see
[evaluation options](#evaluation-options)), the function is sent to each
process with `pickle`, which cannot serialise a `lambda`: `eval()` fails with
a `PicklingError`. Define a named function at the top level of a module
instead.

The result of `eval()` depends on what the last operation returns. Flights
give a `Traffic`. Dictionaries give a `pandas.DataFrame`, with one row per
flight:

```python
def summary(flight):
    return dict(
        callsign=flight.callsign,
        duration=flight.duration,
        altitude_max=flight.altitude_max,
    )


quickstart.iterate_lazy().pipe(summary).eval()  # a DataFrame with 238 rows
```

[`iterate_lazy()`](../reference/api/traffic.core.traffic.md#traffic.core.traffic.Traffic.iterate_lazy) starts a lazy iteration explicitly. Its
`iterate_kw` argument is passed to [`Traffic.iterate()`](../reference/api/traffic.core.traffic.md#traffic.core.traffic.Traffic.iterate), for instance
`iterate_lazy(iterate_kw=dict(by="1h"))`.

### Evaluation options

`eval()` accepts three options:

- `max_workers` distributes the flights over several processes. It is worth it
  for long operations on many flights.
- `desc` displays a progress bar with this description.
- `cache_file` stores the result in a file and loads it from that file in
  later calls, instead of computing it again.

```python
quickstart.resample("1s").eval(max_workers=4, desc="resampling")
```

!!! warning "Multiprocessing in scripts"

    With `max_workers` above 1, Python starts new processes that import your
    script. On macOS and Windows, protect the code of a script with
    `if __name__ == "__main__":`. Functions passed to `pipe()` must be defined
    at the top level of a module, not inside another function, and cannot be
    a `lambda`. In a notebook, define them in a Python file and import them.

## Iterating over the segments of a flight

### The `FlightIterator`

Many methods look for events inside one trajectory: `landing()`, `takeoff()`,
`go_around()`, `holding_pattern()`, `split()`, `emergency()`, etc. An event
may happen zero, one or several times, so these methods return a
[`FlightIterator`](../reference/api/traffic.core.iterator.md): a sequence of pieces of the trajectory.

In `quickstart`, `AFR17YC` lines up for runway 08R at Paris-Charles de Gaulle,
then sidesteps to runway 08L:

```python
flight = quickstart["AFR17YC"]

for segment in flight.landing("LFPG"):
    print(segment.start, segment.duration, segment.ILS_max)
# 2021-10-07 13:34:17+00:00 0 days 00:02:16 08R
# 2021-10-07 13:36:35+00:00 0 days 00:03:24 08L
```

<div class="leaflet-map" data-src="../../assets/maps/iteration-runway-change.json"></div>

### Getting results out of a `FlightIterator`

A `FlightIterator` is not a `Flight`. Its methods answer the usual questions:

| Method                                                                                                                                                                     | Returns                                     | On `AFR17YC`       |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------------------ |
| [`has()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.has)                                                                                       | whether there is at least one segment       | `True`             |
| [`sum()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.sum)                                                                                       | the number of segments                      | `2`                |
| [`next()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.next)                                                                                     | the first segment, or `None`                | the 08R segment    |
| [`final()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.final)                                                                                   | the last segment, or `None`                 | the 08L segment    |
| [`max()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.max), [`min()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.min) | the longest or shortest segment             | 08L, 08R           |
| [`all()`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.all)                                                                                       | all segments concatenated in one `Flight`   | 5 min 42 s of data |
| `[0]`, `[1:]`                                                                                                                                                              | a segment, or a `FlightIterator` (slice)    | 08R, then 08L      |
| [`map(f)`](../reference/api/traffic.core.iterator.md#traffic.core.FlightIterator.map)                                                                                      | a `FlightIterator` with `f` applied to each | –                  |

```python
flight.landing("LFPG").sum()  # 2
flight.landing("LFPG").max().ILS_max  # '08L'
flight.landing("LFPG").max(key="altitude_max")  # compare on another attribute
flight.landing("LFPG").map(lambda s: s.resample("10s")).all()
```

`all()` keeps the segments in one `Flight`. Its `flight_id` argument tells
them apart, for instance `all(flight_id="{self.callsign}_{i}")` gives
`AFR17YC_0` and `AFR17YC_1`.

To keep the whole trajectory and mark the segments instead, use
[`label()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.label). It
adds columns filled on the segments only:

```python
flight.label('landing("LFPG")', landing=True, runway=lambda s: s.ILS_max)
```

### Splitting at gaps

[`Flight.split()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.split) cuts a trajectory where no data is received for some time, 10
minutes by default. It is the method behind the iteration over a `Traffic`
collection, and it helps when one identifier covers several flights, or when
only some parts of a trajectory are kept.

`belevingsvlucht` is a demonstration flight above the Netherlands, with several
approaches and go-arounds. Keeping only the points above 2,000 ft leaves gaps
at each approach, and `split()` returns one part between each two gaps:

```python
from traffic.data.samples import belevingsvlucht

above = belevingsvlucht.query("altitude > 2000")
above.split("1 min").sum()  # 7 parts
above.split("1 min").max()  # the longest part, 52 minutes
```

<div class="vega-chart" data-src="../../assets/charts/iteration-split.json"></div>

The gap is expressed in the pandas style (`"10 min"`) or in the NumPy style
(`split(10, "m")`). `max_split()` is equivalent to `split().max()`, and is
deprecated.

A `condition` function receives two consecutive parts and returns whether to
split them. Here, the trajectory is split only if one of the two parts is
above 5,000 ft at the gap. All the gaps are at low altitude, so everything
stays in one part:

```python
def split_above_5000ft(f1, f2):
    first = f1.data.iloc[-1].altitude >= 5000
    second = f2.data.iloc[0].altitude >= 5000
    return first or second


above.split("1 min", condition=split_above_5000ft).sum()  # 1 part
```

### The string syntax

The same questions can be asked from the `Flight`, with the method passed as a
string or as a function:

```python
flight.has('landing("LFPG")')  # True
flight.sum('landing("LFPG")')  # 2
flight.next('landing("LFPG")')  # the 08R segment
flight.next(lambda f: f.landing("LFPG"))  # the same
```

This form returns a `Flight`, `None`, a boolean or a number, so it can be
stacked on a `Traffic`. It turns an event detection on one flight into a
selection on a whole collection:

```python
quickstart.has('landing("LFPG")').eval()  # the 48 flights landing at LFPG
quickstart.next('landing("LFPG")').eval()  # their first landing segment
```

<div class="leaflet-map" data-src="../../assets/maps/iteration-landings.json"></div>

### Pitfalls

- **`next()` moves forward.** On a stored `FlightIterator`, each call to
  `next()` returns the following segment, then `None`. The other methods
  (`sum()`, `all()`, a `for` loop, etc.) always start from the first segment.
  Calling the method again, as in `flight.landing("LFPG").next()`, avoids
  surprises.
- **Segments are computed on demand.** Detecting events may be expensive:
  `has()` and `next()` stop at the first segment, while `sum()` and `all()`
  compute all of them.
- **A `FlightIterator` is not a `Flight`.** Flight methods cannot be called on
  it directly: get a `Flight` first with `next()`, `all()` or `max()`.

## Combining with arithmetic

Segments can be removed from a trajectory with the `-` operator. The result is
a `FlightIterator` over what remains:

```python
for segment in flight - flight.landing("LFPG"):
    print(segment.start, segment.duration)
# 2021-10-07 13:19:06+00:00 0 days 00:15:11  (before the landing segments)
# 2021-10-07 13:36:33+00:00 0 days 00:00:02  (between the two segments)
```

Adding flights or segments with `+` gives a `Traffic`. These operators are
detailed in [Trajectory arithmetic](arithmetic.md).

<!--
Charts on this page are generated by docs-new/tools/generate_iteration_charts.py:

    uv run --no-sync docs-new/tools/generate_iteration_charts.py
-->
