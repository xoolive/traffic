# Trajectory arithmetic

Python operators such as `+`, `-`, `&` and `[]` have a meaning on `Flight` and
`Traffic` objects. They give short expressions for frequent operations:
gathering trajectories in a collection, removing a segment of a trajectory,
selecting flights in a collection, or keeping the time two aircraft fly
together.

| Operator            | On flights                              | On collections                           |
| ------------------- | --------------------------------------- | ---------------------------------------- |
| <code>&#124;</code> | display side by side                    | display side by side                     |
| `+`                 | gather into a `Traffic`                 | concatenate collections                  |
| `-`                 | remove time segments (`FlightIterator`) | remove flights (`Traffic`)               |
| `&`                 | keep the part flown while another flies | keep flights present in both             |
| `^`                 |                                         | keep flights present in only one         |
| `[]`                | select a time interval, or an attribute | select one flight or a subset of flights |

The examples use sample trajectories:

```python
from traffic.data.samples import (
    belevingsvlucht,
    dreamliner_airfrance,
    pixair_toulouse,
    switzerland,
)
```

## Display side by side: `|`

In a Jupyter notebook, `|` places the representations of several objects next
to each other. It is convenient to compare a trajectory before and after a
processing step:

```python
belevingsvlucht | belevingsvlucht.next("landing('EHAM')")
```

In a notebook, the whole flight and its landing segment appear next to each
other, each with its summary and its shape:

![The output of the | operator in a notebook: two flights side by side](../assets/images/arithmetic-hbox.png){ width="600" }

The result is only meant to be displayed. It is not a `Flight` and should not
be stored in a variable.

## Gather flights: `+`

The `+` operator concatenates the data of two objects. Adding two flights gives
a `Traffic` collection with these two flights:

```python
belevingsvlucht + pixair_toulouse  # a Traffic with 2 flights
```

Adding two collections, or a collection and a flight, gives a larger
collection. The built-in `sum()` works as well, so a list of flights becomes a
collection in one call:

```python
sum([belevingsvlucht, pixair_toulouse])  # a Traffic with 2 flights
```

!!! note

    `+` does not merge data. If both objects contain the same points, they appear
    twice in the result. Two flights with the same `icao24`, `callsign` and
    overlapping times are seen as one flight when iterating on the collection.

## Remove segments of a flight: `-`

Subtracting from a flight removes everything flown between the start and the
stop of the other object. The other object may be a flight, a `FlightIterator`
(such as the result of a detection method), or an `Interval`.

The sample `belevingsvlucht` performs several landing attempts at Lelystad
airport (EHLE), all labelled as go-arounds. Subtracting them leaves the flight
before the first attempt and after the last one:

```python
remaining = belevingsvlucht - belevingsvlucht.go_around("EHLE")
for segment in remaining:
    print(segment.start, segment.stop)
```

<div class="vega-chart" data-src="../assets/charts/arithmetic-difference.json"></div>

Removing a segment in the middle of a flight leaves two unconnected parts, so
the result is always a `FlightIterator`, even when only one segment remains.
Iterate on it, or use one of its methods:

```python
remaining.next()  # the first segment, a Flight
remaining.sum()  # the number of segments, here 2
```

## Remove flights from a collection: `-`

Subtracting from a `Traffic` removes flights:

- a string, or a list of strings, removes the flights matching this `icao24`,
  `callsign` (or `flight_id`);
- a `Flight` removes the flight with the same `flight_id`, or the points of the
  same aircraft between the start and the stop of the flight;
- a `Traffic` removes all the flights of the other collection.

For example, the `switzerland` sample contains 1,244 flights. 113 of them are
aligned at some point with the navigational point ODINA, at the border between
Switzerland and Italy. The difference gives the 1,131 other flights:

```python
through_odina = switzerland.has('aligned("ODINA")').eval()
others = switzerland - through_odina  # 1,131 flights

switzerland - "EZY12VJ"  # 1,243 flights
```

When both collections have a `flight_id` column (see `Traffic.assign_id()`),
flights are compared by identifier. Otherwise, they are compared by `icao24`
and by time: only the overlapping part of the trajectories is removed.

## Overlapping flights: `&`

On two flights, `&` keeps the part of the first flight flown while the second
one is flying. It returns `None` when the two flights do not overlap in time.

The `dreamliner_airfrance` sample contains a Boeing 787 (callsign AFR787V) and
the aircraft that filmed it (callsign FWKDL). The video aircraft only flies part
of the time:

```python
video, dreamliner = dreamliner_airfrance

video & dreamliner  # FWKDL between 14:40 and 16:00 UTC
dreamliner & video  # AFR787V between 14:40 and 16:00 UTC
```

<div class="vega-chart" data-src="../assets/charts/arithmetic-overlap.json"></div>

The operator is not commutative: both results cover the same period, but
`video & dreamliner` contains the points of the video aircraft, and
`dreamliner & video` those of the Dreamliner.

## Flights present in two collections: `&` and `^`

On two collections, `&` keeps the flights present in both. As with `-`, flights
are compared by `flight_id` when both collections have one, and by `icao24` and
time otherwise. `^` keeps the flights present in only one of the collections.

```python
last = switzerland[-200:]  # the 200 last flights, in iteration order

through_odina & last  # 19 flights through ODINA among the last 200
through_odina ^ last  # 275 flights in one collection only
```

## Select flights: `[]`

On a `Traffic` object, brackets accept anything that can identify flights:

| Key                                      | Result                                                              |
| ---------------------------------------- | ------------------------------------------------------------------- |
| an integer                               | the flight at this position (`Flight`)                              |
| a slice                                  | the flights at these positions (`Traffic`)                          |
| a string                                 | the flight with this `flight_id`, `icao24` or `callsign` (`Flight`) |
| a list of strings                        | the matching flights (`Traffic`)                                    |
| a `pd.Series` with an `icao24`           | one flight, between `start` and `stop` if any (`Flight`)            |
| a `pd.DataFrame` with an `icao24` column | one flight per line (`Traffic`)                                     |
| a `Traffic`                              | the flights matching the other collection (`Traffic`)               |

```python
switzerland[0]  # the first flight
switzerland[:10]  # the ten first flights
switzerland["EZY12VJ"]  # the flight with callsign EZY12VJ
```

Selecting with a `DataFrame` combines well with `summary()`: compute one line
of statistics per flight, filter the lines with pandas, then get the
corresponding flights. In the following example, we select the flights leaving
the Swiss airspace (the LSAS flight information region, from the
[AIRAC data](airspace.md) of EUROCONTROL) between 15:30 and 15:40:

```python
import pandas as pd
from traffic.data import airspaces

lsas = airspaces.type("FIR")["LSAS"]
stats = (
    switzerland.clip(lsas)
    .summary(["icao24", "callsign", "start", "stop"])
    .eval(max_workers=2)
)
time = pd.Timestamp("2018-08-01 15:30", tz="UTC")
subset = stats.query("stop.dt.floor('10 min') == @time")

switzerland[subset]  # 13 flights
```

Each line selects the trajectory of this `icao24` (and `callsign`) between
`start` and `stop`. Since these times come from the clipped trajectories, the
13 flights are clipped to the Swiss airspace as well. Selecting with this
`Traffic` (`switzerland[switzerland[subset]]`) returns the same clipped
trajectories, since only the overlapping parts are kept.

To get the full trajectories, give an identifier to each flight first and
select by identifier:

```python
flights = switzerland.assign_id().eval()
stats = (
    flights.clip(lsas)
    .summary(["flight_id", "start", "stop"])
    .eval(max_workers=2)
)
subset = stats.query("stop.dt.floor('10 min') == @time")

flights[subset.flight_id.tolist()]  # 13 full trajectories
```

!!! note

    Pass a list, not a `pd.Series`: a `Series` is read as a single line of
    statistics, which selects one flight.

On a `Flight`, brackets select the part of the trajectory within an `Interval`
(as `between()` does), and strings give access to attributes:
`flight["callsign"]` is the same as `flight.callsign`.
