# Go-around

Go-arounds are situations when, for reasons of safety, stability or after an
instruction from air traffic control, aircraft aligned on a runway interrupt
their approach, initiate an overshoot and _go around_ for another attempt to
land at the same airport, possibly on a different runway. The change in
thrust and the climb may occur before or after the runway threshold.

!!! note "Reference"

    The detection of go-arounds follows the rule-based methods presented in:

    Xavier Olive, Junzi Sun, Adrien Lafage and Luis Basora.
    **Detecting Events in Aircraft Trajectories: Rule-based and Data-driven
    Approaches.** _Proceedings of the 8th OpenSky Symposium_, 2020.
    [doi:10.3390/proceedings2020059008](https://doi.org/10.3390/proceedings2020059008)

    The method has since been applied to almost 9 million landings at 176
    airports in 2019, in a dataset of 33,000 go-arounds:

    Raphael Monstein, Benoit Figuet, Timothé Krauth, Manuel Waltert and
    Marcel Dettling. **Large Landing Trajectory Dataset for Go-Around
    Analysis.** _Proceedings of the 10th OpenSky Symposium_, 2022.
    [doi:10.3390/engproc2022028002](https://doi.org/10.3390/engproc2022028002)

## Detecting a go-around

[`Flight.go_around()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.go_around)
looks for two landing attempts at the same airport, i.e. two segments
aligned with a runway (see [runway detection](runway-detection.md)), with a
climbing phase in between (see [flight phases](flight-phases.md)), which
characterises the overshoot
([`GoAroundDetection`](../reference/api/traffic.algorithms.navigation.md)).
It returns a [`FlightIterator`](../reference/api/traffic.core.iterator.md):
an aircraft may go around several times before landing.

The [`landing_zurich_2019`](../reference/api/traffic.data.datasets.md)
dataset contains 19,480 landings at Zurich airport in October and November 2019. We look for the first go-around of a week in October: `AFR28NJ`, on
12 October, attempts twice to land on runway 34:

```python
from traffic.data.datasets import landing_zurich_2019

subset = landing_zurich_2019.between("2019-10-09", "2019-10-16")
flight = next(flight for flight in subset if flight.go_around("LSZH").has())
flight
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/go-around-1.json"></div>
<!-- /output -->

The flight phases, the runway the aircraft is aligned with, and the altitude
show the two attempts, and the climb in between:

```python
import altair as alt

goaround = flight.go_around("LSZH").next()
base = goaround.phases().chart().encode(
    alt.X(
        "utchoursminutesseconds(timestamp)",
        axis=alt.Axis(format="%H:%M", title=None),
    )
)
alt.vconcat(
    base.encode(alt.Y("phase", title="flight phase"), alt.Color("phase"))
    .mark_point()
    .properties(height=80),
    base.encode(alt.Y("ILS", title="runway"))
    .mark_point()
    .transform_filter("datum.ILS != null")
    .properties(height=30),
    base.encode(alt.Y("altitude", title="altitude (in ft)")).properties(
        height=150
    ),
).resolve_scale(color="independent")
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/go-around-2.json"></div>
<!-- /output -->

On the map, the segment between the two attempts (in orange):

```python
m = flight.map_leaflet(airport="LSZH", zoom=10, center=(47.33, 8.6))
m.add(flight.go_around("LSZH"), color="#f58518")
m
```

<!-- style {"legend": false, "layers": [{"name": "LSZH"}, {"name": "trajectory"}, {"name": "go-around"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/go-around-3.json"></div>
<!-- /output -->

## Many flights

As with any method returning a `FlightIterator`, `has()` tells whether the
iterator is not empty, on a `Flight` or, with a string, on all the flights
of a `Traffic` (see [lazy iteration](iteration.md)). 16 of the 2,500
flights of the week go around:

```python
goarounds = subset.has('go_around("LSZH")').eval(max_workers=8)
goarounds
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/go-around-4.json"></div>
<!-- /output -->

Do go-arounds occur on particular days, or at particular times of the day
(which would suggest a relation with weather conditions), or are they
sporadic events?

```python
summary = goarounds.summary(["callsign", "registration", "stop"]).eval()

alt.Chart(summary).mark_square(size=100).encode(
    alt.X("utchours(stop):T", title="hour of day"),
    alt.Y("utcday(stop):T", title="day of month"),
    alt.Color("count()", title="number of go-arounds"),
).properties(height=150)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/go-around-5.json"></div>
<!-- /output -->

A few aircraft go around more than once before landing, not necessarily on
the same runway: `EWG7ME`, on 9 October, lands on runway 14 at its third
attempt; `SWR287A`, on 15 October, attempts twice on runway 14, and lands on
runway 28:

```python
def many_goarounds(flight):
    return flight.go_around("LSZH").sum() > 1


many = goarounds.iterate_lazy().pipe(many_goarounds).eval()
many
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/go-around-6.json"></div>
<!-- /output -->

```python
m = many.map_leaflet(airport="LSZH", zoom=10)
for flight in many:
    m.add(flight.landing("LSZH"), color="#f58518")
m
```

<!-- style {"layers": [{"name": "LSZH"}, {"name": "flights going around twice"}, {"name": "landing attempts"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/go-around-7.json"></div>
<!-- /output -->

The go-arounds of `SWR287A` happened on 15 October, around 10:30, when the
runway configuration changed from runway 14 to runway 28. `SWR46J`, two
minutes behind `SWR287A` on its second approach to runway 14, also goes
around, and lands on runway 28 at 10:48. The final
approaches of all the aircraft landing then show the landing attempts on
runway 14, before the change, and the landings on runway 28:

```python
import pandas as pd

window = landing_zurich_2019.between("2019-10-15 10:10", "2019-10-15 10:50")
data = pd.DataFrame(
    {
        "callsign": flight.callsign,
        "runway": segment.ILS_max,
        "final approach": segment.start,
        "landing": segment.stop,
    }
    for flight in window
    for segment in flight.landing("LSZH")
)
# the number of landing attempts of each aircraft
data = data.assign(
    attempts=data.groupby("callsign")["landing"].transform("count")
)

base = alt.Chart(data).encode(
    alt.Y("landing:N", sort="-x", axis=None),
    alt.Color("attempts:N", title="landing attempts"),
)
(
    base.mark_rule(size=3, opacity=0.5).encode(
        alt.X("utchoursminutes(final approach)", title=None),
        alt.X2("utchoursminutes(landing)"),
    )
    + base.mark_text(align="left", dx=6).encode(
        alt.X("utchoursminutes(landing)"), alt.Text("callsign")
    )
).properties(height=150).facet(row=alt.Row("runway", title="runway"))
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/go-around-8.json"></div>
<!-- /output -->

Bars represent the final approaches (aligned with the runway); the colour
counts the landing attempts of each aircraft. A runway configuration change
suggests tail or cross wind conditions, well-known contributing factors for
go-arounds.
