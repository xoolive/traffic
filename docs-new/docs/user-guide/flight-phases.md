# Flight phases

Is the aircraft on the ground, climbing, descending, or flying level? The
altitude, the speed and the vertical rate of a trajectory tell it, minute
by minute.
[`Flight.phases()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.phases)
adds a `phase` column to the trajectory, with one of the labels `GROUND`,
`CLIMB`, `DESCENT`, `CRUISE`, `LEVEL`, or `NA` when no label applies.

!!! note "Reference"

    The labels come from the fuzzy logic method of
    [OpenAP](https://openap.dev/), presented in:

    Junzi Sun, Joost Ellerbroek and Jacco M. Hoekstra.
    **Flight Extraction and Phase Identification for Large Automatic
    Dependent Surveillance–Broadcast Datasets.** _Journal of Aerospace
    Information Systems_ 14(10), 2017.
    [doi:10.2514/1.I010520](https://doi.org/10.2514/1.I010520)

## Labelling a flight

A flight from Amsterdam to Toulouse, `KLM1451` on 3 November 2026, from
the [OpenSky Network](opensky.md):

```python
import altair as alt
from traffic.data import opensky

flight = opensky.history(
    "2026-11-03 09:00",
    "2026-11-03 11:00",
    icao24="486802",
    callsign="KLM1451",
    return_flight=True,
)
phases = flight.phases()

# one line per sequence of points in the same phase
sequence = phases.data.phase.ne(phases.data.phase.shift()).cumsum()
phases.data.groupby(sequence).agg(
    phase=("phase", "first"),
    start=("timestamp", "min"),
    stop=("timestamp", "max"),
    altitude=("altitude", "mean"),
).assign(
    start=lambda df: df.start.dt.strftime("%H:%M"),
    stop=lambda df: df.stop.dt.strftime("%H:%M"),
    altitude=lambda df: df.altitude.round(-2),
)
```

<!-- output -->
<div class="dataframe" markdown>

| phase     | start   | stop    | altitude |
| --------- | ------- | ------- | -------: |
| `CLIMB`   | `09:10` | `09:33` |  23900.0 |
| `CRUISE`  | `09:33` | `10:11` |  39000.0 |
| `DESCENT` | `10:11` | `10:40` |  17600.0 |
| `GROUND`  | `10:40` | `10:48` |    300.0 |
| `NA`      | `10:48` | `10:48` |          |

</div>
<!-- /output -->

The chart of the altitude, coloured by phase:

```python
domain = ["CRUISE", "LEVEL", "CLIMB", "DESCENT", "GROUND", "NA"]
palette = ["#e45756", "#b279a2", "#f58518", "#54a24b", "#79706e", "#bab0ac"]

phases.resample("10s").chart().encode(
    alt.X("utchoursminutes(timestamp):T").title(None),
    alt.Y("altitude").scale(domainMin=0).title("altitude (in ft)"),
    alt.Color("phase").scale(domain=domain, range=palette).legend(orient="bottom"),
).mark_circle(size=12).properties(width=500)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/flight-phases-2.json"></div>
<!-- /output -->

The climb to 39,000 ft lasts about 20 minutes, the cruise 40 minutes, the
descent 30 minutes. After the landing, the positions on the ground have no
altitude, no speed and no vertical rate: they are taken at ground level,
with no speed, and labelled `GROUND`.

## Segments of a given phase

Selecting the points of a phase with
[`Flight.query()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.query)
leaves gaps between them: [split](iteration.md#splitting-at-gaps) the result
to get a segment for each part of the flight in the same phase.
On a map, each phase in its own colour:

```python
m = flight.map_leaflet(zoom=5, center=(48.0, 3.0))
for phase, color in [
    ("CLIMB", "#f58518"),
    ("CRUISE", "#e45756"),
    ("DESCENT", "#54a24b"),
]:
    m.add(phases.query(f"phase == '{phase}'").split("1 min"), color=color)
m
```

<!-- style {"layers": [{"name": "KLM1451", "weight": 1.5}, {"name": "climb", "weight": 3}, {"name": "cruise", "weight": 3}, {"name": "descent", "weight": 3}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/flight-phases-3.json"></div>
<!-- /output -->

## Cruise or level flight

On a long-haul flight, `CRUISE` and `LEVEL` both describe level flight, at
high altitude and high speed for the former, at lower altitude and medium
speed for the latter, for instance in a holding pattern or on a
level-off during the climb. The step climb of `AF333`, from Boston to Paris,
from 39,000 ft to 40,000 ft, appears as a short climb in the middle of the
cruise:

```python
from traffic.data.samples import af333

af333.resample("10s").phases().chart().encode(
    alt.X("utcdayhoursminutes(timestamp):T").title(None),
    alt.Y("altitude").scale(domainMin=0).title("altitude (in ft)"),
    alt.Color("phase").scale(domain=domain, range=palette).legend(orient="bottom"),
).mark_circle(size=12).properties(width=500)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/flight-phases-4.json"></div>
<!-- /output -->

## A test flight at low altitude

The [`belevingsvlucht`](sample-trajectories.md) sample was recorded on 30
May 2018, during test flights along the future routes arriving at and
departing from Lelystad Airport, in the Netherlands: a Boeing 737 of
Transavia flew them to assess the noise exposure of the neighbouring
towns. The phases alternate between climbs, descents and level flight at
low altitude, and `CRUISE` never applies.

```python
from traffic.data.samples import belevingsvlucht

belevingsvlucht.phases().resample("10s").chart().encode(
    alt.X("utchoursminutes(timestamp):T").title(None),
    alt.Y("altitude").scale(domainMin=0).title("altitude (in ft)"),
    alt.Color("phase").scale(domain=domain, range=palette).legend(orient="bottom"),
).mark_circle().properties(width=500)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/flight-phases-5.json"></div>
<!-- /output -->

The labels depend on the data in each window: missing altitudes or vertical
rates make the means meaningless. In particular, resampling a trajectory
across a gap may create points with no altitude, labelled `LEVEL` (see
[resampling](resampling.md)).

Each climb, as a segment:

```python
climbs = belevingsvlucht.phases().query('phase == "CLIMB"').split("1 min")
for climb in climbs:
    print(
        f"{climb.start:%H:%M} {climb.stop:%H:%M}",
        f"{climb.altitude_min:>6.0f} ft → {climb.altitude_max:>6.0f} ft",
    )
```

<!-- output -->

```text
15:21 15:27    224 ft →  11025 ft
16:08 16:11   2000 ft →   6000 ft
16:17 16:20   6000 ft →  12975 ft
16:23 16:24  13000 ft →  13825 ft
16:54 16:56   2000 ft →   6000 ft
17:01 17:07   6000 ft →  18000 ft
17:27 17:31   1975 ft →   6000 ft
17:35 17:37   6000 ft →   8999 ft
17:39 17:41   8999 ft →  10000 ft
17:46 17:48  10000 ft →  11000 ft
18:16 18:18   2000 ft →   6000 ft
18:22 18:24   6000 ft →   8999 ft
18:28 18:30   8999 ft →  13999 ft
19:12 19:15   1975 ft →   6000 ft
19:19 19:22   6025 ft →  14025 ft
19:49 19:50   1950 ft →   2800 ft
19:51 19:53   3050 ft →   6000 ft
19:59 20:01   6000 ft →   8999 ft
```

<!-- /output -->

The climbs and descents on a map:

```python
phases = belevingsvlucht.phases()
m = belevingsvlucht.map_leaflet(zoom=8)
for phase, color in [("CLIMB", "#f58518"), ("DESCENT", "#54a24b")]:
    m.add(phases.query(f"phase == '{phase}'").split("1 min"), color=color)
m
```

<!-- style {"layers": [{"name": "belevingsvlucht", "weight": 1.5}, {"name": "climb", "weight": 3}, {"name": "descent", "weight": 3}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/flight-phases-7.json"></div>
<!-- /output -->

Phases combine with other methods. The intersection operator `&` returns
the part of a trajectory belonging to both its operands: here, the part of
the first climb during the take-off from Amsterdam (see
[runway detection](runway-detection.md)):

```python
takeoff = belevingsvlucht.next('takeoff("EHAM")')
print((takeoff & climbs.next()).duration)
```

<!-- output -->

```text
0 days 00:00:23
```

<!-- /output -->

The take-off segment, from 300 ft to 1,250 ft, lies entirely within the
first climb, which goes on up to 11,000 ft.

## How phases are labelled

The trajectory is cut in time windows of one minute (`twindow=60`, in
seconds). In each window, the mean altitude, ground speed and vertical rate
are compared with fuzzy sets: an altitude is _on the ground_, _low_ or
_high_; a vertical rate is _negative_, _zero_ or _positive_; a speed is
_low_, _medium_ or _high_.

A fuzzy set replaces a hard threshold with a degree of membership between 0
and 1. With a threshold, 9,999 ft would be low and 10,001 ft high; with
fuzzy sets, 15,000 ft is low to a degree of 0.88 and high to a degree of
0.61. The membership functions of OpenAP:

```python
import numpy as np
import pandas as pd
from openap.phase import FlightPhase

fp = FlightPhase()
sets = [
    ("altitude (in ft)", "ground", fp.alt_range, fp.alt_gnd),
    ("altitude (in ft)", "low", fp.alt_range, fp.alt_lo),
    ("altitude (in ft)", "high", fp.alt_range, fp.alt_hi),
    ("vertical rate (in ft/min)", "negative", fp.roc_range, fp.roc_minus),
    ("vertical rate (in ft/min)", "zero", fp.roc_range, fp.roc_zero),
    ("vertical rate (in ft/min)", "positive", fp.roc_range, fp.roc_plus),
    ("ground speed (in kts)", "low", fp.spd_range, fp.spd_lo),
    ("ground speed (in kts)", "medium", fp.spd_range, fp.spd_md),
    ("ground speed (in kts)", "high", fp.spd_range, fp.spd_hi),
]

def function(variable, name, x, y):
    idx = np.linspace(0, len(x) - 1, 500).astype(int)  # enough to draw it
    return pd.DataFrame(
        {"variable": variable, "set": name, "value": x[idx], "membership": y[idx]}
    )

data = pd.concat(function(*elt) for elt in sets)

alt.Chart(data).mark_line().encode(
    alt.X("value:Q").title(None),
    alt.Y("membership:Q").title(None),
    alt.Color("set:N")
    .scale(
        domain=["ground", "negative", "low", "zero", "medium", "positive", "high"],
        range=["#bab0ac", "#54a24b", "#4c78a8", "#b279a2", "#f58518", "#f58518", "#e45756"],
    )
    .title("fuzzy set"),
).properties(width=450, height=90).facet(
    row=alt.Row("variable:N", sort=[v for v, *_ in sets[::3]]).title(None)
).resolve_scale(x="independent")
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/flight-phases-9.json"></div>
<!-- /output -->

Five rules combine the sets. The degree of a rule is the smallest degree of
its conditions (a fuzzy _and_):

| phase     | altitude  | vertical rate | speed  |
| --------- | --------- | ------------- | ------ |
| `GROUND`  | on ground | zero          | low    |
| `CLIMB`   | low       | positive      | medium |
| `DESCENT` | low       | negative      | medium |
| `CRUISE`  | high      | zero          | high   |
| `LEVEL`   | low       | zero          | medium |

The rule with the highest degree gives its label to all the points of the
window. The last window of the trajectory, often incomplete, keeps the
label `NA`.

For instance, one minute of the test flight above, at 15:24:

```python
from openap.extra import fuzzy

window = belevingsvlucht.between("2018-05-30 15:24", "2018-05-30 15:25")
altitude, speed, vrate = window.data[
    ["altitude", "groundspeed", "vertical_rate"]
].mean()
print(f"{altitude:.0f} ft, {speed:.0f} kts, {vrate:.0f} ft/min")

def degree(x, membership, value):
    return fuzzy.interp_membership(x, membership, value)

alt_ = {
    "ground": degree(fp.alt_range, fp.alt_gnd, altitude),
    "low": degree(fp.alt_range, fp.alt_lo, altitude),
    "high": degree(fp.alt_range, fp.alt_hi, altitude),
}
roc = {
    "zero": degree(fp.roc_range, fp.roc_zero, vrate),
    "positive": degree(fp.roc_range, fp.roc_plus, vrate),
    "negative": degree(fp.roc_range, fp.roc_minus, vrate),
}
spd = {
    "low": degree(fp.spd_range, fp.spd_lo, speed),
    "medium": degree(fp.spd_range, fp.spd_md, speed),
    "high": degree(fp.spd_range, fp.spd_hi, speed),
}
rules = {
    "GROUND": (alt_["ground"], roc["zero"], spd["low"]),
    "CLIMB": (alt_["low"], roc["positive"], spd["medium"]),
    "DESCENT": (alt_["low"], roc["negative"], spd["medium"]),
    "CRUISE": (alt_["high"], roc["zero"], spd["high"]),
    "LEVEL": (alt_["low"], roc["zero"], spd["medium"]),
}
for phase, degrees in rules.items():
    print(f"{phase:<8}", " ".join(f"{d:.2f}" for d in degrees), f"→ {min(degrees):.2f}")
```

<!-- output -->

```text
5779 ft, 242 kts, 793 ft/min
GROUND   0.00 0.00 0.00 → 0.00
CLIMB    0.91 0.91 0.85 → 0.85
DESCENT  0.91 0.00 0.85 → 0.00
CRUISE   0.34 0.00 0.00 → 0.00
LEVEL    0.91 0.00 0.85 → 0.00
```

<!-- /output -->

Only the climb rule is active, with a degree of 0.85: the window is labelled
`CLIMB`. OpenAP aggregates the rules and defuzzifies the result, which,
with one active rule, amounts to taking the rule with the highest degree.
