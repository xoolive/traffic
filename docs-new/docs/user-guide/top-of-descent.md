# Top of descent

The top of descent is the point where an aircraft leaves its cruise altitude
for the approach. From there, it can ideally descend with the engines close
to idle until the final approach: a _continuous descent_. In practice, air
traffic control often stops the descent at intermediate altitudes. Level flight
at low altitude needs more thrust, hence more fuel, and makes more noise.

[`Flight.descent()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.descent)
returns the part of a trajectory from the top of descent, and
[`Flight.continuous_descent()`](../reference/api/traffic.core.flight.md#traffic.core.flight.Flight.continuous_descent)
tells whether this descent is continuous.

!!! note "Reference"

    The definitions of the top of descent and of the end of the descent, and
    the share of the time in level flight, follow the methodology of the
    Performance Review Unit of EUROCONTROL:

    Sam Peeters and Guglielmo Guastalla. **Analysis of vertical flight
    efficiency during climb and descent.** EUROCONTROL, edition 00-04
    (submitted for consultation), 2017.
    [PDF](https://ansperformance.eu/references/library/vertical-flight-efficiency-during-climb-and-descent_consultation.pdf)

## The descent of a flight

[`af279`](sample-trajectories.md) is a flight from Tokyo Haneda to Paris
Charles de Gaulle, recorded on board. Its descent starts more than 13 hours
after the first point of the trajectory:

```python
from traffic.data.samples import af279

descent = af279.descent("LFPG")
print(f"top of descent: {descent.start:%H:%M}, {descent.altitude_max:.0f} ft")
print(f"end of descent: {descent.stop:%H:%M}, {descent.altitude_min:.0f} ft")
```

<!-- output -->
```text
top of descent: 03:53, 37950 ft
end of descent: 04:24, 2200 ft
```
<!-- /output -->

The descent has a `phase` column (see [flight phases](flight-phases.md)).
On top of the last hour of the flight, in grey:

```python
import altair as alt

domain = ["DESCENT", "LEVEL"]
palette = ["#54a24b", "#b279a2"]

x = alt.X("utchoursminutesseconds(timestamp):T").axis(format="%H:%M").title(None)
y = alt.Y("altitude").title("altitude (in ft)")
last_hour = af279.last("1h").resample("10s").chart().encode(x, y)
phases = descent.resample("10s").chart().encode(
    x, y, alt.Color("phase").scale(domain=domain, range=palette)
)
alt.layer(
    last_hour.mark_line(color="#bab0ac"), phases.mark_circle(size=20)
).properties(width=500)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/top-of-descent-2.json"></div>
<!-- /output -->

```python
m = af279.last("1h").map_leaflet(airport="LFPG", zoom=7, center=(49.8, 4))
m.add(descent, color="#54a24b")
m
```

<!-- style {"layers": [{"name": "LFPG"}, {"name": "last hour", "color": "#79706e", "weight": 1.5}, {"name": "descent", "weight": 3}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/top-of-descent-3.json"></div>
<!-- /output -->

## Continuous descents

`continuous_descent()` compares the time in level flight with the duration of
the descent, and returns `True` below `ratio_threshold`, 5% by default.
[`level_ratio()`](../reference/api/traffic.algorithms.navigation.md#traffic.algorithms.navigation.descent.level_ratio)
returns the share itself. Three long-haul flights, of which only the last one descends
continuously:

```python
import pandas as pd
from traffic.algorithms.navigation.descent import level_ratio
from traffic.data import airports
from traffic.data.samples import af162, af333

descents = {
    "af162": af162.descent("RJTT"),
    "af279": af279.descent("LFPG"),
    "af333": af333.descent("LFPG"),
}


def summary(name, descent, airport):
    distance = descent.distance(airports[airport]).data.distance
    return {
        "flight": name,
        "airport": airport,
        "top of descent": f"{descent.start:%H:%M}",
        "distance (NM)": round(distance.iloc[0]),
        "duration (min)": round(descent.duration.total_seconds() / 60),
        "level flight": f"{level_ratio(descent):.1%}",
    }


pd.DataFrame(
    summary(name, descent, airport)
    for (name, descent), airport in zip(descents.items(), ["RJTT", "LFPG", "LFPG"])
)
```

<!-- output -->
<div class="dataframe" markdown>

| flight | airport | top of descent | distance (NM) | duration (min) | level flight |
| --- | --- | --- | ---: | ---: | --- |
| `af162` | `RJTT` | `01:49` | 154 | 40 | `16.8%` |
| `af279` | `LFPG` | `03:53` | 126 | 31 | `12.9%` |
| `af333` | `LFPG` | `02:35` | 175 | 36 | `4.6%` |

</div>
<!-- /output -->

The level segments, in purple, along the three descents:

```python
data = pd.concat(
    descent.resample("10s").data.assign(
        flight=name,
        minutes=lambda df: (df.timestamp - df.timestamp.min())
        / pd.Timedelta("1 min"),
        level=lambda df: df.phase.isin(["LEVEL", "CRUISE"]),
    )
    for name, descent in descents.items()
)

alt.Chart(data).mark_circle(size=15).encode(
    alt.X("minutes:Q").title("minutes after the top of descent"),
    alt.Y("altitude:Q").title("altitude (in ft)"),
    alt.Color("level:N").scale(domain=[False, True], range=palette).legend(None),
).properties(width=180, height=180).facet(
    alt.Column("flight:N").title(None).header(labelAnchor="end")
)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/top-of-descent-5.json"></div>
<!-- /output -->

## Many flights

On a `Traffic`, `continuous_descent()` selects the flights with a continuous
descent. The trajectories of the
[`landing_zurich_2019`](../reference/api/traffic.data.datasets.md) dataset
start around Zurich airport, most of them after the top of descent: the
result is about the last part of the descent only. One week in October:

```python
from traffic.data.datasets import landing_zurich_2019

subset = landing_zurich_2019.between("2019-10-09", "2019-10-16")
descents = subset.descent("LSZH").eval(max_workers=8)
```

<!-- no output -->

```python
data = pd.DataFrame(
    {"runway": flight.runway_max, "level": level_ratio(flight)}
    for flight in descents
).query("runway in ['14', '28', '34']")
data.groupby("runway", as_index=False).agg(
    flights=("level", "size"),
    median=("level", lambda level: f"{level.median():.1%}"),
    continuous=("level", lambda level: f"{(level < 0.05).mean():.0%}"),
)
```

<!-- output -->
<div class="dataframe" markdown>

| runway | flights | median | continuous |
| --- | ---: | --- | --- |
| `14` | 1653 | `7.3%` | `43%` |
| `28` | 659 | `7.2%` | `41%` |
| `34` | 155 | `5.8%` | `47%` |

</div>
<!-- /output -->

```python
alt.Chart(data).mark_bar().encode(
    alt.X("level:Q", bin=alt.Bin(step=0.05))
    .axis(format="%", values=[0, 0.2, 0.4, 0.6])
    .title("share of level flight"),
    alt.Y("count()").title("number of flights"),
).properties(width=180, height=150).facet(
    alt.Column("runway:N").title(None)
).resolve_scale(y="independent")
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/top-of-descent-8.json"></div>
<!-- /output -->

## How the descent is found

[`DescentDetection`](../reference/api/traffic.algorithms.navigation.md#traffic.algorithms.navigation.descent.DescentDetection)
works backwards from the landing:

1. The **landing** is the last segment aligned with a runway of the airport
   (see [runway detection](runway-detection.md)) which is not followed by a
   climb of about 1000 ft or more: [go-arounds](go-around.md) and low approaches
   are ignored.
2. The **end of the descent** is 1800 ft above the airport. Below, aircraft are
   usually established on the ILS, and the data may be missing.
3. The **top of descent** is where the aircraft leaves its highest altitude
   within 200 nautical miles of the airport, after the last climb. If it then
   flies level for more than five minutes, above 90% of this altitude, it is
   still in cruise, at a lower level: the top of descent is at the end of this
   segment.

The descent of `af162` starts at 01:49, not an hour and a half earlier, when the
aircraft descends from 39,100 to 33,100 ft, before it climbs to 41,000 ft.

The time in level flight comes from the [flight phases](flight-phases.md), on
windows of 20 seconds: points labelled `LEVEL`, or `CRUISE` at high altitude. At
low altitude, the limit between `LEVEL` and `DESCENT` is a vertical rate of about
220 ft/min. EUROCONTROL sets it to 300 ft/min, on the differences of altitude in
a rolling window. The vertical rate is more robust with ADS-B data: when no
altitude is received, the last value may be repeated for a while, which looks
like a level segment.

## Limits

- The trajectory should start before the top of descent. If not, the descent
  starts with the first point labelled `DESCENT`.
- After a go-around, only the last approach counts: the descent starts from the
  altitude reached after the go-around, and may be continuous. There is no
  descent (`None`) if this altitude is less than 1800 ft above the airport.
- Level segments shorter than two windows (40 seconds) may be missed, and longer
  windows miss more of them: with `continuous_descent(airport, twindow=60)`, the
  default value of `phases()`, more flights look continuous, although not every
  one (`af333` goes from 4.6% to 5.6%).
- The trajectory should contain a single arrival at the airport. If there are
  several, the descent is the one before the last landing.
- Wrong positions should be [filtered](filtering.md) first: a single point more
  than 200 nautical miles away cuts the descent.
- The altitude, the vertical rate and the ground speed are all needed. Trajectories
  made of raw messages, such as the [`af7402`](sample-trajectories.md) sample, must
  be [resampled](resampling.md) first: `af7402.resample("1s").descent("LFBO")`.
- `descent()` returns `None`, and `continuous_descent()` returns `False`, if no
  segment is aligned with a runway of the airport, for example after a visual
  approach with a short final.

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/top-of-descent.md
-->
