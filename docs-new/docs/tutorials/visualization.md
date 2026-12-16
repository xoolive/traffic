# Data visualization

The `traffic` library offers facilities to leverage the power of common
visualization renderers including Matplotlib and Altair.

## Physical time series

With Matplotlib, the optional `traffic` style context provides a convenient
initial stylesheet:

```python
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from traffic.data.samples import belevingsvlucht, quickstart
```

```python
with plt.style.context("traffic"):
    fig, ax = plt.subplots(figsize=(10, 7))
    (
        belevingsvlucht
        .between("2018-05-30 19:00", "2018-05-30 20:00")
        .plot_time(
            ax=ax,
            y=["altitude", "groundspeed"],
            secondary_y=["groundspeed"],
        )
    )
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=0)
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
```

<!-- output -->

![Output of the code above](../assets/images/visualization-2.png)

<!-- /output -->

The `Flight.chart()` method triggers an initial Altair representation that can
be refined. For example, with the following subset of trajectories:

```python
subset = quickstart[["TVF22LK", "EJU53MF", "TVF51HP", "TVF78YY", "VLG8030"]]
subset = subset.query("altitude.isnull() or altitude < 20000")
subset[0].chart()
```

<!-- output -->
<div class="vega-chart" data-src="../../assets/charts/visualization-3.json"></div>
<!-- /output -->

Even a simple visualization without a physical feature on the y-axis can be
meaningful. The following option helps show when aircraft are airborne:

```python
import altair as alt

alt.data_transformers.disable_max_rows()

alt.layer(
    *(
        flight.chart().encode(
            alt.Y("callsign", sort="x", title=None),
            alt.Color("callsign", legend=None),
        )
        for flight in subset
    )
).configure_line(strokeWidth=4)
```

<!-- output -->
<div class="vega-chart" data-src="../../assets/charts/visualization-4.json"></div>
<!-- /output -->

The y-axis is more often used for physical quantities such as altitude or
groundspeed.

```python
alt.layer(
    *(
        flight.chart().encode(
            alt.Y("altitude"),
            alt.Color("callsign"),
        )
        for flight in subset
    )
)
```

<!-- output -->
<div class="vega-chart" data-src="../../assets/charts/visualization-5.json"></div>
<!-- /output -->

Simple plots are useful by default, and you can still refine them further. For
advanced Altair usage, see the [Altair documentation](https://altair-viz.github.io/).

```python
chart = (
    alt.layer(
        *(
            flight.chart().encode(
                alt.X(
                    "utcdayhoursminutesseconds(timestamp)",
                    axis=alt.Axis(format="%H:%M"),
                    title=None,
                ),
                alt.Y("altitude", title=None, scale=alt.Scale(domain=(0, 18000))),
                alt.Color("callsign"),
            )
            for flight in subset
        )
    )
    .properties(title="altitude (in ft)")
    .configure_legend(orient="bottom")
    .configure_title(anchor="start", fontSize=16)
)
chart
```

<!-- output -->
<div class="vega-chart" data-src="../../assets/charts/visualization-6.json"></div>
<!-- /output -->

## Making maps

Maps are also available with Matplotlib, Altair, and
[ipyleaflet](https://ipyleaflet.readthedocs.io/) widgets.

With Matplotlib, you need to specify a projection for your axis system.
Projections can be provided by [cartes](https://cartes-viz.github.io/projections.html)
on top of [Cartopy](https://scitools.org.uk/cartopy/docs/latest/reference/projections.html).
Here, Lambert93 is used because it is a standard projection in France.

All traffic objects that can be represented on a map expose a `.plot()` method.

```python
from cartes.crs import Lambert93
from traffic.data import airports

with plt.style.context("traffic"):
    fig, ax = plt.subplots(subplot_kw=dict(projection=Lambert93()))

    airports["LFPO"].plot(ax, footprint=False, runways=dict(linewidth=1))
    for flight in subset:
        flight.plot(ax, linewidth=2)

    ax.set_title("Landing trajectories at Paris-Orly airport")
```

<!-- output -->

![Output of the code above](../assets/images/visualization-7.png)

<!-- /output -->

With Altair, the entry point is usually `.geoencode()`.

```python
chart = (
    alt.layer(*(flight.geoencode().encode(alt.Color("callsign:N")) for flight in subset))
    .properties(title="Landing trajectories at Paris-Orly airport")
    .configure_legend(orient="bottom")
    .configure_view(stroke=None)
    .configure_title(anchor="start", fontSize=16)
)
chart
```

<!-- output -->
<div class="vega-chart" data-src="../../assets/charts/visualization-8.json"></div>
<!-- /output -->

For quick interactive representations with a few elements, the Leaflet widget
is a good option:

```python
subset.map_leaflet(zoom=8)
```

<!-- output -->
<div class="leaflet-map" data-src="../../assets/maps/visualization-9.json"></div>
<!-- /output -->

---

<nav class="tutorial-nav" aria-label="Tutorial navigation">
  <a class="prev-link" href="/tutorials/quickstart/"><- Flight and Traffic objects</a>
  <a class="next-link" href="/tutorials/patterns/">Landing patterns -></a>
</nav>
