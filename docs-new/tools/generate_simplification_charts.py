"""Generate the Altair charts used by the simplification, resampling and
interpolation guides.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_simplification_charts.py

Charts are saved as Vega-Lite specifications, rendered in the page by
vega-embed.
"""

from pathlib import Path

import altair as alt

import pandas as pd
from traffic.core import Flight
from traffic.data.samples import elal747, quickstart, texas_longhorn

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "charts"

TIME = alt.X(
    "utcyearmonthdatehoursminutesseconds(timestamp):T",
    axis=alt.Axis(format="%H:%M", title=None),
)


def frame(flight: Flight, name: str, *columns: str) -> pd.DataFrame:
    return flight.data[["timestamp", *columns]].assign(name=name)


def save(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a compact Vega-Lite specification."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(chart.to_json(indent=None) + "\n")
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


def track_map(
    data: pd.DataFrame,
    title: str,
    domain: list[str],
    points: bool = True,
) -> alt.LayerChart:
    """Lines of longitude/latitude on a Mercator projection."""
    color = alt.Color(
        "name:N",
        scale=alt.Scale(domain=domain),
        legend=alt.Legend(title=title, orient="bottom"),
    )
    base = alt.Chart(data).encode(
        alt.Longitude("longitude:Q"),
        alt.Latitude("latitude:Q"),
        alt.Order("timestamp:T"),
        color,
        detail="name:N",
    )
    layers = [base.mark_line(strokeWidth=1.5)]
    if points:
        layers.append(
            base.transform_filter(f"datum.name != '{domain[0]}'").mark_circle(
                size=25
            )
        )
    return (
        alt.layer(*layers).project("mercator").properties(width=600, height=400)
    )


# -- Simplification --


def simplification_map() -> alt.LayerChart:
    data = pd.concat(
        [
            frame(texas_longhorn, "original", "latitude", "longitude"),
            frame(
                texas_longhorn.simplify(1e3),
                "simplify(1e3)",
                "latitude",
                "longitude",
            ),
            frame(
                texas_longhorn.simplify(1e4),
                "simplify(1e4)",
                "latitude",
                "longitude",
            ),
        ]
    )
    return track_map(
        data, "Trajectory", ["original", "simplify(1e3)", "simplify(1e4)"]
    )


def simplification_altitude() -> alt.VConcatChart:
    original = frame(texas_longhorn, "original", "altitude")
    color = alt.Color(
        "name:N",
        scale=alt.Scale(domain=["original", "simplify (2D)", "simplify (3D)"]),
        legend=alt.Legend(title="Simplification", orient="bottom"),
    )
    y = alt.Y("altitude:Q", title="altitude (in ft)")

    def panel(simplified: Flight, name: str) -> alt.LayerChart:
        data = pd.concat([original, frame(simplified, name, "altitude")])
        return (
            alt.Chart(data)
            .mark_line()
            .encode(TIME, y, color)
            .properties(width=600, height=180)
        )

    return alt.vconcat(
        panel(texas_longhorn.simplify(1e4), "simplify (2D)"),
        panel(
            texas_longhorn.simplify(1e4, altitude="altitude", z_factor=30.48),
            "simplify (3D)",
        ),
    )


# -- Resampling --


def resampling_altitude() -> alt.VConcatChart:
    flight = texas_longhorn
    original = frame(flight, "original", "altitude")
    color = alt.Color(
        "name:N",
        scale=alt.Scale(
            domain=["original", "resample('1 min')", "resample('5 min')"]
        ),
        legend=alt.Legend(title="Resampling", orient="bottom"),
    )
    y = alt.Y("altitude:Q", title="altitude (in ft)")

    def panel(rule: str) -> alt.LayerChart:
        name = f"resample('{rule}')"
        resampled = frame(flight.resample(rule), name, "altitude")
        data = pd.concat([original, resampled])
        return (
            alt.layer(
                alt.Chart(data).mark_line().encode(TIME, y, color),
                alt.Chart(resampled)
                .mark_circle(size=20)
                .encode(TIME, y, color),
            )
        ).properties(width=600, height=180)

    return alt.vconcat(panel("1 min"), panel("5 min"))


def resampling_landing() -> alt.LayerChart:
    landing = (
        quickstart.assign_id()
        .next("aligned_on_ils('LFPO')")
        .cumulative_distance(reverse=True)
        .query("cumdist < 10")
        .resample(30)
        .eval()
    )
    data = landing.data[["flight_id", "timestamp", "cumdist", "altitude"]]
    base = alt.Chart(data).encode(
        alt.X(
            "cumdist:Q",
            scale=alt.Scale(reverse=True),
            title="distance to the runway threshold (in nm)",
        ),
        alt.Y(
            "altitude:Q",
            scale=alt.Scale(domain=(0, 4000)),
            title="altitude (in ft)",
        ),
        alt.Detail("flight_id:N"),
        alt.Order("timestamp:T"),
    )
    return alt.layer(
        base.mark_line(color="#4c78a8", opacity=0.6),
        base.mark_circle(color="#f58518", size=20),
    ).properties(width=600, height=280)


# -- Interpolation --


LEVEL_OFF_GAP = (
    pd.Timestamp("2021-10-07 12:15:16Z"),
    pd.Timestamp("2021-10-07 12:16:16Z"),
)


def level_off() -> tuple[Flight, Flight]:
    """MSR799 levels off near 11,000 ft: the reports are removed between
    12:15:16 and 12:16:16 (see issue #579)."""
    flight = quickstart["MSR799"]
    assert flight is not None
    start, stop = LEVEL_OFF_GAP
    timestamp = flight.data.timestamp
    with_gap = Flight(flight.data[(timestamp <= start) | (timestamp >= stop)])
    return flight, with_gap


def resampling_gap() -> alt.VConcatChart:
    flight, with_gap = level_off()
    window = (
        pd.Timestamp("2021-10-07 12:14:30Z"),
        pd.Timestamp("2021-10-07 12:17:00Z"),
    )

    def cut(f: Flight, name: str) -> pd.DataFrame:
        data = frame(f, name, "altitude")
        return data[data.timestamp.between(*window)]

    removed = cut(flight, "removed reports")
    removed = removed[
        removed.timestamp.between(*LEVEL_OFF_GAP, inclusive="neither")
    ]
    domain = ["removed reports", "resampled"]
    color = alt.Color(
        "name:N",
        title=None,
        scale=alt.Scale(domain=domain, range=["#bab0ac", "#4c78a8"]),
        legend=alt.Legend(orient="bottom"),
    )
    x = alt.X(
        "timestamp:T",
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%H:%M:%S", title="time (UTC)"),
    )
    y = alt.Y(
        "altitude:Q", title="altitude (in ft)", scale=alt.Scale(zero=False)
    )
    band = (
        alt.Chart(
            pd.DataFrame(
                {"start": [LEVEL_OFF_GAP[0]], "stop": [LEVEL_OFF_GAP[1]]}
            )
        )
        .mark_rect(opacity=0.12, color="#888")
        .encode(
            alt.X("start:T", scale=alt.Scale(type="utc")),
            x2="stop:T",
        )
    )

    def panel(resampled: Flight, title: str) -> alt.LayerChart:
        line = cut(resampled, "resampled")
        return alt.layer(
            band,
            alt.Chart(removed).mark_circle(size=20).encode(x, y, color),
            alt.Chart(line)
            .mark_line(point=alt.OverlayMarkDef(size=12))
            .encode(x, y, color),
        ).properties(width=620, height=180, title=title)

    return alt.vconcat(
        panel(with_gap.resample("1s"), 'resample("1s")'),
        panel(with_gap.resample("1s", how=None), 'resample("1s", how=None)'),
    ).configure_title(anchor="start", fontSize=14, font="monospace")


def gap() -> tuple[Flight, Flight]:
    flight = elal747
    t0 = flight.start + (flight.stop - flight.start) * 0.3
    t1 = flight.start + (flight.stop - flight.start) * 0.7
    timestamp = flight.data.timestamp
    with_gap = Flight(flight.data[(timestamp < t0) | (timestamp > t1)])
    return flight, with_gap


def interpolation_gap() -> alt.LayerChart:
    flight, with_gap = gap()
    data = pd.concat(
        [
            frame(flight, "actual trajectory", "latitude", "longitude"),
            frame(
                with_gap.resample("1 min"),
                "resample('1 min')",
                "latitude",
                "longitude",
            ),
        ]
    )
    return track_map(
        data,
        "Trajectory",
        ["actual trajectory", "resample('1 min')"],
        points=False,
    )


def interpolation_great_circle() -> alt.LayerChart:
    paris_new_york = Flight(
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2024-06-01 10:00Z", "2024-06-01 18:00Z"]
                ),
                "icao24": "000000",
                "callsign": "EXAMPLE",
                "latitude": [49.0097, 40.6413],
                "longitude": [2.5479, -73.7781],
                "altitude": [35000.0, 35000.0],
            }
        )
    )
    data = pd.concat(
        [
            frame(
                paris_new_york.resample("5 min"),
                "linear (latitude, longitude)",
                "latitude",
                "longitude",
            ),
            frame(
                paris_new_york.resample("5 min", projection="lcc"),
                "projection='lcc'",
                "latitude",
                "longitude",
            ),
        ]
    )
    color = alt.Color(
        "name:N",
        legend=alt.Legend(title="Interpolation", orient="bottom"),
    )
    lines = (
        alt.Chart(data)
        .mark_line(strokeWidth=2)
        .encode(
            alt.Longitude("longitude:Q"),
            alt.Latitude("latitude:Q"),
            alt.Order("timestamp:T"),
            color,
            detail="name:N",
        )
    )
    countries = alt.topo_feature(
        "https://cdn.jsdelivr.net/npm/vega-datasets@2/data/world-110m.json",
        "countries",
    )
    land = alt.Chart(countries).mark_geoshape(
        fill="#e0e0e0", stroke="#bdbdbd", strokeWidth=0.5
    )
    graticule = alt.Chart(alt.graticule(step=[10, 10])).mark_geoshape(
        stroke="#9e9e9e", strokeWidth=0.5, opacity=0.5, filled=False
    )
    # great circles are straight lines on a gnomonic projection
    return (
        alt.layer(land, graticule, lines)
        .project("gnomonic", rotate=[35, -50, 0], scale=600)
        .properties(width=600, height=350)
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save(simplification_map(), "simplification-map")
    save(simplification_altitude(), "simplification-altitude")
    save(resampling_altitude(), "resampling-altitude")
    save(resampling_landing(), "resampling-landing")
    save(resampling_gap(), "resampling-gap")
    save(interpolation_gap(), "interpolation-gap")
    save(interpolation_great_circle(), "interpolation-great-circle")


if __name__ == "__main__":
    main()
