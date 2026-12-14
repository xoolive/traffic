"""Generate the static figures used by the trajectory filtering guide.

Run from the repository root with:

    uv run --no-sync docs-new/tools/generate_filtering_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from cartes.crs import EuroPP

import numpy as np
from traffic.algorithms.filters.consistency import FilterConsistency
from traffic.algorithms.filters.ekf import EKF
from traffic.algorithms.filters.kalman import (
    KalmanFilter6D,
    KalmanSmoother6D,
    grid_convergence,
)
from traffic.data.samples import full_flight_short, noisy_landing

OUTPUT_DIR = Path(__file__).parents[1] / "docs" / "assets" / "images"
RAW = dict(color="#9e9e9e", marker=".", ms=3, ls="none", label="measurements")
COLORS = {
    "KalmanFilter6D": "#e8710a",
    "KalmanSmoother6D": "#1a73e8",
    "EKF": "#12b5cb",
}


def minutes(flight):
    t = flight.data.timestamp
    return (t - t.iloc[0]).dt.total_seconds() / 60


def comparison_figure() -> None:
    flight = noisy_landing.compute_xy(EuroPP())
    t = minutes(flight)
    filtered = {
        '"default"': flight.filter("default"),
        '"aggressive"': flight.filter("aggressive"),
        "FilterConsistency()": flight.filter(FilterConsistency()),
        "KalmanSmoother6D()": flight.filter(KalmanSmoother6D()),
    }
    features = [
        ("altitude", "ft"),
        ("groundspeed", "kts"),
        ("track", "°"),
        ("vertical_rate", "ft/min"),
    ]
    fig, axes = plt.subplots(
        len(features),
        len(filtered),
        figsize=(16, 10),
        layout="constrained",
        sharex=True,
        sharey="row",
    )
    for col, (name, result) in enumerate(filtered.items()):
        axes[0, col].set_title(
            f"filter({name})", loc="left", family="monospace"
        )
        for row, (feature, unit) in enumerate(features):
            ax = axes[row, col]
            raw = flight.data[feature].astype(float)
            ax.plot(t, raw, **RAW)
            ax.plot(t, result.data[feature], color=COLORS["KalmanSmoother6D"])
            low, high = raw.quantile([0.01, 0.99])
            margin = 0.15 * (high - low)
            ax.set_ylim(low - margin, high + margin)
            if col == 0:
                ax.set_ylabel(f"{feature} ({unit})")
    for ax in axes[-1]:
        ax.set_xlabel("time (min)")
    fig.savefig(OUTPUT_DIR / "filtering-comparison.png", dpi=100)
    plt.close(fig)


def landing_figure() -> None:
    flight = noisy_landing.compute_xy(EuroPP())
    filtered = flight.filter(KalmanSmoother6D())
    t = minutes(flight)
    color = COLORS["KalmanSmoother6D"]

    fig = plt.figure(figsize=(12, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[0.7, 1.4])
    ax_map = fig.add_subplot(grid[:, 0])
    ax_gs = fig.add_subplot(grid[0, 1])
    ax_track = fig.add_subplot(grid[1, 1], sharex=ax_gs)

    x0, y0 = flight.data.x.iloc[-1], flight.data.y.iloc[-1]
    ax_map.plot((flight.data.x - x0) / 1e3, (flight.data.y - y0) / 1e3, **RAW)
    ax_map.plot(
        (filtered.data.x - x0) / 1e3,
        (filtered.data.y - y0) / 1e3,
        color=color,
        lw=1.2,
        label="KalmanSmoother6D",
    )
    ax_map.set_aspect(1)
    ax_map.set_xlabel("x (km)")
    ax_map.set_ylabel("y (km)")
    ax_map.legend(loc="upper left")

    for ax, column, unit in [
        (ax_gs, "groundspeed", "kts"),
        (ax_track, "track", "°"),
    ]:
        raw = flight.data[column].astype(float)
        ax.plot(t, raw, **RAW)
        ax.plot(t, filtered.data[column], color=color, lw=1.2)
        low, high = raw.quantile([0.01, 0.99])
        margin = 0.15 * (high - low)
        ax.set_ylim(low - margin, high + margin)
        ax.set_ylabel(f"{column} ({unit})")
    ax_track.set_xlabel("time (min)")
    plt.setp(ax_gs.get_xticklabels(), visible=False)

    fig.savefig(OUTPUT_DIR / "kalman-landing.png", dpi=110)
    plt.close(fig)


def airborne():
    flight = (
        full_flight_short.compute_xy(EuroPP())
        .query('bds in ["05", "09"]')
        .resample("1s")
    )
    columns = ["x", "y", "altitude", "groundspeed", "track", "vertical_rate"]
    return flight.assign(
        **{column: flight.data[column].astype(float) for column in columns}
    )


def outliers_figure() -> None:
    flight = airborne()
    rng = np.random.default_rng(1)
    altitude = flight.data.altitude.to_numpy().copy()
    spikes = rng.choice(len(altitude), 30, replace=False)
    altitude[spikes] += 5000
    noisy = flight.assign(altitude=altitude)
    t = minutes(noisy)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4), layout="constrained", sharey=True
    )
    for ax, window in zip(axes, [(0, t.max()), (13, 19)]):
        mask = (t >= window[0]) & (t <= window[1])
        ax.plot(t[mask], noisy.data.altitude[mask], **RAW)
        for name, filter_ in [
            ("KalmanFilter6D", KalmanFilter6D()),
            ("KalmanSmoother6D", KalmanSmoother6D()),
        ]:
            result = noisy.filter(filter_)
            ax.plot(
                t[mask],
                result.data.altitude[mask],
                color=COLORS[name],
                lw=1.2,
                label=name,
            )
        ax.set_xlabel("time (min)")
    axes[0].set_ylabel("altitude (ft)")
    axes[0].set_ylim(-500, flight.data.altitude.max() + 6500)
    axes[0].legend(loc="upper left")
    axes[1].set_title("zoom", loc="left")
    fig.savefig(OUTPUT_DIR / "kalman-outliers.png", dpi=110)
    plt.close(fig)


def convergence_figure() -> None:
    flight = airborne()
    convergence = grid_convergence(flight.data)
    dx = np.gradient(flight.data.x.to_numpy(), 1.0)
    dy = np.gradient(flight.data.y.to_numpy(), 1.0)
    grid_bearing = np.degrees(np.arctan2(dx, dy))
    gap = (grid_bearing - flight.data.track + 180) % 360 - 180
    t = minutes(flight)

    fig, ax = plt.subplots(figsize=(12, 3.5), layout="constrained")
    ax.plot(t, gap.rolling(15, center=True).median(), **RAW)
    ax.plot(t, convergence, color=COLORS["KalmanSmoother6D"], lw=1.5)
    ax.annotate(
        "bearing of the projected positions - ADS-B track",
        (0.01, 0.9),
        xycoords="axes fraction",
        color=RAW["color"],
    )
    ax.annotate(
        "grid_convergence()",
        (0.01, 0.78),
        xycoords="axes fraction",
        color=COLORS["KalmanSmoother6D"],
    )
    ax.set_ylim(0, 10)
    ax.set_xlabel("time (min)")
    ax.set_ylabel("angle (°)")
    fig.savefig(OUTPUT_DIR / "kalman-convergence.png", dpi=110)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison_figure()
    landing_figure()
    outliers_figure()
    convergence_figure()
    flight = airborne()
    for name, filter_ in [
        ("KalmanFilter6D", KalmanFilter6D()),
        ("KalmanSmoother6D", KalmanSmoother6D()),
        ("EKF", EKF()),
    ]:
        result = flight.filter(filter_)
        error = np.hypot(
            result.data.x - flight.data.x, result.data.y - flight.data.y
        )
        print(f"{name}: median distance to measurements {error.median():.1f} m")


if __name__ == "__main__":
    main()
