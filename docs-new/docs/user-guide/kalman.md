# Kalman filtering

ADS-B trajectories contain noise, isolated outliers and missing values.
Positions, altitudes and velocities are broadcast in different messages, at
different rates, and are decoded independently. A Kalman filter combines all
of them with a motion model: each estimated point is consistent with the
measurements around it and with the way an aircraft can move.

`traffic` provides three filters, all used through `Flight.filter()`:

```python
from traffic.algorithms.filters.ekf import EKF
from traffic.algorithms.filters.kalman import KalmanFilter6D, KalmanSmoother6D
```

| Filter             | State                                             | Uses future points |
| ------------------ | ------------------------------------------------- | ------------------ |
| `KalmanFilter6D`   | x, y, altitude and their derivatives              | no                 |
| `KalmanSmoother6D` | x, y, altitude and their derivatives              | yes                |
| `EKF`              | x, y, altitude, track angle, speed, vertical rate | yes, by default    |

`KalmanFilter6D` only uses past measurements, so it can run on a live feed, but
it lags behind the aircraft in turns and accelerations. The smoothers estimate
each point from all measurements, before and after. Prefer them for analysis.

## Usage

The filters work on projected coordinates, so compute x and y first. Any
conformal projection is suitable; the example uses `EuroPP`.

```python
from cartes.crs import EuroPP
from traffic.data.samples import noisy_landing

flight = noisy_landing.compute_xy(EuroPP())
filtered = flight.filter(KalmanSmoother6D())
```

The filters need the `x`, `y`, `altitude`, `groundspeed`, `track` and
`vertical_rate` columns. They return the same flight with these columns
replaced by their estimates.

The time step between two points follows the timestamps, so the trajectory does
not need to be resampled. Missing values are not used. A flight decoded from raw
messages can therefore be filtered directly, with positions and velocities on
separate lines.

![Measurements and KalmanSmoother6D estimates on a noisy landing](../assets/images/kalman-landing.png)

The figure shows `noisy_landing`. The estimates follow the speed changes and the
turns, and isolated wrong measurements are ignored.

## Outliers

Each measurement is compared with the prediction of the filter. When the
difference exceeds `reject_sigma` standard deviations (3 by default), the
measurement is down-weighted rather than ignored. One outlier has little effect.
A lasting change, for instance after a gap in the data, still brings the filter
back to the measurements after a few points.

The comparison is made per group of measurements: horizontal position,
altitude, horizontal velocity and vertical rate. A wrong altitude does not
affect the horizontal position.

In the following figure, 5,000 ft are added to 30 random altitude
measurements. The filters ignore them.

![Altitude outliers ignored by the filters](../assets/images/kalman-outliers.png)

## Parameters

The filters have two kinds of parameters.

`acceleration_std` describes how the aircraft may move. Larger values follow
manoeuvres more closely, smaller values give smoother trajectories.

- For the 6D filters, it holds the standard deviations of the accelerations along
  the track, across the track and vertically, in m/s². The default is
  `(0.5, 3.0, 0.5)`: aircraft turn more often than they change speed.
- `EKF` uses `turn_rate_std` (in °/s) and an `acceleration_std` along the track
  and vertically.

`measurement_std` describes the noise on the measurements. It is estimated on
each trajectory by default: every feature is fitted locally by a quadratic
function of time, and the noise is the spread of the residuals. Give explicit
values when you know the quality of the source:

```python
KalmanSmoother6D(measurement_std=(15, 8, 1.5, 0.5))
```

These are the standard deviations on the horizontal position (m), the altitude
(m), the horizontal velocity (m/s) and the vertical rate (m/s).

## Projections and north

The ADS-B track angle is measured from true north. Projected coordinates follow
the north of the projection grid, which differs by an angle called grid (or
meridian) convergence. This angle depends on the projection and on the
position. Over France, it is about 1° in Lambert 93 but about 5° in `EuroPP`.
Left uncorrected, a 5° difference at 450 kts is a velocity error of 20 m/s.

The filters estimate this angle from the latitude, longitude, x and y columns,
so no projection needs to be given. The velocities are rotated before
filtering, and the estimated track is rotated back to true north.

![Grid convergence estimated along a flight in EuroPP](../assets/images/kalman-convergence.png)

The angle between the motion of the projected positions and the ADS-B track
stays close to the estimated convergence along the flight. The gaps are in
turns, where differences of positions lag behind the track.

## Building blocks

The three filters share the functions of
`traffic.algorithms.filters.kalman_core`:

- `kalman_filter()` runs the forward pass with real time steps, missing
  values, the outlier down-weighting and optional constraints;
- `rts_smoother()` runs the backward Rauch-Tung-Striebel pass;
- `measurement_noise()` estimates the measurement noise;
- `ConstantVelocity` is the motion model of the 6D filters.

A new filter only needs a model with a `measurement_matrix`, a
`transition(x, dt)` method returning the predicted state and its Jacobian, and a
`process_noise(x, dt)` method.

The constraints are pseudo-measurements: a function receives the index of the
measurement and the predicted state, and returns linear measurements
`(H, z, R)` that the state must satisfy, or `None`. They are meant to
keep surface trajectories on the taxiways.

## Figures

The figures on this page are generated by
`docs-new/tools/generate_kalman_figures.py`:

```bash
uv run --no-sync docs-new/tools/generate_kalman_figures.py
```
