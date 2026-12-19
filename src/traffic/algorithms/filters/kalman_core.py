"""A common engine for the Kalman filters and smoothers.

The filters in traffic only differ by their model: the state, how it evolves
between two measurements, and what is measured. This module implements the
rest once, on numpy arrays:

- the time step is computed from the timestamps (no resampling needed);
- missing measurements (NaN) are left out of the update;
- outliers are down-weighted, by groups of measurements, on their
  innovation;
- constraints (e.g. a position on a taxiway) are added as pseudo-measurements;
- the smoother is a Rauch-Tung-Striebel backward pass on the filtered states.

Non-linear models (extended Kalman filter) return the Jacobian of their
transition along with the predicted state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd

Array: TypeAlias = npt.NDArray[np.float64]


class Model(Protocol):
    """The model of a Kalman filter.

    The state has ``n`` components; the measurements ``m`` components,
    ``measurement_matrix`` (m x n) maps the state on the measurements.
    """

    measurement_matrix: Array

    def transition(self, x: Array, dt: float, /) -> tuple[Array, Array]:
        """The predicted state after ``dt`` seconds, and its Jacobian."""
        ...

    def process_noise(self, x: Array, dt: float, /) -> Array:
        """The covariance (n x n) of the process noise over ``dt`` seconds."""
        ...


# A pseudo-measurement: for the index of the measurement and the predicted
# state, returns (H, z, R) (k x n, k, k x k), or None if nothing is enforced.
Constraint: TypeAlias = Callable[
    [int, Array], None | tuple[Array, Array, Array]
]


@dataclass
class KalmanResult:
    """The predicted and filtered states and covariances, at each step."""

    t: Array
    x_pred: Array
    P_pred: Array
    x: Array
    P: Array
    F: Array
    rejected: npt.NDArray[np.bool_]
    """The measurements down-weighted as outliers."""


def timestamps_to_seconds(timestamp: pd.Series) -> Array:
    """Seconds elapsed since the first timestamp."""
    delta = pd.to_datetime(timestamp) - pd.to_datetime(timestamp).iloc[0]
    return delta.dt.total_seconds().to_numpy(dtype=float)


def first_valid(z: Array) -> Array:
    """The first non-NaN value of each column (0 if none)."""
    valid = ~np.isnan(z)
    first = valid.argmax(axis=0)
    values = z[first, np.arange(z.shape[1])]
    return np.where(valid.any(axis=0), values, 0.0)


def kalman_filter(
    model: Model,
    t: Array,
    z: Array,
    R: Array,
    x0: Array,
    P0: Array,
    reject_sigma: None | float = 3,
    constraint: None | Constraint = None,
    groups: None | list[list[int]] = None,
) -> KalmanResult:
    """A forward pass of an (extended) Kalman filter.

    :param model: the transition and the measurement matrix
    :param t: the times of the measurements, in seconds
    :param z: the measurements (one row per time); NaN when not measured
    :param R: the covariance of the measurement noise (m x m)
    :param x0: the initial state, updated by the first measurement
    :param P0: the initial covariance
    :param reject_sigma: a group of measurements is down-weighted when its
        normalised innovation exceeds this many standard deviations; None to
        keep all measurements
    :param constraint: a pseudo-measurement added to each update
    :param groups: the indices of the measurements tested together for
        outliers (by default, each one alone)
    """
    n_steps, n = len(t), len(x0)
    H0 = np.asarray(model.measurement_matrix, dtype=float)
    z = np.asarray(z, dtype=float)

    x_pred = np.zeros((n_steps, n))
    P_pred = np.zeros((n_steps, n, n))
    xs = np.zeros((n_steps, n))
    Ps = np.zeros((n_steps, n, n))
    Fs = np.zeros((n_steps, n, n))
    rejected = np.zeros(z.shape, dtype=bool)

    x, P = np.asarray(x0, dtype=float), np.asarray(P0, dtype=float)
    identity = np.eye(n)
    if groups is None:
        groups = [[k] for k in range(z.shape[1])]

    for i in range(n_steps):
        if i > 0:
            dt = t[i] - t[i - 1]
            x, F = model.transition(x, dt)
            P = F @ P @ F.T + model.process_noise(x, dt)
        else:
            F = identity
        x_pred[i], P_pred[i], Fs[i] = x, P, F

        # missing measurements are left out
        keep = ~np.isnan(z[i])
        H, zi, Ri = H0[keep], z[i, keep], R[np.ix_(keep, keep)].copy()

        # outliers are down-weighted, by groups of measurements (e.g. both
        # components of a velocity): when the normalised innovation of a
        # group exceeds reject_sigma (by a ratio r), its measurement
        # covariance is inflated so that the covariance of its innovation is
        # multiplied by r². Its correction is then divided by r: a gross
        # error weighs almost nothing, but a filter which drifted away from
        # the measurements still comes back to them.
        if reject_sigma is not None and len(zi) > 0:
            nu = zi - H @ x
            HPH = H @ P @ H.T
            S = HPH + Ri
            measured = np.flatnonzero(keep)
            position = {m: k for k, m in enumerate(measured)}
            for group in groups:
                g = [position[m] for m in group if m in position]
                if not g:
                    continue
                Sg = S[np.ix_(g, g)]
                d2 = float(nu[g] @ np.linalg.solve(Sg, nu[g]))
                ratio2 = d2 / (reject_sigma**2 * len(g))
                if ratio2 > 1:
                    rejected[i, measured[g]] = True
                    Ri[np.ix_(g, g)] = ratio2 * Sg - HPH[np.ix_(g, g)]

        # pseudo-measurements, never rejected
        if constraint is not None and (c := constraint(i, x)) is not None:
            Hc, zc, Rc = c
            H = np.vstack([H, Hc])
            zi = np.concatenate([zi, zc])
            Ri = block_diag(Ri, Rc)

        if len(zi) > 0:
            S = H @ P @ H.T + Ri
            K = np.linalg.solve(S, H @ P).T
            x = x + K @ (zi - H @ x)
            # Joseph form: the covariance stays symmetric positive
            IKH = identity - K @ H
            P = IKH @ P @ IKH.T + K @ Ri @ K.T

        xs[i], Ps[i] = x, P

    return KalmanResult(t, x_pred, P_pred, xs, Ps, Fs, rejected)


def rts_smoother(result: KalmanResult) -> tuple[Array, Array]:
    """The Rauch-Tung-Striebel smoother: a backward pass on a filter run.

    Returns the smoothed states and covariances.
    """
    xs, Ps = result.x.copy(), result.P.copy()
    for i in range(len(xs) - 2, -1, -1):
        F, P_pred = result.F[i + 1], result.P_pred[i + 1]
        G = np.linalg.solve(P_pred, F @ result.P[i]).T
        xs[i] = result.x[i] + G @ (xs[i + 1] - result.x_pred[i + 1])
        Ps[i] = result.P[i] + G @ (Ps[i + 1] - P_pred) @ G.T
    return xs, Ps


def measurement_noise(
    t: Array,
    z: Array,
    default: Array,
    window: int = 11,
    floor: float = 1e-1,
) -> Array:
    """Estimate the (diagonal) covariance of the measurement noise.

    Each measured component is estimated independently: a polynomial of
    degree 2 in time is fitted on a centered window of ``window`` valid
    measurements, and the noise is the robust standard deviation (median
    absolute deviation) of the residuals, at least ``floor``. The fit follows
    the trend of the signal (e.g. a position at constant speed, or a turn).

    Components measured fewer than ``window`` times keep their value in
    ``default`` (standard deviations).
    """
    std = np.asarray(default, dtype=float).copy()
    half = window // 2
    for k in range(z.shape[1]):
        valid = ~np.isnan(z[:, k])
        if valid.sum() < window:
            continue
        tk, vk = t[valid], z[valid, k]
        # centered windows of valid measurements
        idx = np.arange(len(tk) - 2 * half)[:, None] + np.arange(window)
        center = idx[:, half]
        dt = tk[idx] - tk[center][:, None]
        scale = np.maximum(np.abs(dt).max(axis=1, keepdims=True), 1e-9)
        u = dt / scale
        A = np.stack([np.ones_like(u), u, u**2], axis=-1)
        AtA = A.transpose(0, 2, 1) @ A + 1e-9 * np.eye(3)
        Atb = A.transpose(0, 2, 1) @ vk[idx][..., None]
        coef = np.linalg.solve(AtA, Atb)[..., 0]
        residuals = vk[center] - coef[:, 0]
        # the fit absorbs part of the noise at the center of the window
        leverage = np.linalg.solve(AtA, A[:, half, :, None])[..., 0]
        h = np.einsum("ij,ij->i", A[:, half, :], leverage)
        residuals = residuals / np.sqrt(np.maximum(1 - h, 1e-3))
        mad = np.median(np.abs(residuals - np.median(residuals)))
        std[k] = max(1.4826 * mad, floor)
    return np.diag(std**2)


def block_diag(a: Array, b: Array) -> Array:
    out = np.zeros((a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]))
    out[: a.shape[0], : a.shape[1]] = a
    out[a.shape[0] :, a.shape[1] :] = b
    return out


@dataclass
class ConstantVelocity:
    """Positions and velocities, in d dimensions: the state is
    ``[p_1, ..., p_d, v_1, ..., v_d]`` and everything is measured.

    The process noise is a white noise on the accelerations, of standard
    deviation ``acceleration_std`` (one per dimension). If ``along_across``
    is set, the horizontal accelerations (the first two dimensions) have
    instead these standard deviations along and across the velocity: an
    aircraft changes its speed slowly, but may turn sharply.
    """

    acceleration_std: Array
    along_across: None | tuple[float, float] = None
    measurement_matrix: Array = field(init=False)

    def __post_init__(self) -> None:
        self.acceleration_std = np.asarray(self.acceleration_std, dtype=float)
        d = len(self.acceleration_std)
        self.measurement_matrix = np.eye(2 * d)

    def transition(self, x: Array, dt: float, /) -> tuple[Array, Array]:
        d = len(self.acceleration_std)
        F = np.eye(2 * d) + dt * np.eye(2 * d, k=d)
        return F @ x, F

    def process_noise(self, x: Array, dt: float, /) -> Array:
        d = len(self.acceleration_std)
        A = np.diag(self.acceleration_std**2)
        if self.along_across is not None:
            along, across = self.along_across
            vx, vy = x[d], x[d + 1]
            speed = np.hypot(vx, vy)
            if speed > 1:  # m/s, otherwise the direction is meaningless
                c, s = vx / speed, vy / speed
                rotation = np.array([[c, -s], [s, c]])
                A[:2, :2] = (
                    rotation @ np.diag([along**2, across**2]) @ rotation.T
                )
            else:
                A[:2, :2] = np.eye(2) * max(along, across) ** 2
        return np.block(
            [[A * dt**3 / 3, A * dt**2 / 2], [A * dt**2 / 2, A * dt]]
        )
