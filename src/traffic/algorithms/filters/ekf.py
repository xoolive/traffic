from __future__ import annotations

from typing import Annotated, Any, TypeAlias

from impunity import impunity

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import FilterBase
from .kalman import grid_convergence
from .kalman_core import (
    first_valid,
    kalman_filter,
    measurement_noise,
    rts_smoother,
    timestamps_to_seconds,
)

ArrayFloat: TypeAlias = npt.NDArray[np.float64]


class ProcessXYZZFilterBase(FilterBase):
    """Assistant class to preprocess the dataframe and build features.

    The track angle is rotated from the true north to the north of the grid
    of the projection (see :func:`~.kalman.grid_convergence`), and back.
    """

    convergence: Any = 0.0

    @impunity
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        self.convergence = grid_convergence(df)
        groundspeed: Annotated[Any, "kts"] = df.groundspeed
        # the angle is wrapped between 0 and 2pi, we need to unwrap it
        # (missing values excluded)
        angle = np.radians(
            90 - df.track.astype("float64").to_numpy() - self.convergence
        )
        valid = ~np.isnan(angle)
        angle[valid] = np.unwrap(angle[valid])
        math_angle: Annotated[Any, "radians"] = angle
        velocity: Annotated[Any, "m/s"] = groundspeed

        x: Annotated[Any, "m"] = df.x
        y: Annotated[Any, "m"] = df.y

        altitude: Annotated[Any, "ft"] = df.altitude
        # geoaltitude: Annotated[Any, "ft"] = df.geoaltitude
        alt_baro: Annotated[Any, "m"] = altitude
        # alt_geo: Annotated[Any, "m"] = geoaltitude

        vertical_rate: Annotated[Any, "ft/min"] = df.vertical_rate
        vert_rate: Annotated[Any, "m/s"] = vertical_rate

        return pd.DataFrame(
            {
                "x": x,
                "y": y,
                "alt_baro": alt_baro,
                # "alt_geo": alt_geo,
                "math_angle": math_angle,
                "velocity": velocity,
                "vert_rate": vert_rate,
            }
        ).set_index(df["timestamp"])

    @impunity
    def postprocess(self, df: pd.DataFrame) -> dict[str, ArrayFloat]:
        x: Annotated[Any, "m"] = df.x
        y: Annotated[Any, "m"] = df.y
        alt_baro: Annotated[Any, "m"] = df.alt_baro
        # alt_geo: Annotated[Any, "m"] = df.alt_geo
        math_angle: Annotated[Any, "radians"] = df.math_angle
        velocity: Annotated[Any, "m/s"] = df.velocity
        vert_rate: Annotated[Any, "m/s"] = df.vert_rate

        altitude: Annotated[Any, "ft"] = alt_baro
        # geoaltitude: Annotated[Any, "ft"] = alt_geo
        track: Annotated[Any, "degree"] = (
            90 - np.degrees(math_angle) - self.convergence
        ) % 360
        groundspeed: Annotated[Any, "kts"] = velocity
        vertical_rate: Annotated[Any, "ft/min"] = vert_rate

        return dict(
            x=x,
            y=y,
            altitude=altitude,
            # geoaltitude=geoaltitude,
            track=track,
            groundspeed=groundspeed,
            vertical_rate=vertical_rate,
        )


class EKF(ProcessXYZZFilterBase):
    """An extended Kalman filter on the position, track angle, groundspeed
    and vertical rate.

    The state is ``[x, y, altitude, angle, velocity, vertical rate]``; the
    aircraft flies along its track angle at its groundspeed between two
    measurements. Missing values (NaN) are not used, and the time step
    follows the timestamps.

    :param smooth: run a backward (Rauch-Tung-Striebel) pass after the filter
    :param reject_sigma: a measurement is down-weighted when its innovation
        exceeds this many standard deviations
    :param turn_rate_std: the standard deviation of the turn rate (in °/s)
    :param acceleration_std: the standard deviation of the accelerations
        (in m/s², along the track and vertical)
    :param measurement_std: the standard deviations of the measurements of
        x, y, altitude (m), angle (rad), velocity and vertical rate (m/s);
        by default, they are estimated on the data (see
        :func:`~.kalman_core.measurement_noise`)
    """

    measurement_matrix: ArrayFloat

    def __init__(
        self,
        smooth: bool = True,
        reject_sigma: float = 3,
        turn_rate_std: float = 1.0,
        acceleration_std: tuple[float, float] = (1.0, 0.5),
        measurement_std: None | tuple[float, ...] = None,
    ) -> None:
        super().__init__()
        self.reject_sigma = reject_sigma
        self.smooth = smooth
        self.turn_rate_std = turn_rate_std
        self.acceleration_std = acceleration_std
        self.measurement_std = measurement_std
        self.measurement_matrix = np.eye(6)

    def transition(
        self, state: ArrayFloat, dt: float
    ) -> tuple[ArrayFloat, ArrayFloat]:
        _x, _y, _alt, angle, velocity, vert_rate = state
        predicted = state.copy()
        predicted[0] += velocity * np.cos(angle) * dt
        predicted[1] += velocity * np.sin(angle) * dt
        predicted[2] += vert_rate * dt

        F = np.eye(6)
        F[0, 3] = -velocity * np.sin(angle) * dt
        F[0, 4] = np.cos(angle) * dt
        F[1, 3] = velocity * np.cos(angle) * dt
        F[1, 4] = np.sin(angle) * dt
        F[2, 5] = dt
        return predicted, F

    def process_noise(self, state: ArrayFloat, dt: float) -> ArrayFloat:
        along, vertical = self.acceleration_std
        turn_rate = np.radians(self.turn_rate_std)
        velocity = abs(state[4])
        # lateral and longitudinal position errors from the turn rate and the
        # acceleration, rotated in the grid
        lateral = (velocity * turn_rate) ** 2 * dt**3 / 3
        longitudinal = along**2 * dt**3 / 3
        c, s = np.cos(state[3]), np.sin(state[3])
        Q = np.zeros((6, 6))
        Q[0, 0] = longitudinal * c**2 + lateral * s**2
        Q[1, 1] = longitudinal * s**2 + lateral * c**2
        Q[0, 1] = Q[1, 0] = (longitudinal - lateral) * c * s
        Q[2, 2] = vertical**2 * dt**3 / 3
        Q[3, 3] = turn_rate**2 * dt
        Q[4, 4] = along**2 * dt
        Q[5, 5] = vertical**2 * dt
        return Q

    def apply(self, data: pd.DataFrame) -> pd.DataFrame:
        measurements = self.preprocess(data).astype("float64")
        z = measurements.to_numpy()
        t = timestamps_to_seconds(data["timestamp"])

        x0 = first_valid(z)
        P0 = np.diag([1e4, 1e4, 1e4, 1.0, 1e4, 1e2])
        std = (10.0, 10.0, 10.0, np.radians(1.0), 1.0, 1.0)
        if self.measurement_std is not None:
            std = self.measurement_std
        R = np.diag(np.array(std, dtype=float) ** 2)
        if self.measurement_std is None:
            R = measurement_noise(t, z, np.array(std), floor=1e-3)

        result = kalman_filter(
            self,
            t,
            z,
            R,
            x0,
            P0,
            reject_sigma=self.reject_sigma,
            groups=[[0, 1], [2], [3], [4], [5]],
        )
        states = rts_smoother(result)[0] if self.smooth else result.x
        filtered = pd.DataFrame(states, columns=measurements.columns)
        return data.assign(**self.postprocess(filtered))
