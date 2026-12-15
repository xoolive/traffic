from __future__ import annotations

from typing import Annotated, Any, Dict, Generic, Type, TypeVar, cast

from impunity import impunity

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj
from pandas.api.extensions import ExtensionArray

from . import FilterBase
from .kalman_core import (
    ConstantVelocity,
    first_valid,
    kalman_filter,
    measurement_noise,
    rts_smoother,
    timestamps_to_seconds,
)

V = TypeVar("V")


def grid_convergence(
    df: pd.DataFrame, min_distance: float = 100.0, window: int = 31
) -> npt.NDArray[np.float64]:
    """The angle (in degrees) between the grid north of the projection of
    the x and y features and the true north, at each row.

    The track angle is measured from the true north: in most projections
    (all but at their central meridian), it must be rotated by this angle to
    be compared with the evolution of x and y. With both the latitude and
    longitude and the x and y features, the angle is the difference between
    the bearing of a segment in the grid and its geodesic azimuth, for
    conformal projections and segments of a few kilometres at most.

    Returns zeros if the latitude or longitude are not available, or if x
    and y are not a projection of them.
    """
    n = len(df)
    if not {"latitude", "longitude", "x", "y"} <= set(df.columns):
        return np.zeros(n)
    cols = df[["latitude", "longitude", "x", "y"]].astype("float64")
    valid = np.flatnonzero(cols.notna().all(axis=1).to_numpy())
    if len(valid) < 2:
        return np.zeros(n)
    lat, lon, x, y = cols.to_numpy()[valid].T

    # pairs of points at least min_distance apart
    step = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(step)])
    j = np.searchsorted(s, s + min_distance)
    i = np.flatnonzero(j < len(s))
    if len(i) == 0:
        return np.zeros(n)
    j = j[i]

    azimuth, _, distance = pyproj.Geod(ellps="WGS84").inv(
        lon[i], lat[i], lon[j], lat[j]
    )
    bearing = np.degrees(np.arctan2(x[j] - x[i], y[j] - y[i]))
    delta = (bearing - azimuth + 180) % 360 - 180

    # x and y must be a projection of the latitude and longitude
    grid = np.hypot(x[j] - x[i], y[j] - y[i])
    consistent = np.abs(distance / grid - 1) < 0.1
    if not consistent.any():
        return np.zeros(n)
    i, delta = i[consistent], delta[consistent]

    angle = pd.Series(np.nan, index=range(n))
    angle.iloc[valid[i]] = delta
    angle = angle.rolling(window, center=True, min_periods=1).median()
    return cast(
        npt.NDArray[np.float64],
        angle.interpolate(limit_direction="both").to_numpy(dtype=float),
    )


class TrackVariable(Generic[V]):
    def __set_name__(self, owner: FilterBase, name: str) -> None:
        self.public_name = name

        if not hasattr(owner, "tracked_variables"):
            owner.tracked_variables = {}

        owner.tracked_variables[self.public_name] = []

    def __get__(
        self, obj: FilterBase, objtype: None | Type[FilterBase] = None
    ) -> V:
        history = cast(list[V], obj.tracked_variables[self.public_name])
        return history[-1]

    def __set__(self, obj: FilterBase, value: V) -> None:
        obj.tracked_variables[self.public_name].append(value)


class ProcessXYFilterBase(FilterBase):
    """Assistant class to preprocess the dataframe and build features.

    - Expects x and y features.
    - Provides x, y, dx and dy features.
    - Reconstruct groundspeed (in kts) and track angle.

    The track angle is rotated from the true north to the north of the grid
    of the projection (see :func:`grid_convergence`), and back.
    """

    convergence: Any = 0.0

    @impunity
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        self.convergence = grid_convergence(df)
        groundspeed: Annotated[Any, "kts"] = df.groundspeed
        track: Annotated[Any, "radians"] = np.radians(
            90.0 - df.track.astype("float64") - self.convergence
        )

        velocity: Annotated[Any, "m/s"] = groundspeed

        x: Annotated[Any, "m"] = df.x
        y: Annotated[Any, "m"] = df.y

        dx: Annotated[Any, "m/s"] = velocity * np.cos(track)
        dy: Annotated[Any, "m/s"] = velocity * np.sin(track)

        return pd.DataFrame(
            {
                "x": x,
                "y": y,
                "dx": dx,
                "dy": dy,
                "v": velocity,
                "theta": track,
            }
        )

    @impunity
    def postprocess(self, df: pd.DataFrame) -> Dict[str, ExtensionArray]:
        x: Annotated[pd.Series[float], "m"] = df.x
        y: Annotated[pd.Series[float], "m"] = df.y
        velocity: Annotated[pd.Series[float] | npt.NDArray[np.float64], "m/s"]

        if "dx" in df.columns:
            dx: Annotated[pd.Series[float], "m/s"] = df.dx
            dy: Annotated[pd.Series[float], "m/s"] = df.dy

            velocity = np.sqrt(dx**2 + dy**2)
            track = 90.0 - np.degrees(np.arctan2(dy, dx)) - self.convergence
            track = track % 360
        else:
            velocity = df.v
            track = 90 - np.degrees(df.theta.values) - self.convergence
            track = track % 360

        groundspeed: Annotated[Any, "kts"] = velocity

        return dict(
            x=x.values,
            y=y.values,
            groundspeed=groundspeed.values,
            track=track,
        )


class ProcessXYZFilterBase(FilterBase):
    """Assistant class to preprocess the dataframe and build features.

    - Expects x and y features.
    - Provides x, y, z, dx, dy and dz features.
    - Reconstruct vertical rate (in ft/min), groundspeed (in kts) and track.

    The track angle is rotated from the true north to the north of the grid
    of the projection (see :func:`grid_convergence`), and back.
    """

    convergence: Any = 0.0

    @impunity
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        self.convergence = grid_convergence(df)
        alt: Annotated[Any, "ft"] = df.altitude
        groundspeed: Annotated[Any, "kts"] = df.groundspeed
        track: Annotated[Any, "radians"] = np.radians(
            90.0 - df.track.astype("float64") - self.convergence
        )
        vertical_rate: Annotated[Any, "ft/min"] = df.vertical_rate

        velocity: Annotated[Any, "m/s"] = groundspeed

        x: Annotated[Any, "m"] = df.x
        y: Annotated[Any, "m"] = df.y
        z: Annotated[Any, "m"] = alt

        dx: Annotated[Any, "m/s"] = velocity * np.cos(track)
        dy: Annotated[Any, "m/s"] = velocity * np.sin(track)
        dz: Annotated[Any, "m/s"] = vertical_rate

        return pd.DataFrame(
            {"x": x, "y": y, "z": z, "dx": dx, "dy": dy, "dz": dz}
        )

    @impunity
    def postprocess(
        self, df: pd.DataFrame
    ) -> Dict[str, npt.NDArray[np.float64]]:
        x: Annotated[pd.Series[float], "m"] = df.x
        y: Annotated[pd.Series[float], "m"] = df.y
        z: Annotated[pd.Series[float], "m"] = df.z

        dx: Annotated[pd.Series[float], "m/s"] = df.dx
        dy: Annotated[pd.Series[float], "m/s"] = df.dy
        dz: Annotated[pd.Series[float], "m/s"] = df.dz

        velocity: Annotated[pd.Series[float], "m/s"]
        velocity = np.sqrt(dx**2 + dy**2)
        track = 90.0 - np.degrees(np.arctan2(dy, dx)) - self.convergence
        track = track % 360

        altitude: Annotated[pd.Series[float], "ft"] = z
        groundspeed: Annotated[pd.Series[float], "kts"] = velocity
        vertical_rate: Annotated[pd.Series[float], "ft/min"] = dz

        return dict(
            x=x.values,
            y=y.values,
            altitude=altitude.values,
            groundspeed=groundspeed.values,
            track=track.values,
            vertical_rate=vertical_rate.values,
        )


class KalmanFilter6D(ProcessXYZFilterBase):
    """A Kalman filter with 6 components: positions and velocities.

    The filter requires x, y, altitude, groundspeed, track and vertical_rate
    features. Missing values (NaN) are not used, and the time step follows the
    timestamps: the trajectory does not need to be resampled.

    :param reject_sigma: a measurement is down-weighted when its innovation
        exceeds this many standard deviations
    :param acceleration_std: the standard deviation of the accelerations
        (in m/s², along the track, across the track and vertical) in the
        process noise
    :param measurement_std: the standard deviations of the measurements of
        the position (horizontal and vertical, in m) and of the velocity
        (horizontal and vertical, in m/s); by default, they are estimated on
        the data (see :func:`~.kalman_core.measurement_noise`)
    :param smooth: run a backward (Rauch-Tung-Striebel) pass after the filter
    """

    def __init__(
        self,
        reject_sigma: float = 3,
        acceleration_std: tuple[float, float, float] = (0.5, 3.0, 0.5),
        measurement_std: None | tuple[float, float, float, float] = None,
        smooth: bool = False,
    ) -> None:
        super().__init__()
        self.reject_sigma = reject_sigma
        self.acceleration_std = acceleration_std
        self.measurement_std = measurement_std
        self.smooth = smooth

    def apply(self, data: pd.DataFrame) -> pd.DataFrame:
        df = self.preprocess(data).astype("float64")
        z = df.to_numpy()

        t = timestamps_to_seconds(data["timestamp"])
        x0, P0 = first_valid(z), np.eye(6) * 1e5
        along, across, vertical = self.acceleration_std
        model = ConstantVelocity(
            acceleration_std=np.array([across, across, vertical]),
            along_across=(along, across),
        )
        std = (10.0, 10.0, 1.0, 1.0)
        if self.measurement_std is not None:
            std = self.measurement_std
        R = np.diag(np.array(std)[[0, 0, 1, 2, 2, 3]] ** 2)
        if self.measurement_std is None:
            R = measurement_noise(t, z, np.sqrt(np.diag(R)))

        result = kalman_filter(
            model,
            t,
            z,
            R,
            x0,
            P0,
            reject_sigma=self.reject_sigma,
            groups=[[0, 1], [2], [3, 4], [5]],
        )
        states = rts_smoother(result)[0] if self.smooth else result.x

        filtered = pd.DataFrame(
            states, columns=["x", "y", "z", "dx", "dy", "dz"]
        )
        return data.assign(**self.postprocess(filtered))


class KalmanSmoother6D(KalmanFilter6D):
    """A Kalman smoother with 6 components: positions and velocities.

    A :class:`KalmanFilter6D` followed by a backward (Rauch-Tung-Striebel)
    pass: each state is estimated from all measurements, before and after.
    """

    def __init__(
        self,
        reject_sigma: float = 3,
        acceleration_std: tuple[float, float, float] = (0.5, 3.0, 0.5),
        measurement_std: None | tuple[float, float, float, float] = None,
    ) -> None:
        super().__init__(
            reject_sigma, acceleration_std, measurement_std, smooth=True
        )
