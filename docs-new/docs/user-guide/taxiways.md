# Following the taxiways

On the ground, positions are often missing or inaccurate: the aircraft is low,
behind buildings and far from the receivers, and some aircraft send coarse
positions. Between two positions, an aircraft does not move in a straight line,
it follows the taxiways.

`KalmanTaxiway` is a Kalman smoother with a constraint: the position must lie
on a runway or a taxiway of the airport, as described in
[OpenStreetMap](https://www.openstreetmap.org/).

!!! quote "Reference"

    This page follows the paper that describes `KalmanTaxiway`:

    Xavier Olive, Manuel Waltert, Ryota Mori and Philippe Mouyon.
    **Filtering Aircraft Surface Trajectories Using Information on the Taxiway
    Structure of Airports.**
    _Proceedings of the 11th International Conference for Research in Air
    Transportation_ (ICRAT), Singapore, 2024.
    [PDF](https://drive.google.com/file/d/1mybTugexAsCwKeyt52G_U37swaER_dmC/view?usp=sharing)

`KalmanTaxiway` assumes one line per second: resample the trajectory first,
with `how=None`, to leave the missing positions to the filter (see
[interpolating with a Kalman filter](interpolation.md#interpolating-with-a-kalman-filter-or-smoother)).
It works on positions in metres, and only updates `x` and `y`:

```python
from traffic.algorithms.ground.kalman_taxiway import KalmanTaxiway

local = flight.projection()  # centred on the trajectory
snapped = (
    flight.resample("1s", how=None)
    .compute_xy(local)
    .filter(KalmanTaxiway(airport="LFBO", projection=local), strategy=None)
    .compute_latlon_from_xy(local)
)
```

The maps below compare the measured positions with a
[Kalman smoother](filtering.md#kalman-filters) without constraint, and with
`KalmanTaxiway`. Each trajectory can be hidden from the control at the bottom
right.

## Positions on a grid

Some aircraft send surface positions rounded to a grid of 180/2^20 degrees,
about 19 m in latitude and 14 m in longitude at Toulouse. On a map, the
trajectory becomes a staircase. Flight AFR76FH (AF6103 from Toulouse to
Paris-Orly, on 7 October 2024) sends all its surface positions on this grid,
and no ground speed nor track angle.

The positions seem truncated rather than rounded: they lie about 15 m south-west
of the centrelines. Move them to the centre of each cell first:

```python
cell = 180 / 2**20
flight = flight.assign(
    latitude=flight.data.latitude + cell / 2,
    longitude=flight.data.longitude + cell / 2,
)
```

<div class="leaflet-map" data-src="../../assets/maps/taxiway-grid.json"></div>

The smoother removes the staircase, but it stays where the positions are: 6 m
from the centrelines for half of them, and up to 21 m. With the constraint, the
positions stay within 4 m of the centrelines.

Where taxiway N6 crosses the parallel taxiway, `KalmanTaxiway()` follows the
curve of N6 for a few seconds, because the positions, still south-west of the
centreline, are closer to it. `KalmanTaxiway(route=True)` goes straight (see
[choosing the route](#choosing-the-route)).

## Choosing the route

By default, each position is snapped to the closest line. At an intersection,
or along parallel taxiways, the closest line may not be the one the aircraft
followed. With `route=True`, the most likely route on the taxiway network is
found first, as in [map matching](https://en.wikipedia.org/wiki/Map_matching)
for road vehicles. Each position is then only snapped to the lines of the route
around it:

```python
KalmanTaxiway(airport="LFBO", projection=local, route=True)
```

The route is found with a hidden Markov model and the Viterbi algorithm. The
candidates are the lines within 40 m of each position. A candidate is all the
more likely as it is close to the position, and as its direction matches the
direction of motion: a straight trajectory is not matched on the curves of an
intersection. Two consecutive candidates are all the more likely as the
distance along the taxiways between them is close to the straight-line
distance between the positions. The parameters are passed with `match_kw`, see
`TaxiwayNetwork.match()` in `traffic.algorithms.ground.map_matching`.

The paper suggested this improvement, as the constraint alone cannot choose
between two taxiways.

## Gaps on the ground

The flight `noisy_time_issue` lands in Zurich. On the ground, it sends 30
positions in 93 seconds, with no position at all for 16 seconds. As in
[filtering](filtering.md#positions-received-in-batches), the repeated
positions are removed first, and the velocity, which is not updated anymore
after landing, is removed as well:

```python
import numpy as np
from traffic.data.samples import noisy_time_issue

flight = noisy_time_issue.drop_duplicates(["latitude", "longitude"])
last = flight.data.timestamp[flight.data.groundspeed.diff() != 0].max()
ground = flight.after(last, strict=False).assign(
    groundspeed=np.nan, track=np.nan, vertical_rate=np.nan
)
```

<div class="leaflet-map" data-src="../../assets/maps/taxiway-gap.json"></div>

The smoother cuts the corner where the aircraft leaves the runway, up to 15 m
away from the centrelines. `KalmanTaxiway` stays within 4 m of the
centrelines. During the gap, neither filter has a velocity: they cannot know
the speed of the aircraft, and the first positions after the gap are up to
25 m ahead of both.

## Inertial drift

Some older aircraft compute their surface positions from their inertial
reference system when the GNSS position is not available. The position then
drifts during the taxi, and jumps back when the GNSS position is used again.
Flight DLH97E (LH1097 from Toulouse to Frankfurt, on 10 October 2018) jumps
by 130 m at the start of its takeoff roll, while its ground speed is 17 kts.

<div class="leaflet-map" data-src="../../assets/maps/taxiway-drift.json"></div>

Before the jump, along taxiway P70, the measured positions are shifted to the
north-east: 60 m away from the centreline for half of them, and up to 107 m.
The smoother draws this shifted trajectory, on the grass and the buildings.
Here, P70 is the only taxiway in the area: `KalmanTaxiway` brings the positions
back on it, within 6 m of the centreline. With `route=True`, the positions
farther than 40 m from any line have no candidate: the filter falls back on the
closest line, and gives the same result.

This only works by chance. The constraint corrects the part of the shift
across the taxiway, not the part along it, and next to parallel taxiways, it
would snap the shifted positions to the wrong one. Correcting the drift would
require a model of the error of the positions:

- a bias added to the state of the filter, which drifts slowly, and is reset
  when the position jumps back;
- the jump detected from the positions and the ground speed: a displacement
  the ground speed cannot explain;
- the bias before the jump estimated by dead reckoning, backwards from the
  first position after the jump, with the ground speed and the track angle.

This model is not implemented in `traffic` yet.
