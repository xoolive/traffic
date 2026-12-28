# GNSS interference

Aircraft compute their position with satellite navigation (GNSS, GPS being
one of them), hybridised with inertial systems, and broadcast it in ADS-B
messages. Since 2022, interference with GNSS signals has become frequent in
Eastern Europe, around the Black Sea and the Baltic Sea
(see the [aviation book](https://mode-s.org/aviationbook/chapters/background/satellite-navigation.html#jamming-and-spoofing)):

- **jamming** emits noise on GNSS frequencies: receivers lose the satellites,
  and aircraft report an increasing uncertainty on their position, or no
  position at all;
- **spoofing** emits fake GNSS signals: receivers compute a wrong position,
  which aircraft may report with full confidence.

!!! note "References"

    This page builds on the notebook
    [GPS jamming around Kaliningrad](https://observablehq.com/@openaviation/gps-jamming),
    inspired by the maps of John Wiseman, and on:

    Benoit Figuet, Manuel Waltert, Michael Felux and Xavier Olive.
    **GNSS Jamming and Its Effect on Air Traffic in Eastern Europe.**
    _Proceedings of the 10th OpenSky Symposium_, 2022.
    [doi:10.3390/engproc2022028012](https://doi.org/10.3390/engproc2022028012)

    Michael Felux, Benoit Figuet, Manuel Waltert, Patrik Fol, Mikael
    Strohmeier and Xavier Olive. **Impacts of Global Navigation Satellite
    System Jamming on Aviation.** _Navigation_ 71(3), 2024.
    [doi:10.33012/navi.657](https://doi.org/10.33012/navi.657)

## Integrity in ADS-B messages

ADS-B messages carry indicators of the quality of the positions they report
(see [The 1090 MHz Riddle](https://mode-s.org/1090mhz/content/ads-b/7-uncertainty.html)):

- the **navigation integrity category** (NIC) bounds the error on the
  position with a horizontal containment radius (HCR, also known as
  horizontal protection limit, HPL). The NIC is encoded in the type code of
  airborne position messages, with supplement bits for some values;
- the **navigation accuracy category for position** (NACp), sent in
  operational status messages, bounds the estimated position uncertainty
  (EPU) with a 95% probability.

<div class="dataframe" markdown>

| type code | NIC | containment radius |
| --------: | --: | ------------------ |
|         9 |  11 | < 7.5 m            |
|        10 |  10 | < 25 m             |
|        11 | 9–8 | < 75 m, < 0.1 NM   |
|        12 |   7 | < 0.2 NM           |
|        13 |   6 | < 0.3–0.6 NM       |
|        14 |   5 | < 1 NM             |
|        15 |   4 | < 2 NM             |
|        16 | 3–2 | < 4 NM, < 8 NM     |
|        17 |   1 | < 20 NM            |
|        18 |   0 | unknown            |

</div>

Most airliners report a NIC of 8 (type code 11), within 0.1 NM (185.2 m),
and a NACp of 9 or more.

## Jamming, on board an aircraft

The `af162_raw` sample holds the raw messages received on board `AF162`,
from Paris to Tokyo, on 15 November 2026 (see
[the flight plan](aligned.md)). Over the Black Sea, the aircraft broadcasts
the positions it computes, then stops:

```python
from traffic.data.adsb.decode import RawData
from traffic.data.samples import af162_raw

decoded = RawData(af162_raw.data).decode(reference=(49.0, 2.55))  # from Paris
flight = decoded["39d2b1"]  # the icao24 address of the aircraft

black_sea = flight.between("2026-11-15 15:50", "2026-11-15 17:20")
positions = black_sea.query("tc == tc")  # airborne position messages
positions.data.groupby("tc").agg(
    first=("timestamp", "min"), last=("timestamp", "max"), count=("tc", "size")
).reset_index().assign(
    tc=lambda df: df.tc.astype(int),
    first=lambda df: df["first"].dt.strftime("%H:%M:%S"),
    last=lambda df: df["last"].dt.strftime("%H:%M:%S"),
)
```

<!-- output -->
<div class="dataframe" markdown>

|  tc | first      | last       | count |
| --: | ---------- | ---------- | ----: |
|  11 | `15:50:00` | `17:19:59` |  3237 |
|  12 | `15:50:18` | `17:08:44` |   149 |
|  13 | `16:08:35` | `16:08:36` |     3 |
|  18 | `15:51:10` | `16:08:52` |    35 |

</div>
<!-- /output -->

Before the outage, a few position messages come with type codes 12, 13 and
18: the NIC drops from 8 to 7, 6 and 0. Then, from 16:09 to 17:08, no
position message at all. The operational status messages keep coming, with
a NACp of 0, an unknown uncertainty:

```python
import altair as alt

status = black_sea.query("NACp == NACp").data  # NACp messages
x = alt.X("utchoursminutes(timestamp):T").title(None)
alt.vconcat(
    alt.Chart(status.iloc[::5])  # one message out of five is enough
    .mark_tick(thickness=1)
    .encode(x, alt.Y("NACp:O").sort("descending").title("NACp")),
    positions.chart()
    .mark_tick(thickness=1)
    .encode(x, alt.Y("tc:O").title("type code")),
)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/gnss-interference-2.json"></div>
<!-- /output -->

On the map of the whole flight, split at the gaps, the positions stop off
the coast of Bulgaria, and resume on the coast of Turkey, near Rize.
Flightradar24 also tracked the flight: where no ADS-B position is
received, its track relies on multilateration, computed by its own network
of receivers, and on estimated positions. It fills the gaps (dotted line):

```python
from traffic.data.samples.fr24 import flight as fr24_flight

fr24 = fr24_flight("4295732f")  # the same flight, saved from Flightradar24
on_board = flight.query("latitude == latitude").assign(callsign="AFR162")
segments = list(on_board.split("1 min"))
m = segments[0].map_leaflet(zoom=5, center=(42.5, 34.5))
for before, after in zip(segments, segments[1:]):
    m.add(after)
    gap = fr24.between(before.stop, after.start)
    if gap is not None:
        m.add(gap, color="#bab0ac", weight=2, dash_array="2 6")
m
```

<!-- style {"layers": [{"name": "AF162 (ADS-B, on board)"}, {"name": "Flightradar24 (multilateration), during the outages"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/gnss-interference-3.json"></div>
<!-- /output -->

## Jamming over the Black Sea

The OpenSky Network decodes the integrity of all positions it receives, in
the `position_data4` table of its
[database](opensky.md): the `nic` column, and the `hcr` column for the
containment radius, in meters. For all aircraft above 5,000 ft around the
Black Sea, during the two hours of `AF162` flight over the area:

```python
from pyopensky.schema import PositionData4 as P
from traffic.data import opensky

raw = opensky.rawdata(
    "2026-11-15 15:30",
    "2026-11-15 17:30",
    P.lat.between(39, 50),
    P.lon.between(22, 45),
    P.alt > 1524,  # 5,000 ft, altitudes are in meters
    Table=P,
    extra_columns=(P.lat, P.lon, P.alt, P.nic, P.hcr),
)
reports = raw.data
print(f"{len(reports):,} positions, {reports.icao24.nunique()} aircraft")
```

<!-- output -->

```text
2,392,005 positions, 900 aircraft
```

<!-- /output -->

As in the notebook, the area is divided into hexagonal cells. In each cell, we
count the aircraft, and those with a containment radius above 0.2 NM
(370.4 m, a NIC of 6 or less) at least once. A few aircraft always report a
NIC of 7, hence a threshold above 0.1 NM.

```python
import numpy as np
import pandas as pd


def hexagonal_cells(lat, lon, radius):
    """The centres of the hexagonal cells holding each point.

    radius is in degrees of latitude; a degree of longitude is shorter.
    """
    k = np.cos(np.radians(45))
    x, y = lon * k / radius, lat / radius
    # axial coordinates of hexagons with a vertex on top, rounded to the
    # closest cell: the three cube coordinates must add up to zero
    cube = np.stack([np.sqrt(3) / 3 * x - y / 3, 2 / 3 * y])
    cube = np.vstack([cube, -cube.sum(axis=0)])
    rounded = np.round(cube)
    error = np.abs(rounded - cube)
    q = np.where(
        (error[0] > error[1]) & (error[0] > error[2]),
        -rounded[1] - rounded[2],
        rounded[0],
    )
    r = np.where(
        (error[1] > error[0]) & (error[1] > error[2]),
        -rounded[0] - rounded[2],
        rounded[1],
    )
    return (1.5 * r * radius, np.sqrt(3) * (q + r / 2) * radius / k)


radius = 0.5
cell_lat, cell_lon = hexagonal_cells(reports.lat, reports.lon, radius)
cells = (
    reports.assign(
        cell_lat=cell_lat.round(4),
        cell_lon=cell_lon.round(4),
        impacted=reports.icao24.where(reports.hcr > 370.4),
    )
    .groupby(["cell_lat", "cell_lon"])
    .agg(aircraft=("icao24", "nunique"), impacted=("impacted", "nunique"))
    .reset_index()
    .assign(share=lambda df: (df.impacted / df.aircraft).round(2))
)
cells.sort_values("impacted", ascending=False).head()
```

<!-- output -->
<div class="dataframe" markdown>

| cell_lat | cell_lon | aircraft | impacted | share |
| -------: | -------: | -------: | -------: | ----: |
|    39.75 |  32.4557 |       57 |       29 |  0.51 |
|     40.5 |  33.0681 |       71 |       22 |  0.31 |
|    39.75 |  33.6805 |       81 |       19 |  0.23 |
|    41.25 |   41.029 |       66 |       16 |  0.24 |
|     40.5 |  31.8434 |       93 |       16 |  0.17 |

</div>
<!-- /output -->

Each cell becomes a hexagon on a map, smaller when fewer than 15 aircraft
flew through it, as in the notebook, and coloured by the share of impacted
aircraft:

```python
from ipyleaflet import Map, Polygon
from matplotlib import colormaps
from matplotlib.colors import to_hex

reds = colormaps["Reds"]


def hexagon(row):
    """The six vertices of a cell, as (latitude, longitude)."""
    size = radius * np.sqrt(min(row.aircraft, 15) / 15)
    angles = np.radians(np.arange(30, 390, 60))
    lat = row.cell_lat + size * np.sin(angles)
    lon = row.cell_lon + size * np.cos(angles) / np.cos(np.radians(45))
    return list(zip(lat.tolist(), lon.tolist()))


from shapely.ops import unary_union
from traffic.data import airspaces

m = Map(center=(44.5, 33.5), zoom=5)

# the five flight information regions of Ukraine, closed to civil traffic
firs = ["UKBV", "UKDV", "UKFV", "UKLV", "UKOV"]
shapes = [airspaces.type("FIR")[fir].shape for fir in firs]
ukraine = unary_union(shapes).simplify(0.01)
m.add(
    Polygon(
        locations=[(lat, lon) for lon, lat in ukraine.exterior.coords],
        color="#4c78a8",
        weight=2,
        fill_opacity=0.05,
        name="Ukrainian airspace, closed to civil traffic",
    )
)

for row in cells.itertuples(index=False):
    polygon = Polygon(
        locations=hexagon(row),
        color="white",
        weight=1,
        fill_color=to_hex(reds(float(row.share))),
        fill_opacity=0.8,
        name=f"{row.impacted} impacted aircraft out of {row.aircraft}",
    )
    m.add(polygon)
m
```

<!-- style {"colorbar": {"title": "share of aircraft with HCR > 0.2 NM", "colors": ["#fff5f0", "#fcbba1", "#fb694a", "#ca181d", "#67000d"], "labels": ["0%", "50%", "100%"]}} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/gnss-interference-6.json"></div>
<!-- /output -->

The darker the cell, the more aircraft impacted. Hardly any aircraft fly
over Ukraine (in blue): its airspace has been closed to civil traffic since
February 2022, and only three cells, with five aircraft at most, lie within
it. Hovering a cell shows the number of impacted aircraft, and the number
of aircraft in the cell. Aircraft which stop broadcasting their positions,
like `AF162`, do not appear in the cells where they lose them.

## Spoofing

Spoofed positions are harder to detect from their integrity: the aircraft
may trust them. They show up as jumps, far from the trajectory, at
impossible speeds. Where enough receivers pick up the signals of an
aircraft,
[multilateration](https://mode-s.org/aviationbook/chapters/background/surveillance-systems.html#multilateration)
gives an independent position, computed on the ground from the times of
arrival of the messages: it does not depend on satellite navigation. The
OpenSky Network computes such positions (MLAT below); Flightradar24 also
computes them with its own receivers, and merges them in its track, which
serves as another reference.

On the maps, each dot is a position received by the OpenSky Network,
coloured by its NIC, and joined to the next one in time order: the jumps
show as long straight lines.

### Over the Caucasus

On 1 June 2026, `DRU603` flies from Mineralnye Vody to Sochi, westwards
along the Caucasus. Its receiver is jammed (a NIC of 0), but the positions
it computes, hybridised with its inertial system, follow its route. From
time to time, positions jump over Georgia, more than 100 km south, with a
NIC of 9: these are spoofed.

```python
from traffic.core import Flight


def positions(table, icao24, callsign, query="lat == lat"):
    """Positions of a table (lat, lon, timestamp) as a Flight."""
    data = table.dropna(subset=["lat", "lon"]).query(query)
    data = data.rename(columns=dict(lat="latitude", lon="longitude"))
    data = data.assign(icao24=icao24, callsign=callsign)
    return Flight(data.sort_values("timestamp"))


raw = opensky.rawdata(
    "2026-06-01 10:00",
    "2026-06-01 11:05",
    icao24="151e31",
    Table=P,
    extra_columns=(P.lat, P.lon, P.alt, P.nic, P.hcr),
)
dru603 = raw.data.assign(
    timestamp=pd.to_datetime(raw.data.mintime.astype(float), unit="s", utc=True)
)
{
    "NIC 0 (jammed)": positions(dru603, "151e31", "DRU603", "nic == 0"),
    "NIC 7 or more": positions(dru603, "151e31", "DRU603", "nic >= 7"),
}
```

<!-- style {"layers": [{"color": "#4c78a8", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}, {"color": "#e45756", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/gnss-interference-7.json"></div>
<!-- /output -->

### Near Kaliningrad

On 15 November 2026, `WUK7522` flies from Vilnius to London Luton. East of
Kaliningrad, over Lithuania, its positions degrade, then stop for 20
minutes. When they come back, a few minutes of positions put the aircraft
over north-western Ukraine, whose airspace is closed, 400 km south-east of
its route:

```python
raw = opensky.rawdata(
    "2026-11-15 09:30",
    "2026-11-15 12:10",
    icao24="40804d",
    Table=P,
    extra_columns=(P.lat, P.lon, P.alt, P.nic, P.hcr),
)
wuk7522 = raw.data.assign(
    timestamp=pd.to_datetime(raw.data.mintime.astype(float), unit="s", utc=True)
)
before = wuk7522.query("timestamp < '2026-11-15 10:40Z'")  # Lithuania, Poland
(
    before.groupby(before.timestamp.dt.floor("2min"))
    .agg(
        positions=("lat", "size"),
        latitude=("lat", "median"),
        longitude=("lon", "median"),
        nic=("nic", lambda nic: nic.value_counts().to_dict()),
    )
    .round(2)
    .reset_index()
    .assign(timestamp=lambda df: df.timestamp.dt.strftime("%H:%M"))
)
```

<!-- output -->
<div class="dataframe" markdown>

| timestamp | positions | latitude | longitude | nic                        |
| --------- | --------: | -------: | --------: | -------------------------- |
| `09:34`   |        65 |    54.96 |     24.02 | {8: 65}                    |
| `09:36`   |       239 |    54.94 |     23.91 | {8: 239}                   |
| `09:38`   |       243 |    54.83 |     23.75 | {8: 243}                   |
| `09:40`   |       241 |    54.69 |     23.57 | {8: 233, 7: 4, 5: 2, 0: 2} |
| `09:42`   |       145 |    54.58 |     23.42 | {6: 84, 8: 51, 0: 8, 7: 2} |
| `10:04`   |        38 |    54.43 |      19.9 | {0: 26, 7: 12}             |
| `10:06`   |        93 |    51.17 |     24.24 | {0: 93}                    |
| `10:30`   |        93 |     53.5 |     14.41 | {0: 93}                    |
| `10:32`   |       240 |    53.47 |     14.15 | {8: 132, 0: 61, 6: 47}     |
| `10:34`   |       242 |    53.44 |     13.77 | {8: 242}                   |
| `10:36`   |       245 |     53.4 |     13.39 | {8: 244, 10: 1}            |
| `10:38`   |       243 |    53.37 |     13.02 | {8: 243}                   |

</div>
<!-- /output -->

```python
{
    "NIC 7 or more": positions(wuk7522, "40804d", "WUK7522", "nic >= 7"),
    "NIC 6 or less": positions(wuk7522, "40804d", "WUK7522", "nic < 7"),
}
```

<!-- style {"layers": [{"color": "#4c78a8", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}, {"color": "#e45756", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/gnss-interference-9.json"></div>
<!-- /output -->

The positions before and after the outage line up, at the speed of the
aircraft, south of Kaliningrad: the spoofed positions, with a low NIC, are
those over Ukraine.

### Checking with multilateration

The OpenSky Network computes positions by multilateration (MLAT) for
aircraft received by at least four of its receivers with synchronised
clocks, mostly in central Europe. They are stored in the
`readsb_mlat_sv` table, available since May 2026, with the time, the
`icao24` address and the position:

```python
def multilateration(icao24, start, stop):
    start = int(pd.Timestamp(start, tz="utc").timestamp())
    stop = int(pd.Timestamp(stop, tz="utc").timestamp())
    mlat = opensky.trino_client.query(
        "SELECT time, lat, lon FROM minio.osky.readsb_mlat_sv "
        f"WHERE icao24 = '{icao24}' AND hour >= {start - start % 3600} "
        f"AND hour < {stop} AND time BETWEEN {start} AND {stop}"
    )
    return mlat.assign(timestamp=pd.to_datetime(mlat.time, unit="s", utc=True))
```

There is no MLAT coverage over Lithuania, where `WUK7522` was spoofed. On
the same day, `BEL7PJ` flies from Vilnius to Brussels. Its positions
degrade right after take-off, jump over Kaliningrad and Latvia, then stop.
When they come back over Germany, at 12:05, they follow a route parallel
to the real one, about 110 km further south, with a NIC of 0. The MLAT
positions of the OpenSky Network (in purple) and the track of
Flightradar24, also computed by multilateration (in grey), show the actual
route: at 12:22, the receiver of the aircraft recovers, and its
positions join the actual route with a NIC of 8.

```python
from traffic.data.samples.fr24 import flight as fr24_flight

raw = opensky.rawdata(
    "2026-11-15 10:55",
    "2026-11-15 13:20",
    icao24="44ce61",
    Table=P,
    extra_columns=(P.lat, P.lon, P.alt, P.nic, P.hcr),
)
bel7pj = raw.data.assign(
    timestamp=pd.to_datetime(raw.data.mintime.astype(float), unit="s", utc=True)
)
bel7pj_mlat = multilateration("44ce61", "2026-11-15 10:55", "2026-11-15 13:20")
{
    "Flightradar24 (multilateration)": fr24_flight("42951cda"),
    "OpenSky MLAT": positions(bel7pj_mlat, "44ce61", "BEL7PJ"),
    "NIC 7 or more": positions(bel7pj, "44ce61", "BEL7PJ", "nic >= 7"),
    "NIC 6 or less": positions(bel7pj, "44ce61", "BEL7PJ", "nic < 7"),
}
```

<!-- style {"layers": [{"color": "#bab0ac", "weight": 3, "opacity": 0.8}, {"color": "#b279a2", "markers": true, "radius": 1.5, "opacity": 0, "max_points": 1500}, {"color": "#4c78a8", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}, {"color": "#e45756", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/gnss-interference-11.json"></div>
<!-- /output -->

Every five minutes until the receiver recovers, the median ADS-B position,
its NIC, and the median MLAT position:

```python
received = bel7pj.dropna(subset=["lat", "lon"]).query("timestamp < '2026-11-15 12:30Z'")
adsb = received.groupby(received.timestamp.dt.floor("5min")).agg(
    latitude=("lat", "median"), longitude=("lon", "median"), nic=("nic", "median")
)
mlat = bel7pj_mlat.groupby(bel7pj_mlat.timestamp.dt.floor("5min")).agg(
    mlat_latitude=("lat", "median"), mlat_longitude=("lon", "median")
)
adsb.join(mlat, how="inner").round(2).reset_index().assign(
    timestamp=lambda df: df.timestamp.dt.strftime("%H:%M")
)
```

<!-- output -->
<div class="dataframe" markdown>

| timestamp | latitude | longitude | nic | mlat_latitude | mlat_longitude |
| --------- | -------: | --------: | --: | ------------: | -------------: |
| `12:05`   |    51.86 |     13.33 | 0.0 |         52.85 |           14.0 |
| `12:10`   |    51.69 |     12.63 | 0.0 |         52.68 |          13.05 |
| `12:15`   |    51.48 |     11.81 | 0.0 |         52.52 |          12.21 |
| `12:20`   |     51.3 |     11.18 | 0.0 |         52.33 |          11.38 |
| `12:25`   |    52.09 |     10.33 | 8.0 |         52.19 |          10.75 |

</div>
<!-- /output -->

Another aircraft, `SAS739`, flies from Vilnius to Stockholm a few hours
later. Its positions freeze over Kaliningrad, and stay there while the
aircraft crosses the Baltic Sea: MLAT positions and the track of
Flightradar24 show it already descending towards Stockholm Arlanda.

```python
raw = opensky.rawdata(
    "2026-11-15 13:30",
    "2026-11-15 14:55",
    icao24="4aca73",
    Table=P,
    extra_columns=(P.lat, P.lon, P.alt, P.nic, P.hcr),
)
sas739 = raw.data.assign(
    timestamp=pd.to_datetime(raw.data.mintime.astype(float), unit="s", utc=True)
)
sas739_mlat = multilateration("4aca73", "2026-11-15 13:30", "2026-11-15 14:55")
{
    "Flightradar24 (multilateration)": fr24_flight("4295785c"),
    "OpenSky MLAT": positions(sas739_mlat, "4aca73", "SAS739"),
    "NIC 7 or more": positions(sas739, "4aca73", "SAS739", "nic >= 7"),
    "NIC 6 or less": positions(sas739, "4aca73", "SAS739", "nic < 7"),
}
```

<!-- style {"layers": [{"color": "#bab0ac", "weight": 3, "opacity": 0.8}, {"color": "#b279a2", "markers": true, "radius": 1.5, "opacity": 0, "max_points": 1500}, {"color": "#4c78a8", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}, {"color": "#e45756", "markers": true, "radius": 2, "opacity": 0.3, "max_points": 2000}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/gnss-interference-13.json"></div>
<!-- /output -->
