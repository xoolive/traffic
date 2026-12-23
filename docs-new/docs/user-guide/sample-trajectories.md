# Sample trajectories

The library includes a bundle of sample trajectories, recorded in various
situations. They serve as examples in the documentation, as data for the
tests, and as a baseline to compare the results of methods and algorithms.

All sample trajectories are available in the `traffic.data.samples` module.
The import returns a [`Flight`](../reference/api/traffic.core.flight.md) or a
[`Traffic`](../reference/api/traffic.core.traffic.md) collection, according to
the nature of the data:

```python
from traffic.data.samples import belevingsvlucht, quickstart

print(type(belevingsvlucht).__name__, type(quickstart).__name__)
```

<!-- output -->

```text
Flight Traffic
```

<!-- /output -->

This page presents the samples by category. Other pages of the documentation
use them in their examples: follow the links to see them at work.

## Featured trajectories

### Belevingsvlucht

On 30 May 2018, test flights were conducted along the future routes arriving at
and departing from Lelystad Airport, in the Netherlands. A Boeing 737 of
Transavia flew them to assess the noise exposure of the neighbouring towns
([NOS](https://nos.nl/artikel/2234200-op-1800-meter-een-vliegtuig-over-je-huis-hoe-is-dat-vandaag-de-test)). The aircraft performed
several approaches and climbs at low altitude, which makes this sample a
reference for [flight phases](flight-phases.md), [landing
attempts](runway-detection.md) and [holding patterns](holding-patterns.md).

```python
belevingsvlucht.map_leaflet(zoom=8)
```

<!-- style {"layers": [{"name": "belevingsvlucht", "max_points": 4000}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/sample-trajectories-2.json"></div>
<!-- /output -->

### Dreamliner Air France

Shortly after receiving its fifth Boeing 787 Dreamliner (`F-HRBE`), before it
entered service, Air France filmed it in flight over southern France on 1
December 2017, from a TBM 900 of Daher fitted with an 8K camera
([the video](https://www.youtube.com/watch?v=JkDsYkhCl-U)). Both trajectories
are (partly) available in the `dreamliner_airfrance` collection:

```python
from traffic.data.samples import dreamliner_airfrance

dreamliner_airfrance.summary(["icao24", "callsign", "start", "stop"]).eval()
```

<!-- output -->
<div class="dataframe" markdown>

| icao24   | callsign  | start                       | stop                        |
| -------- | --------- | --------------------------- | --------------------------- |
| `3900fb` | `FWKDL`   | `2017-12-01 14:40:33+00:00` | `2017-12-01 15:59:59+00:00` |
| `39c424` | `AFR787V` | `2017-12-01 12:47:57+00:00` | `2017-12-01 16:26:59+00:00` |

</div>
<!-- /output -->

The two trajectories intertwine over the Hérault, west of Montpellier, during
the shooting (the TBM 900, `F-WKDL`, in red):

```python
dreamliner = dreamliner_airfrance["39c424"]  # F-HRBE
tbm = dreamliner_airfrance["3900fb"]  # F-WKDL

m = dreamliner.map_leaflet(center=(43.5, 3.37), zoom=9)
m.add(tbm.leaflet(color="red"))
m
```

<!-- style {"layers": [{"name": "F-HRBE (Boeing 787-9)"}, {"name": "F-WKDL (TBM 900)"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/sample-trajectories-4.json"></div>
<!-- /output -->

The altitude profiles, clamped to 20,000 ft, show how the two aircraft fly
together during the shooting. The steps in the profiles are due to the low
sampling rate of the data:

```python
import altair as alt

shooting = dreamliner_airfrance.between("2017-12-01 14:40", "2017-12-01 15:40")
data = shooting.resample("5s").eval().data  # one point every 5 seconds
alt.Chart(data[["timestamp", "altitude", "callsign"]]).mark_line().encode(
    alt.X("utchoursminutes(timestamp)").title(None),
    alt.Y("altitude").scale(domain=(5000, 20000), clamp=True).title("altitude (in ft)"),
    alt.Color("callsign"),
).properties(width=600)
```

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/sample-trajectories-5.json"></div>
<!-- /output -->

### Drawings in the sky

Some pilots draw shapes with their trajectories, for a celebration, a
farewell or a message. Before Christmas 2017, an Airbus test flight traced
the outline of a Christmas tree over Germany (`airbus_tree`):

```python
from traffic.data.samples import airbus_tree

airbus_tree.map_leaflet(zoom=5)
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/sample-trajectories-6.json"></div>
<!-- /output -->

The `featured` category holds more of them:

- `anzac_day`: the rising sun of the Australian Army badge, drawn over
  Melbourne by a light aircraft (VH-OMS) on the morning of Anzac Day, 25 April
  2020, when the dawn services were cancelled
  ([NFSA](https://www.nfsa.gov.au/latest/anzac-day-lockdown-remembering-2020));
- `dreamliner_boeing`: the outline of a 787 across 22 states of the United
  States, during an 18-hour test flight of a Boeing 787-8 (N7874, `BOE004`)
  from Boeing Field, on 2 and 3 August 2017
  ([Fortune](https://fortune.com/2017/08/04/boeing-dreamliner-787-sky-drawing/));
- `easter_rabbit`: a rabbit over Berlin, drawn by a Flight Design CT ultralight
  (D-MUPY) before Easter, on 8 April 2020
  ([The National](https://www.thenationalnews.com/lifestyle/travel/happy-easter-from-the-sky-german-pilots-get-creative-by-drawing-bunnies-in-the-air-1.1005274));
- `elal747`: the outline of a Boeing 747 over the Mediterranean, southwest of
  Cyprus, on the last commercial flight of a 747 of El Al (`LY1747`, 4X-ELC),
  from Rome to Tel Aviv, on 3 November 2019
  ([Times of Israel](https://timesofisrael.com/in-sendoff-of-747-el-al-flight-sketches-jet-in-the-clouds));
- `kiwi`: a kiwi between the two islands of New Zealand, drawn by a Boeing
  787-9 of Air New Zealand (ZK-NZE) from Christchurch, on its Koru Care charity
  flight, on 15 May 2021
  ([1News](https://www.1news.co.nz/2021/05/15/air-new-zealand-charity-takes-50-kids-on-a-kiwi-tracing-mystery-adventure));
- `qantas747`: the flying kangaroo of Qantas over the Tasman Sea, off Sydney,
  on the farewell flight of its last Boeing 747 (VH-OEJ, `QFA7474`), on 22 July
  2020
  ([NPR](https://www.npr.org/2020/07/23/894542202/qantas-retires-its-last-747-with-a-dash-of-sky-art));
- `switzerland_map`: the borders of Switzerland, flown by two light aircraft
  (HB-KRA and HB-DGE) on 12 and 15 April 2020;
- `texas_longhorn`: the head of a longhorn inside the outline of Texas, drawn
  by a Piper Cherokee (N56821) from West Houston Airport, on 17 September 2017
  ([ABC13](https://abc13.com/sports/pilot-traces-longhorn-symbol-in-outline-of-texas/2429683));
- `thankyou`: a raised thumb with a medical cross, over southern Hungary, to
  thank healthcare workers during the COVID-19 epidemic, flown by a Magnus
  Fusion light aircraft (HA-XAE) on 27 March 2020
  ([Daily News Hungary](https://dailynewshungary.com/this-is-how-hungary-thanks-healthcare-workers-their-devotion-for-the-cause/));
- `turkish_flag`: the crescent and the star of the Turkish flag over central
  Anatolia, drawn by a Boeing 777 of Turkish Airlines (TC-JJF, `THY1920`) for
  the centenary of the Grand National Assembly of Turkey, on 23 April 2020
  ([Anadolu Agency](https://aa.com.tr/en/turkey/turkish-plane-draws-national-flag-in-anatolias-sky/1815773)).

```python
import pandas as pd
from traffic.core import Flight, Traffic
from traffic.data import samples

names = [
    "anzac_day",
    "dreamliner_boeing",
    "easter_rabbit",
    "elal747",
    "kiwi",
    "qantas747",
    "switzerland_map",
    "texas_longhorn",
    "thankyou",
    "turkish_flag",
]


def drawing(name: str) -> alt.Chart:
    sample = getattr(samples, name)
    flights = [sample] if isinstance(sample, Flight) else list(sample)
    # simplified lines, projected around the drawing (x and y in meters)
    data = Traffic(pd.concat(flight.simplify(1e3).data for flight in flights))
    data = data.compute_xy().data[["icao24", "timestamp", "x", "y"]]
    # the same scale on both axes: a square around the drawing
    half = max(data.x.max() - data.x.min(), data.y.max() - data.y.min()) / 2
    x0 = (data.x.max() + data.x.min()) / 2
    y0 = (data.y.max() + data.y.min()) / 2
    return (
        alt.Chart(data)
        .mark_line(strokeWidth=1.5)
        .encode(
            alt.X("x").scale(domain=(x0 - half, x0 + half)).axis(None),
            alt.Y("y").scale(domain=(y0 - half, y0 + half)).axis(None),
            alt.Detail("icao24"),
            alt.Order("timestamp"),
        )
        .properties(title=name, width=140, height=140)
    )


alt.concat(*(drawing(name) for name in names), columns=5)
```

<!-- style {"max_rows": 20000} -->

<!-- output -->
<div class="vega-chart" data-src="../assets/charts/sample-trajectories-7.json"></div>
<!-- /output -->

The `zero_gravity` sample, a parabolic flight of the Airbus A310 ZERO-G from
Bordeaux, with its parabolas over Brittany and Normandy, on 25 June 2020, is presented in the [gallery](../gallery/zero-gravity.md).

## Collections

The `collections` category holds `Traffic` collections, with many flights:

- `quickstart`: the traffic around Paris, between 12:00 and 15:00 UTC on 7
  October 2021, used in the [getting started](../getting-started.md) page and
  in the tutorials;
- `switzerland`: the traffic above 30,000 ft over Switzerland on 1 August 2018;
- `savan`: 18 flights of a calibration aircraft checking the VOR installations
  in France, in March and April 2022, along SAVAN trajectories (_Système
  Automatique de Vérification en vol des Aides à la Navigation aérienne_),
  presented in the [gallery](../gallery/savan.md).

```python
from traffic.data.samples import quickstart, savan, switzerland

pd.DataFrame(
    {
        "sample": name,
        "flights": len(collection),
        "start": f"{collection.start_time:%Y-%m-%d %H:%M}",
        "stop": f"{collection.end_time:%Y-%m-%d %H:%M}",
    }
    for name, collection in [
        ("quickstart", quickstart),
        ("switzerland", switzerland),
        ("savan", savan),
    ]
)
```

<!-- output -->
<div class="dataframe" markdown>

| sample        | flights | start              | stop               |
| ------------- | ------: | ------------------ | ------------------ |
| `quickstart`  |     238 | `2021-10-07 12:00` | `2021-10-07 14:59` |
| `switzerland` |    1244 | `2018-08-01 05:00` | `2018-08-01 21:59` |
| `savan`       |      18 | `2022-03-16 09:03` | `2022-04-15 15:21` |

</div>
<!-- /output -->

## Trajectories by category

All trajectories are accessible from the `traffic.data.samples` module, but
they are organised by categories, which are modules of their own:

```python
from pkgutil import iter_modules

print([category.name for category in iter_modules(samples.__path__)])
```

<!-- output -->

```text
['ambulances', 'calibration', 'collections', 'featured', 'firefighting', 'fr24', 'gliders', 'military', 'noisy', 'onground', 'performance', 'surveillance', 'surveys', 'tv_relay']
```

<!-- /output -->

In each category, `__all__` lists the available trajectories:

```python
from traffic.data.samples import surveys

print(surveys.__all__)
```

<!-- output -->

```text
['georeal_fyn_island', 'ign_fontainebleau', 'ign_lot_et_garonne', 'ign_mercantour', 'indiana', 'liguria', 'mecsek_mountains', 'pixair_toulouse', 'texas']
```

<!-- /output -->

The same trajectory is available from the module of its category and from the
root `samples` module, so both imports are valid:

```python
from traffic.data.samples import pixair_toulouse
from traffic.data.samples.surveys import pixair_toulouse
```

The `traffic` attribute of a category gathers all its trajectories in a
`Traffic` collection, with the name of each sample as `flight_id`:

```python
surveys.traffic.summary(["flight_id", "callsign", "start", "duration"]).eval()
```

<!-- output -->
<div class="dataframe" markdown>

| flight_id            | callsign | start                       | duration        |
| -------------------- | -------- | --------------------------- | --------------- |
| `georeal_fyn_island` | `OKVOK`  | `2018-04-19 07:31:00+00:00` | 0 days 03:28:50 |
| `ign_fontainebleau`  | `FGALN`  | `2019-02-27 08:51:13+00:00` | 0 days 07:13:08 |
| `ign_lot_et_garonne` | `FGALN`  | `2017-06-10 07:04:10+00:00` | 0 days 05:05:38 |
| `ign_mercantour`     | `FGALN`  | `2017-07-06 06:53:36+00:00` | 0 days 03:34:55 |
| `indiana`            | `N441FS` | `2018-07-08 13:03:44+00:00` | 0 days 05:08:42 |
| `liguria`            | `IGRAD`  | `2020-04-15 07:39:00+00:00` | 0 days 04:12:30 |
| `mecsek_mountains`   | `HAYCG`  | `2020-03-17 11:40:10+00:00` | 0 days 04:03:30 |
| `pixair_toulouse`    | `PXR31F` | `2019-03-31 08:52:04+00:00` | 0 days 04:40:30 |
| `texas`              | `N441FS` | `2018-10-27 14:38:40+00:00` | 0 days 04:35:15 |

</div>
<!-- /output -->

### Ambulances

Two flights of a helicopter of the Swiss Air-Rescue, Rega (`rega_sg` towards
St. Gallen, `rega_zh` around Zurich), and one of the SAMU in Toulouse
(`samu31`).

### Calibration

24 flights checking radio navigation aids at airports around the world, from
2017 to 2019 (see the [gallery](../gallery/calibration.md)).

### Firefighting

`calfire`: 186 flights of firefighting aircraft, mostly over California
during the fires of September 2020, from 8 to 14 September.

### Gliders

Gliders and motor gliders over Europe, all on 23 May 2019 (`sisteron` holds
four flights).

### Military

- `aircraft_carrier`: a C-2A Greyhound of the US Navy (`PSWRD35`) landing
  several times on an aircraft carrier at sea, south of San Diego, on 14
  September 2020, before returning to North Island: the position stops for
  minutes at deck height, then moves along with the ship;
- `inflight_refuelling`: a C-135FR tanker of the French Air Force (`FAF4011`)
  on racetrack orbits at 23,000 ft over central France, as for air-to-air
  refuelling, before returning to Istres, on 30 June 2020.

### Noisy

Trajectories with erroneous data, for [cleaning](cleaning.md) and
[filtering](filtering.md): `noisy_ground`, `noisy_landing`, `noisy_spoofing`,
`noisy_takeoff`, `noisy_time_issue`.

### On the ground

`zurich_airport`: ten flights on the ground at Zurich airport and around it,
used for [runway detection](runway-detection.md).

### Performance

`fuelflow_a320`: a flight of an Airbus A320 with fuel flow, weight and
attitude, but no position.

### Surveillance

`border_control`: a surveillance flight over the Strait of Dover, by a
Tekever AR5 drone (G-TEKV) flying for the UK Border Force.

### Surveys

Aerial surveys in Denmark, France, Hungary, Italy and the United States (see
the table above).

### Television relays

Aircraft relaying television signals: `tour_de_france` (see the
[gallery](../gallery/tour-de-france.md)) and `vasaloppet`, a ski race in
Sweden, on 1 March 2020.

## Recorded on board

Four flights of Air France were recorded on board, with their flight plans:
`af162` (Paris to Tokyo Haneda), `af279` (Tokyo Haneda to Paris), `af333`
(Boston to Paris) and `af342` (Paris to Montréal). Each comes as decoded
positions, and as raw Mode S frames (`af162_raw`, etc.), which the
[GNSS interference](gnss-interference.md) page decodes.

`af7402`, from Paris to Toulouse on 6 July 2024 (an Airbus A321, F-GMZC),
holds all the frames received on board, each with its decoded content: the
positions, and the Comm-B replies (`bds` column) used in the
[resampling](resampling.md) page and in the tests of the filters.

## Other sources

- `samples.fr24`: trajectories saved from Flightradar24, loaded with
  `flight("4295732f")`, for example in the [GNSS
  interference](gnss-interference.md) page;
- `lfbo_tma`: an airspace around Toulouse airport (despite its name, the flight
  information sector SIV Toulouse, from the surface to FL145).
