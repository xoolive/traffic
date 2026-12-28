# Airspace information

Airspaces are volumes of the sky, between a lower and an upper level,
where specific rules apply: flight information regions, control areas
(CTA, TMA, CTR), sectors of the control centres and of the approach units,
restricted and danger areas, free route areas. See
[airspace structure](https://mode-s.org/aviationbook/chapters/background/airspace-structure.html).

`airspaces` reads them with the [resolver](navigation.md#resolver-structure),
from the AIRAC data of EUROCONTROL, of China, of the FAA, of France (SIA) and
of the states read by aiploader (see
[sources of data](navigation.md#sources-of-data)): `airspaces.get()` (or
`airspaces[...]`) returns an
[`Airspace`](../reference/api/traffic.core.airspace.md), the union of its
volumes, as one `ExtrudedPolygon` per range of levels. `source()` (or
`source=`) restricts them to one source, and `when=` selects the AIRAC cycle
(or the edition) in effect at a date.

| Source                | Airspaces                                                    | Access            |
| --------------------- | ------------------------------------------------------------ | ----------------- |
| `eurocontrol_aixm`    | all the airspaces of the EUROCONTROL area                    | limited           |
| `eurocontrol_ddr`     | sectors and airspaces as used by the Network Manager         | limited           |
| `eaipchina_aixm`      | the airspaces of China                                       | upon registration |
| `open_aixm_<country>` | the airspaces of Germany, Spain, the United Kingdom, Georgia | open              |
| `faa_nasr`            | the special use airspaces of the United States               | open              |
| `faa_arcgis`          | classes B, C, D, E and special use airspaces                 | open              |
| `sia_france`          | the export of the SIA (France), read as published            | free account      |
| `aiploader_france`    | the airspaces of the French AIP (export of the SIA)          | free account      |
| `aiploader_china`     | Tianjin Binhai (ZBTJ), from the eAIP of China                | upon registration |
| `aiploader_japan`…    | the airspaces of the AIP of other states                     | depends           |

## Levels of the volumes

Whatever the source, the levels of a volume are flight levels (hundreds of
feet): altitudes in feet or metres are converted, and heights above the
surface are counted as altitudes (too low over high ground). A volume from
the ground (`GND`, `SFC`), or without lower limit in the source, starts at
0; a volume without upper limit (`UNL`, `FL999`), or without upper limit in
the source, goes up to infinity (`inf`).

## Composed airspaces

The airspaces of EUROCONTROL are made of others: the control area of
Bordeaux (`LFBBCTA`) is the union of 42 airspaces, 69 volumes in all, each
with its levels. `get()` merges them into four volumes, one per range of
levels, each with its own footprint:

```python
from traffic.data import airspaces

bordeaux = airspaces.source("eurocontrol_aixm")["LFBBCTA"]
print(bordeaux.designator, bordeaux.name, bordeaux.type)
print([(e.lower, e.upper) for e in bordeaux])
```

<!-- output -->

```text
LFBBCTA BORDEAUX U/ACC CTA
[(145.0, 195.0), (195.0, 265.0), (265.0, 275.0), (275.0, inf)]
```

<!-- /output -->

On a map, one layer per range of levels (hover a volume for its levels;
`level()` writes an infinite upper level as `UNL`):

```python
from ipyleaflet import LayerGroup, Map, Polygon
from ipywidgets import HTML


def level(fl):
    return "UNL" if fl == float("inf") else f"FL{fl:.0f}"


colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]
m = Map(center=(44.6, 0.3), zoom=6)
for volume, color in zip(bordeaux, colors):
    levels = f"{level(volume.lower)} to {level(volume.upper)}"
    polygon = Polygon(
        locations=[(lat, lon) for lon, lat in volume.polygon.exterior.coords],
        color=color,
        weight=2,
        fill_opacity=0.08,
    )
    polygon.popup = HTML(f"LFBBCTA {levels}")
    m.add(LayerGroup(name=levels, layers=[polygon]))
m
```

<!-- style {"layers": [{"color": "#4c78a8"}, {"color": "#f58518"}, {"color": "#54a24b"}, {"color": "#e45756"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-2.json"></div>
<!-- /output -->

## Designators shared by several airspaces

All the airspaces of a designator and of the same type, in the source of
the best match, make one airspace: the parts of a restricted area, the
modular areas of the French AIP. Airspaces of different types sharing a
designator are not merged: the FIR and the UIR of Paris (`LFFF`), the CTR of
Blagnac and the TMA of Toulouse (`LFBO`) in the French AIP. Then `get()`
lists them, and `type_=` (or `airspaces.type()`) chooses one; `union=True`
returns their union.

```python
try:
    airspaces.get("LFFF", source="eurocontrol_aixm")
except LookupError as error:
    print(error)
```

<!-- output -->

```text
LFFF is the designator of airspaces of several types in eurocontrol_aixm: FIR (PARIS FIR), UIR (FRANCE UIR). Choose one with type_="FIR", or their union with union=True.
```

<!-- /output -->

```python
fir = airspaces.get("LFFF", source="eurocontrol_aixm", type_="FIR")
print(fir.type, [(e.lower, e.upper) for e in fir])
```

<!-- output -->

```text
FIR [(0.0, 195.0)]
```

<!-- /output -->

The `group()` function draws airspaces as a layer of the map, one colour per
layer, with their designator, name and levels on hover; it is used for all
the maps below. The FIR of Paris (up to FL195) and the UIR of France above
it:

```python
def group(name, items, color):
    layer = LayerGroup(name=name)
    for airspace in items:
        polygon = airspace.leaflet(color=color, weight=2, fill_opacity=0.08)
        lower = min(e.lower for e in airspace)
        upper = max(e.upper for e in airspace)
        levels = f"{level(lower)}-{level(upper)}"
        polygon.popup = HTML(f"{airspace.designator} {airspace.name} {levels}")
        layer.add(polygon)
    return layer


uir = airspaces.get("LFFF", source="eurocontrol_aixm", type_="UIR")
m = Map(center=(46.5, 2.5), zoom=5)
m.add(group("FRANCE UIR (LFFF)", [uir], "#f58518"))
m.add(group("PARIS FIR (LFFF)", [fir], "#4c78a8"))
m
```

<!-- style {"layers": [{"color": "#f58518"}, {"color": "#4c78a8"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-5.json"></div>
<!-- /output -->

## Free route areas

`airspaces.fra` (or `freeroute`) selects the free route areas:

```python
from traffic.data import freeroute

france = freeroute.data.drop_duplicates("designator").query(
    "designator.str.startswith('LF')"
)
france[["designator", "name", "type", "lower", "upper"]]
```

<!-- output -->
<div class="dataframe" markdown>

| designator | name                  | type  | lower | upper |
| ---------- | --------------------- | ----- | ----: | ----: |
| `LFFRASW`  | `LFBB FRA`            | `RAS` | 195.0 |   inf |
| `LFFRANE`  | `LFEE FRA NORTH EAST` | `RAS` | 195.0 |   inf |
| `LFFRAN`   | `LFRR FRA NORTH`      | `RAS` | 305.0 |   inf |
| `LFFRANW`  | `LFRR FRA WEST`       | `RAS` | 195.0 |   inf |
| `LFFRASE`  | `LFMM FRA`            | `RAS` | 195.0 |   inf |
| `LFFRAE`   | `LFEE FRA`            | `RAS` | 195.0 |   inf |
| `LFFRAC`   | `LF FRA PARIS`        | `RAS` | 195.0 |   inf |

</div>
<!-- /output -->

The seven areas, from FL195 (FL305 for `LFFRAN`) upwards:

```python
m = Map(center=(46.5, 2.5), zoom=5)
areas = [freeroute[designator] for designator in france.designator]
m.add(group("Free route areas of France", areas, "#54a24b"))
m
```

<!-- style {"layers": [{"color": "#54a24b"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-7.json"></div>
<!-- /output -->

## Sources of airspaces

### EUROCONTROL AIXM

The AIXM data set of EUROCONTROL has all the airspaces of its area. Around
Toulouse, the approach (`LFBOTMA`, named `SIV TOULOUSE`) and the flight
information sector (`LFBOFIS`):

```python
aixm = airspaces.source("eurocontrol_aixm").search("TOULOUSE").data
aixm.drop_duplicates(["designator", "lower", "upper"])[
    ["designator", "name", "type", "lower", "upper"]
]
```

<!-- output -->
<div class="dataframe" markdown>

| designator | name           | type     | lower | upper |
| ---------- | -------------- | -------- | ----: | ----: |
| `LFBOTMA`  | `SIV TOULOUSE` | `TMA`    | 115.0 | 145.0 |
| `LFBOTMA`  | `SIV TOULOUSE` | `TMA`    |   0.0 | 115.0 |
| `LFBOTMA`  | `SIV TOULOUSE` | `TMA`    |   0.0 | 145.0 |
| `LFBOTMA`  | `SIV TOULOUSE` | `TMA`    |   0.0 |  65.0 |
| `LFBOFIS`  | `TOULOUSE FIS` | `SECTOR` | 115.0 | 145.0 |
| `LFBOFIS`  | `TOULOUSE FIS` | `SECTOR` |   0.0 | 115.0 |
| `LFBOFIS`  | `TOULOUSE FIS` | `SECTOR` |   0.0 | 145.0 |
| `LFBOFIS`  | `TOULOUSE FIS` | `SECTOR` |   0.0 |  65.0 |

</div>
<!-- /output -->

```python
lfbotma = airspaces.get("LFBOTMA", source="eurocontrol_aixm", when="2026-12-01")
print([(e.lower, e.upper) for e in lfbotma])
```

<!-- output -->

```text
[(0.0, 65.0), (65.0, 115.0), (115.0, 145.0)]
```

<!-- /output -->

```python
m = Map(center=(43.6, 1.4), zoom=7)
m.add(group("EUROCONTROL AIXM (LFBOTMA)", [lfbotma], "#4c78a8"))
m
```

<!-- style {"layers": [{"color": "#4c78a8"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-10.json"></div>
<!-- /output -->

### EUROCONTROL DDR

The environment data of the DDR describe the sectors as the Network Manager
uses them: the approach of Toulouse is cut into an east (`LFBOAE`) and a
west (`LFBOAW`) sector. The archives of past cycles are kept: here, AIRAC 2111.

```python
ddr = {
    code: airspaces.get(code, source="eurocontrol_ddr", when="2021-11-10")
    for code in ["LFBOAE", "LFBOAW"]
}
for code, sector in ddr.items():
    print(code, [(e.lower, e.upper) for e in sector])
```

<!-- output -->

```text
LFBOAE [(20.0, 145.0)]
LFBOAW [(0.0, 145.0)]
```

<!-- /output -->

```python
m = Map(center=(43.6, 1.4), zoom=7)
m.add(group("DDR, east (LFBOAE)", [ddr["LFBOAE"]], "#f58518"))
m.add(group("DDR, west (LFBOAW)", [ddr["LFBOAW"]], "#4c78a8"))
m
```

<!-- style {"layers": [{"color": "#f58518"}, {"color": "#4c78a8"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-12.json"></div>
<!-- /output -->

### China

The airspaces of the AIP data set of China (`eaipchina_aixm`) are read in the
same way, by their designator, with the cycle in effect at a date:

```py
airspaces.get("ZGZU", source="eaipchina_aixm", when="2026-12-01")  # Guangzhou FIR
```

!!! warning "Terms of use"

    The AIP data set of China is distributed to registered users, and marked
    as a trial: it is not to be used for operations. No data derived from
    it is shown here.

The airspaces of Tianjin Binhai extracted from the eAIP of China by aiploader
are shown [below](#tianjin-binhai-zbtj).

### FAA

`faa_nasr`, the NASR subscription, has the special use airspaces: military
operations areas (`MOA`), restricted (`R`), warning (`W`), alert (`A`) and
prohibited (`P`) areas, national security areas (`NSA`). Their levels are
published in feet or in flight levels, converted here:

```python
nasr = airspaces.source("faa_nasr").search("CAMP PENDLETON").data
nasr[["designator", "name", "type", "lower", "upper"]]
```

<!-- output -->
<div class="dataframe" markdown>

| designator | name                         | type | lower | upper |
| ---------- | ---------------------------- | ---- | ----: | ----: |
| `R2503C`   | `R-2503C CAMP PENDLETON, CA` | `R`  | 150.0 | 270.0 |
| `R2503D`   | `R-2503D CAMP PENDLETON, CA` | `R`  |  20.0 | 110.0 |
| `R2503A`   | `R-2503A CAMP PENDLETON, CA` | `R`  |   0.0 |  20.0 |
| `R2503B`   | `R-2503B CAMP PENDLETON, CA` | `R`  |   0.0 | 150.0 |

</div>
<!-- /output -->

```python
pendleton = [
    airspaces.get(code, source="faa_nasr") for code in nasr.designator
]
m = Map(center=(33.3, -117.4), zoom=9)
m.add(group("FAA NASR (R-2503)", pendleton, "#e45756"))
m
```

<!-- style {"layers": [{"color": "#e45756"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-14.json"></div>
<!-- /output -->

`faa_arcgis`, the layers of the open data portal of the FAA, adds the
classes of airspace (B, C, D, E) around the airports. Its layers (about
700 MB) are downloaded on request into a folder, then read in a few
minutes:

```py
from traffic.data import resolver

resolver.download_faa_arcgis("~/Documents/data/airac/faa_arcgis")  # once
resolver.faa(arcgis="~/Documents/data/airac/faa_arcgis")
sfo = airspaces.source("faa_arcgis").search("SAN FRANCISCO CLASS B").data
sfo[["designator", "name", "type", "lower", "upper"]]
```

<!-- run with output
from traffic.data import resolver

resolver.faa(arcgis="~/Documents/data/airac/faa_arcgis")
sfo = airspaces.source("faa_arcgis").search("SAN FRANCISCO CLASS B").data
sfo[["designator", "name", "type", "lower", "upper"]]
-->

<!-- output -->
<div class="dataframe" markdown>

| designator | name                    | type    | lower | upper |
| ---------- | ----------------------- | ------- | ----: | ----: |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |   0.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  15.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  16.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  21.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  21.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  23.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  30.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  30.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  40.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  50.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  60.0 | 100.0 |
| `SFO`      | `SAN FRANCISCO CLASS B` | `CLASS` |  50.0 | 100.0 |

</div>
<!-- /output -->

The class B of San Francisco is a "wedding cake": the floor of each volume
rises with the distance to the airport, up to a common ceiling at FL100
(10000 ft).

```python
m = Map(center=(37.6, -122.3), zoom=9)
floors = LayerGroup(name="San Francisco class B")
for row in sfo.sort_values("lower").itertuples():
    polygon = Polygon(
        locations=[(lat, lon) for lon, lat in row.coordinates],
        color="#4c78a8",
        weight=1,
        fill_opacity=0.1,
    )
    polygon.popup = HTML(f"{level(row.lower)} to {level(row.upper)}")
    floors.add(polygon)
m.add(floors)
m
```

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-16.json"></div>
<!-- /output -->

### aiploader

[aiploader](https://github.com/open-aviation/aiploader) reads the AIPs of states
which do not publish AIXM data, and for France the export of the AIP
published by the SIA: about 4100 airspaces, each with its volumes (the parts of a
TMA, the layers of a CTA), as `aiploader_france`. An airspace is found by
its designator (`LFBOFS1`) or by its type and its name (`SIV TOULOUSE`):

```python
siv = airspaces.get("SIV TOULOUSE", source="aiploader_france", when="2026-12-01")
print(siv.designator, [(e.lower, e.upper) for e in siv])
```

<!-- output -->

```text
LFBOFS1 [(0.0, 115.0)]
```

<!-- /output -->

The export of the SIA is also read as it is published, without aiploader,
as `sia_france` (`resolver.sia_france(path)`, or `[airac.sia_france]` in the
configuration file), with the same airspaces. In both sources, the sites
defined by a point only (model flying, parachuting) have a `point` and no
polygon: `get()` makes no airspace of them.

The TMA of Toulouse is made of 17 volumes, between 2000 ft and FL115,
merged into seven ranges of levels; a limit published as the higher of two
(`3000ft AMSL` or `FL 065`) is the higher one. Its designator, `LFBO`, is
also the one of the CTR of Blagnac: the name chooses the TMA, `type_="CTR"`
the CTR.

```python
tma = airspaces.get("TMA TOULOUSE", source="aiploader_france", when="2026-12-01")
print([(e.lower, e.upper) for e in tma])
```

<!-- output -->

```text
[(20.0, 24.0), (24.0, 25.0), (25.0, 30.0), (30.0, 35.0), (35.0, 40.0), (40.0, 65.0), (65.0, 115.0)]
```

<!-- /output -->

The SIV, the TMA, and the CTR of Blagnac, here from `sia_france`:

```python
ctr = airspaces.get("LFBO", source="sia_france", type_="CTR", when="2026-12-01")
m = Map(center=(43.6, 1.4), zoom=8)
m.add(group("aiploader France (SIV)", [siv], "#f58518"))
m.add(group("aiploader France (TMA)", [tma], "#54a24b"))
m.add(group("SIA France (CTR LFBO)", [ctr], "#e45756"))
m
```

<!-- style {"layers": [{"color": "#f58518"}, {"color": "#54a24b"}, {"color": "#e45756"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-19.json"></div>
<!-- /output -->

The approach of Toulouse is cut into eleven sectors (`LFBOAE1` to `LFBOAE5`,
`LFBOAW1` to `LFBOAW4`, `LFBOEB`, `LFBOWB`):

```python
sectors = airspaces.source("aiploader_france").type("SECTOR").search("LFBO").data
sectors[["designator", "name", "type", "lower", "upper"]]
```

<!-- output -->
<div class="dataframe" markdown>

| designator | name   | type     | lower | upper |
| ---------- | ------ | -------- | ----: | ----: |
| `LFBOAE1`  | `AE 1` | `SECTOR` |   0.0 | 145.0 |
| `LFBOAW1`  | `AW 1` | `SECTOR` |   0.0 | 145.0 |
| `LFBOAE2`  | `AE 2` | `SECTOR` |   0.0 | 145.0 |
| `LFBOAW2`  | `AW 2` | `SECTOR` |   0.0 | 145.0 |
| `LFBOAE3`  | `AE 3` | `SECTOR` |  75.0 | 145.0 |
| `LFBOAW3`  | `AW 3` | `SECTOR` |  75.0 | 145.0 |
| `LFBOAE4`  | `AE 4` | `SECTOR` | 115.0 | 145.0 |
| `LFBOAW4`  | `AW 4` | `SECTOR` | 115.0 | 145.0 |
| `LFBOAE5`  | `AE 5` | `SECTOR` | 115.0 | 145.0 |
| `LFBOEB`   | `EB`   | `SECTOR` |   0.0 |  75.0 |
| `LFBOWB`   | `WB`   | `SECTOR` |   0.0 |  75.0 |

</div>
<!-- /output -->

```python
approach = {
    code: airspaces.get(code, source="aiploader_france", when="2026-12-01")
    for code in sectors.designator
}
m = Map(center=(43.6, 1.4), zoom=7)
for name, prefix, color in [
    ("East (LFBOAE1 to 5)", "LFBOAE", "#f58518"),
    ("West (LFBOAW1 to 4)", "LFBOAW", "#4c78a8"),
    ("Below FL75 (LFBOEB, LFBOWB)", ("LFBOEB", "LFBOWB"), "#54a24b"),
]:
    items = [a for code, a in approach.items() if code.startswith(prefix)]
    m.add(group(name, items, color))
m
```

<!-- style {"layers": [{"color": "#f58518"}, {"color": "#4c78a8"}, {"color": "#54a24b"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-21.json"></div>
<!-- /output -->

The other states are read in the same way, e.g. the TMA of Seoul in the AIP
of Korea, from 1000 ft to FL185:

```python
seoul = airspaces.get("TMA SEOUL", source="aiploader_korea", when="2026-12-23")
print([(e.lower, e.upper) for e in seoul])
```

<!-- output -->

```text
[(10.0, 45.0), (45.0, 65.0), (65.0, 75.0), (75.0, 95.0), (95.0, 115.0), (115.0, 175.0), (175.0, 185.0)]
```

<!-- /output -->

```python
m = Map(center=(37.4, 126.9), zoom=8)
m.add(group("aiploader Korea (TMA SEOUL)", [seoul], "#4c78a8"))
m
```

<!-- style {"layers": [{"color": "#4c78a8"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-23.json"></div>
<!-- /output -->

#### Tianjin Binhai (ZBTJ)

The eAIP of China is only open to registered users (a login is needed), and
aiploader extracts from it (`aiploader_china`) the airspaces of section ENR
(the control areas, the approach control areas and their sectors, the
prohibited, restricted and danger areas) and those of a few airports (AD
2.17). At Tianjin Binhai (`ZBTJ`): the control zone (`CTR ZBTJ`), the
approach control area (`ZBTJAPP`), cut into three sectors (`ZBTJAP01` to
`ZBTJAP03`, the first two in a northern and a southern part), and a fuel
dumping area. The designator of the airspaces of an airport is its code
(`ZBTJ`), and their identifier adds their type (`CTR ZBTJ`, `FUEL DUMPING
ZBTJ`), to get one of them with `airspaces.get()`. Their levels are
published in metres (600 m for the CTR, 4500 m for the approach), converted
to flight levels:

```python
tianjin = airspaces.source("aiploader_china").search("ZBTJ").data
tianjin[["designator", "name", "type", "lower", "upper"]].round(1)
```

<!-- output -->
<div class="dataframe" markdown>

| designator  | name                                 | type           | lower | upper |
| ----------- | ------------------------------------ | -------------- | ----: | ----: |
| `ZBTJ`      | `Tianjin tower control area`         | `CTR`          |   0.0 |  19.7 |
| `ZBTJ`      | `Fuel dumping area`                  | `FUEL DUMPING` | 131.2 |   inf |
| `ZBTJAP01N` | `Tianjin Approach Control Area AP01` | `SECTOR`       |   0.0 |  49.2 |
| `ZBTJAP01S` | `Tianjin Approach Control Area AP01` | `SECTOR`       |   0.0 |  49.2 |
| `ZBTJAP02N` | `Tianjin Approach Control Area AP02` | `SECTOR`       |   0.0 | 128.0 |
| `ZBTJAP02S` | `Tianjin Approach Control Area AP02` | `SECTOR`       |   0.0 | 128.0 |
| `ZBTJAP03`  | `Tianjin Approach Control Area AP03` | `SECTOR`       |   0.0 | 147.6 |
| `ZBTJAPP`   | `Tianjin Approach Control Area`      | `TMA`          |   0.0 | 147.6 |

</div>
<!-- /output -->

The approach control area of Tianjin, its sectors and its control zone,
with the `group()` function defined [above](#designators-shared-by-several-airspaces):

```python
def china(*codes):
    return [
        airspaces.get(code, source="aiploader_china", when="2026-12-23")
        for code in codes
    ]


m = Map(center=(39.1, 117.35), zoom=8)
m.add(group("Approach (ZBTJAPP)", china("ZBTJAPP"), "#4c78a8"))
parts = [f"ZBTJAP0{i}{part}" for i in (1, 2) for part in "NS"] + ["ZBTJAP03"]
m.add(group("Sectors (ZBTJAP01 to 03)", china(*parts), "#f58518"))
m.add(group("CTR ZBTJ", china("CTR ZBTJ"), "#e45756"))
m
```

<!-- style {"layers": [{"color": "#4c78a8"}, {"color": "#f58518"}, {"color": "#e45756"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-25.json"></div>
<!-- /output -->

#### Tokyo Haneda (RJTT)

The AIP of Japan (`aiploader_japan`) describes the control zone of Tokyo
International Airport (`CTR TOKYO`, up to 3000 ft), within the approach
control area of Tokyo (`APP Tokyo`: 19 volumes up to FL240, with floors from
the surface to FL180), next to the control zones of
Narita, of the bases of Atsugi, Kisarazu and Shimofusa, and to the
approach area of Yokota:

```python
codes = [
    "CTR TOKYO",
    "APP Tokyo",
    "CTR NARITA",
    "CTR ATSUGI",
    "CTR KISARAZU",
    "CTR SHIMOFUSA",
    "APP Yokota",
]
japan = airspaces.source("aiploader_japan").data.query("designator in @codes")
japan.groupby(["designator", "name", "type"], sort=False).agg(
    volumes=("lower", "size"), lower=("lower", "min"), upper=("upper", "max")
).reset_index()
```

<!-- output -->
<div class="dataframe" markdown>

| designator      | name        | type  | volumes | lower | upper |
| --------------- | ----------- | ----- | ------: | ----: | ----: |
| `APP Tokyo`     | `Tokyo`     | `APP` |      19 |   0.0 | 240.0 |
| `APP Yokota`    | `Yokota`    | `APP` |       6 |   0.0 | 230.0 |
| `CTR ATSUGI`    | `ATSUGI`    | `CTR` |       2 |   0.0 |  60.0 |
| `CTR KISARAZU`  | `KISARAZU`  | `CTR` |       3 |   0.0 |  20.0 |
| `CTR NARITA`    | `NARITA`    | `CTR` |       1 |   0.0 |  30.0 |
| `CTR SHIMOFUSA` | `SHIMOFUSA` | `CTR` |       2 |   0.0 |  35.0 |
| `CTR TOKYO`     | `TOKYO`     | `CTR` |       1 |   0.0 |  30.0 |

</div>
<!-- /output -->

```python
def tokyo(*codes):
    return [
        airspaces.get(code, source="aiploader_japan", when="2026-12-24")
        for code in codes
    ]


m = Map(center=(35.55, 139.8), zoom=9)
m.add(group("Approach (APP Tokyo)", tokyo("APP Tokyo"), "#4c78a8"))
m.add(group("Approach (APP Yokota)", tokyo("APP Yokota"), "#72b7b2"))
others = ["CTR NARITA", "CTR ATSUGI", "CTR KISARAZU", "CTR SHIMOFUSA"]
m.add(group("Other control zones", tokyo(*others), "#f58518"))
m.add(group("CTR TOKYO (Haneda)", tokyo("CTR TOKYO"), "#e45756"))
m
```

<!-- style {"layers": [{"color": "#4c78a8"}, {"color": "#72b7b2"}, {"color": "#f58518"}, {"color": "#e45756"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-27.json"></div>
<!-- /output -->

## Comparing the sources

The same airspace may be drawn differently by each source. Here, around
Toulouse, the approach of the AIXM data set of EUROCONTROL (`LFBOTMA`, from
the surface to FL145, 33227 km²) and, from the French AIP, the SIV (up to
FL115), the TMA, and the eleven sectors of the approach (up to FL145), with
the `group()` function defined above. The
sectors cover 97% of `LFBOTMA`, the SIV 84% of it: the AIXM airspace is the
footprint of the approach unit, the French AIP describes its pieces.

```python
m = Map(center=(43.5, 1.4), zoom=7)
m.add(group("EUROCONTROL AIXM (LFBOTMA)", [lfbotma], "#4c78a8"))
m.add(group("aiploader France (SIV)", [siv], "#f58518"))
m.add(group("aiploader France (TMA)", [tma], "#54a24b"))
m.add(group("aiploader France (sectors)", approach.values(), "#e45756"))
m
```

<!-- style {"layers": [{"color": "#4c78a8"}, {"color": "#f58518"}, {"color": "#54a24b"}, {"color": "#e45756"}]} -->

<!-- output -->
<div class="leaflet-map" data-src="../assets/maps/airspace-28.json"></div>
<!-- /output -->

<!--
The outputs of the code blocks are generated by
docs-new/tools/generate_page_outputs.py:

    uv run --no-sync docs-new/tools/generate_page_outputs.py user-guide/airspace.md
-->
