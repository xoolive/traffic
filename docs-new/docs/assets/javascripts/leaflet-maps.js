// Render the Leaflet maps of a page:
// <div class="leaflet-map" data-src="path/to/points.json"></div>
// The file holds {"columns": [...], "points": [[...], ...]}: one row per
// position, with longitude, latitude, count (the number of lines sharing this
// position), first and last timestamps, and the reception time if known.
// Alternatively, it holds {"tracks": [{name, color, markers, radius, points}, ...]}:
// several trajectories to compare, with points as [longitude, latitude,
// timestamp], optionally dashed, and an optional initial view
// ({center: [latitude, longitude], zoom}); each track can be shown or hidden from the layer control.
const leafletMaps = new Map();

// OpenStreetMap tiles; in dark mode, the tiles are inverted in CSS
const TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';

function tileLayer() {
  return L.tileLayer(TILES, { attribution: ATTRIBUTION, maxZoom: 19 });
}

function pointTooltip(properties) {
  const { count, first, last, received } = properties;
  const lastPosition = received
    ? `<br><code>last_position</code> ${received}`
    : "";
  if (count === 1) {
    return `<code>timestamp</code> ${first}${lastPosition}`;
  }
  return (
    `<b>${count} lines with this position</b><br>` +
    `<code>timestamp</code> ${first} to ${last}${lastPosition}`
  );
}

function legendControl() {
  const legend = L.control({ position: "bottomright" });
  legend.onAdd = () => {
    const div = L.DomUtil.create("div", "leaflet-map-legend");
    div.innerHTML =
      '<span class="dot single"></span> one line per position<br>' +
      '<span class="dot repeated"></span> position repeated on several lines';
    return div;
  };
  return legend;
}

function renderTracks(map, tracks) {
  const overlays = {};
  const bounds = L.latLngBounds([]);
  for (const track of tracks) {
    // null points cut the line (gaps in the data)
    const segments = [[]];
    for (const point of track.points) {
      if (point === null) segments.push([]);
      else segments[segments.length - 1].push([point[1], point[0]]);
    }
    const coordinates = segments.flat();
    const layer = L.layerGroup([
      L.polyline(segments, {
        color: track.color,
        weight: track.markers ? 1.5 : 2.5,
        opacity: track.markers ? 0.8 : 0.9,
        dashArray: track.dashed ? "8 6" : null,
      }),
    ]);
    if (track.markers) {
      for (const [lon, lat, timestamp] of track.points.filter(Boolean)) {
        L.circleMarker([lat, lon], {
          radius: track.radius ?? 2.5,
          color: track.color,
          weight: 1,
          fillOpacity: 0.9,
        })
          .bindTooltip(`<code>timestamp</code> ${timestamp}`)
          .addTo(layer);
      }
    }
    layer.addTo(map);
    const swatch = track.markers
      ? `<span class="dot" style="background:${track.color}"></span>`
      : `<span class="line" style="border-top: 3px ${
          track.dashed ? "dashed" : "solid"
        } ${track.color}"></span>`;
    overlays[`${swatch} ${track.name}`] = layer;
    coordinates.forEach((c) => bounds.extend(c));
  }
  L.control
    .layers(null, overlays, { collapsed: false, position: "bottomright" })
    .addTo(map);
  return bounds;
}

async function renderLeafletMap(element) {
  leafletMaps.get(element)?.map.remove();
  const response = await fetch(element.dataset.src);
  const data = await response.json();
  const map = L.map(element, { preferCanvas: true });
  tileLayer().addTo(map);

  if (data.tracks) {
    const bounds = renderTracks(map, data.tracks);
    if (data.view) {
      map.setView(data.view.center, data.view.zoom);
    } else {
      map.fitBounds(bounds, { padding: [10, 10] });
    }
    leafletMaps.set(element, { map });
    return;
  }

  const rows = data.points.map((point) =>
    Object.fromEntries(data.columns.map((column, i) => [column, point[i]])),
  );
  const coordinates = rows.map((row) => [row.latitude, row.longitude]);
  L.polyline(coordinates, { color: "#888", weight: 1, opacity: 0.7 }).addTo(
    map,
  );
  // repeated positions on top
  const sorted = [...rows].sort((a, b) => (a.count > 1) - (b.count > 1));
  for (const row of sorted) {
    const count = row.count;
    L.circleMarker([row.latitude, row.longitude], {
      radius: count === 1 ? 2.5 : 2.5 + Math.sqrt(Math.min(count, 36)),
      color: count === 1 ? "#4c78a8" : "#e45756",
      weight: 1,
      fillOpacity: count === 1 ? 0.9 : 0.5,
    })
      .bindTooltip(pointTooltip(row))
      .addTo(map);
  }
  legendControl().addTo(map);

  map.fitBounds(L.latLngBounds(coordinates), { padding: [10, 10] });
  leafletMaps.set(element, { map });
}

function renderLeafletMaps() {
  leafletMaps.forEach(({ map }) => map.remove());
  leafletMaps.clear();
  document
    .querySelectorAll("div.leaflet-map[data-src]")
    .forEach((element) => renderLeafletMap(element));
}

if (typeof document$ !== "undefined") {
  document$.subscribe(renderLeafletMaps);
} else {
  document.addEventListener("DOMContentLoaded", renderLeafletMaps);
}
