// Render the Leaflet maps of a page:
// <div class="leaflet-map" data-src="path/to/points.json"></div>
// The file holds {"columns": [...], "points": [[...], ...]}: one row per
// position, with longitude, latitude, count (the number of lines sharing this
// position), first and last timestamps, and the reception time if known.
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
  const legend = L.control({ position: "bottomleft" });
  legend.onAdd = () => {
    const div = L.DomUtil.create("div", "leaflet-map-legend");
    div.innerHTML =
      '<span class="dot single"></span> one line per position<br>' +
      '<span class="dot repeated"></span> position repeated on several lines';
    return div;
  };
  return legend;
}

async function renderLeafletMap(element) {
  leafletMaps.get(element)?.map.remove();
  const response = await fetch(element.dataset.src);
  const data = await response.json();
  const map = L.map(element, { preferCanvas: true });
  tileLayer().addTo(map);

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
