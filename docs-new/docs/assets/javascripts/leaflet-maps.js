// Render the Leaflet maps of a page:
// <div class="leaflet-map" data-src="path/to/points.json"></div>
// The file is a GeoJSON FeatureCollection of points with a "count" property
// (the number of lines sharing this position) and an optional "bounds" for
// the initial view.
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
  if (count === 1) {
    return `<code>timestamp</code> ${first}<br><code>last_position</code> ${received}`;
  }
  return (
    `<b>${count} lines with this position</b><br>` +
    `<code>timestamp</code> ${first} to ${last}<br>` +
    `<code>last_position</code> ${received}`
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
  const map = L.map(element, { scrollWheelZoom: false });
  tileLayer().addTo(map);

  const coordinates = data.features.map((f) => [
    f.geometry.coordinates[1],
    f.geometry.coordinates[0],
  ]);
  L.polyline(coordinates, {
    color: "#888",
    weight: 1,
    opacity: 0.7,
  }).addTo(map);
  L.geoJSON(data, {
    pointToLayer: (feature, latlng) => {
      const count = feature.properties.count;
      return L.circleMarker(latlng, {
        radius: count === 1 ? 3 : 3 + 1.5 * Math.min(count, 12),
        color: count === 1 ? "#4c78a8" : "#e45756",
        weight: 1,
        fillOpacity: count === 1 ? 0.9 : 0.5,
      });
    },
    onEachFeature: (feature, layer) =>
      layer.bindTooltip(pointTooltip(feature.properties)),
  }).addTo(map);
  legendControl().addTo(map);

  if (data.bounds) {
    map.fitBounds(data.bounds, { padding: [20, 20] });
  } else {
    map.fitBounds(L.latLngBounds(coordinates));
  }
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
