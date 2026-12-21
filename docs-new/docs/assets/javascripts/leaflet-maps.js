// Render the Leaflet maps of a page:
// <div class="leaflet-map" data-src="path/to/points.json"></div>
// The file holds {"columns": [...], "points": [[...], ...]}: one row per
// position, with longitude, latitude, count (the number of lines sharing this
// position), first and last timestamps, and the reception time if known.
// Alternatively, it holds {"tracks": [{name, color, markers, radius, points}, ...]}:
// several trajectories to compare, with points as [longitude, latitude,
// timestamp], optionally dashed, and an optional initial view
// ({center: [latitude, longitude], zoom}); each track can be shown or hidden from the layer control.
// Or it holds {"layers": [{name, color, geojson, lines, points, labels}, ...]}:
// lines are lists of [latitude, longitude], points are [latitude, longitude,
// label, card] (and tooltips, a label or a card per line), where the card ({kind, title, extra, subtitle, caption})
// shows on hover;
// labels are permanent when `labels` is true. A shape of the geojson shows
// its card on hover (e.g. a taxiway with its sign), or its label. With
// "exclusive": true, one layer is shown at a time, chosen with buttons above
// the map (e.g. the same navaid at two dates).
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

// Navigation data, as in Travel: chart symbols as on ICAO charts (a hexagon
// with a dot for a VOR, boxed for a VOR-DME, with three tabs for a VORTAC; a
// box for a DME, tabs alone for a TACAN; dotted circles for an NDB; a
// triangle for a fix), and a dark information card on hover.
const SYMBOL = "#59adfa";
const SHADE = "rgba(0, 0, 0, 0.35)";

function escapeHtml(text) {
  return String(text).replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c],
  );
}

function navSymbol(kind, size = 22) {
  const c = 11;
  const r = 6.5;
  const parts = [];
  const hexagon = [...Array(6).keys()]
    .map((k) => {
      const a = (k * Math.PI) / 3;
      return `${(c + r * Math.cos(a)).toFixed(2)},${(
        c +
        r * Math.sin(a)
      ).toFixed(2)}`;
    })
    .join(" ");
  if (kind === "DME" || kind === "VOR-DME") {
    const h = r * 0.87 + 1.5;
    parts.push(
      `<rect x="${c - r - 1.5}" y="${c - h}" width="${2 * r + 3}" height="${
        2 * h
      }" fill="${SHADE}" stroke="${SYMBOL}" stroke-width="1.3"/>`,
    );
  }
  if (kind === "TACAN" || kind === "VORTAC") {
    for (const k of [0, 2, 4]) {
      const a = ((k + 0.5) * Math.PI) / 3;
      const mx = c + r * 0.87 * Math.cos(a);
      const my = c + r * 0.87 * Math.sin(a);
      const ax = (-Math.sin(a) * r) / 2;
      const ay = (Math.cos(a) * r) / 2;
      const ox = Math.cos(a) * 3.5;
      const oy = Math.sin(a) * 3.5;
      parts.push(
        `<polygon points="${mx - ax},${my - ay} ${mx + ax},${my + ay} ${
          mx + ax + ox
        },${my + ay + oy} ${mx - ax + ox},${my - ay + oy}" fill="${SYMBOL}"/>`,
      );
    }
  }
  if (["VOR", "VOR-DME", "VORTAC"].includes(kind)) {
    parts.push(
      `<polygon points="${hexagon}" fill="${SHADE}" stroke="${SYMBOL}" stroke-width="1.4"/>`,
    );
  }
  if (kind === "NDB") {
    parts.push(
      `<circle cx="${c}" cy="${c}" r="4" fill="none" stroke="${SYMBOL}" stroke-width="1.2" stroke-dasharray="1 1.4"/>`,
      `<circle cx="${c}" cy="${c}" r="7" fill="none" stroke="${SYMBOL}" stroke-width="1.2" stroke-dasharray="1 1.6"/>`,
    );
  }
  if (kind === "FIX") {
    parts.push(
      `<polygon points="${c},${c - 5} ${c + 4.5},${c + 3} ${c - 4.5},${
        c + 3
      }" fill="${SHADE}" stroke="${SYMBOL}" stroke-width="1.3"/>`,
    );
  } else if (kind === "airport") {
    parts.push(
      `<circle cx="${c}" cy="${c}" r="6.5" fill="${SHADE}" stroke="${SYMBOL}" stroke-width="1.4"/>`,
      `<rect x="${c - 1.3}" y="${
        c - 8
      }" width="2.6" height="16" fill="${SYMBOL}" transform="rotate(-40 ${c} ${c})"/>`,
    );
  } else if (kind === "route") {
    // a segment of a route (airway, procedure)
    parts.push(
      `<line x1="3" y1="${c}" x2="19" y2="${c}" stroke="${SYMBOL}" stroke-width="2.5" stroke-linecap="round"/>`,
    );
  } else {
    parts.push(`<circle cx="${c}" cy="${c}" r="1.5" fill="${SYMBOL}"/>`);
  }
  return `<svg width="${size}" height="${size}" viewBox="0 0 22 22">${parts.join(
    "",
  )}</svg>`;
}

// Airport signs, as in traffic.visualize.symbols: yellow on black for
// taxiways and aprons, black on yellow for parking positions, white on blue
// for terminals and on red for runways
const YELLOW = "#FFDA00";
const SIGNS = {
  taxiway: ["#111111", YELLOW, YELLOW],
  apron: ["#111111", YELLOW, YELLOW],
  parking_position: ["#141414", null, "#111111"],
  terminal: ["#12275D", null, "#FFFFFF"],
  runway: ["#C8102E", null, "#FFFFFF"],
};

function signSvg(kind, text, height = 26) {
  const [background, border, color] = SIGNS[kind];
  const width = 60 + 34 * text.length;
  const parts = [
    `<rect x="4" y="4" width="${
      width - 8
    }" height="80" rx="2" fill="${background}"/>`,
  ];
  if (kind === "parking_position") {
    parts.push(
      `<rect x="8" y="8" width="${width - 16}" height="72" fill="${YELLOW}"/>`,
    );
  }
  if (border) {
    parts.push(
      `<rect x="10" y="10" width="${
        width - 20
      }" height="68" fill="none" stroke="${border}" stroke-width="4"/>`,
    );
  }
  parts.push(
    `<text x="${
      width / 2
    }" y="62" font-size="50" font-weight="bold" font-family="Arial, Helvetica, sans-serif" text-anchor="middle" fill="${color}">${escapeHtml(
      text,
    )}</text>`,
  );
  return `<svg class="sign" width="${Math.round(
    (width * height) / 88,
  )}" height="${height}" viewBox="0 0 ${width} 88">${parts.join("")}</svg>`;
}

function cardHtml(card) {
  const extra = card.extra
    ? `<span class="extra">${escapeHtml(card.extra)}</span>`
    : "";
  const subtitle = card.subtitle
    ? `<div class="subtitle">${escapeHtml(card.subtitle)}</div>`
    : "";
  const caption = card.caption
    ? `<div class="caption">${escapeHtml(card.caption)}</div>`
    : "";
  let head;
  if (card.kind in SIGNS) {
    // an element of an airport: its designator on its sign
    head = card.title
      ? `<div class="head">${signSvg(card.kind, card.title)}${extra}</div>`
      : "";
  } else {
    head =
      `<div class="head">${navSymbol(card.kind)}` +
      `<span class="title">${escapeHtml(card.title)}</span>${extra}</div>`;
  }
  return head + subtitle + caption;
}

// A permanent label on each segment (e.g. what it is aligned on), placed on
// the point of the segment closest to the centre of the view, so that it
// stays visible when the map is zoomed on a part of a long segment.
function placeSegmentLabels(map, labels) {
  const view = map.getBounds();
  const centre = map.latLngToLayerPoint(map.getCenter());
  for (const { line, tooltip, group } of labels) {
    let best = null;
    let distance = Infinity;
    const points = line.map((p) => map.latLngToLayerPoint(p));
    for (let i = 1; i < points.length; i++) {
      const p = L.LineUtil.closestPointOnSegment(
        centre,
        points[i - 1],
        points[i],
      );
      const d = p.distanceTo(centre);
      if (d < distance) {
        distance = d;
        best = p;
      }
    }
    const position = best && map.layerPointToLatLng(best);
    if (position && map.hasLayer(group) && view.contains(position)) {
      tooltip.setLatLng(position);
      if (!map.hasLayer(tooltip)) tooltip.addTo(map);
    } else if (map.hasLayer(tooltip)) {
      tooltip.remove();
    }
  }
}

function renderLayers(map, layers, exclusive = false) {
  const overlays = {};
  const groups = [];
  const bounds = L.latLngBounds([]);
  const labels = [];
  for (const layer of layers) {
    const group = L.layerGroup();
    groups.push(group);
    if (layer.geojson) {
      const shape = L.geoJSON(layer.geojson, {
        style: (feature) =>
          feature.properties.style || {
            color: layer.color,
            weight: 1,
            fillOpacity: 0.15,
          },
        onEachFeature: (feature, element) => {
          if (feature.properties.card) {
            // an element of an airport, or the aerodrome (as its symbol)
            element.bindTooltip(cardHtml(feature.properties.card), {
              className: "nav-card",
              sticky: true,
              direction: "right",
              offset: [14, 0],
              opacity: 1,
            });
          } else if (feature.properties.label) {
            element.bindTooltip(escapeHtml(feature.properties.label), {
              sticky: true,
            });
          }
        },
      });
      shape.addTo(group);
      bounds.extend(shape.getBounds());
    }
    (layer.lines || []).forEach((line, i) => {
      const polyline = L.polyline(line, {
        color: layer.color,
        weight: layer.weight ?? 2,
        opacity: layer.opacity ?? 0.9,
      });
      // a label per line (e.g. the airway of a segment), on hover
      const tooltip = (layer.tooltips || [])[i];
      if (tooltip && typeof tooltip === "object") {
        // an information card, as for the points
        polyline.bindTooltip(cardHtml(tooltip), {
          className: "nav-card",
          sticky: true,
          direction: "right",
          offset: [14, 0],
          opacity: 1,
        });
      } else if (tooltip) {
        polyline.bindTooltip(escapeHtml(tooltip), { sticky: true });
      }
      polyline.addTo(group);
      line.forEach((point) => bounds.extend(point));
      const label = (layer.line_labels || [])[i];
      if (label) {
        const tooltip = L.tooltip({
          permanent: true,
          direction: "bottom",
          offset: [0, 6],
          className: "segment-label",
          interactive: false,
        }).setContent(
          `<span class="segment-text" style="background: ${layer.color}">` +
            `${escapeHtml(label)}</span>`,
        );
        labels.push({ line, tooltip, group });
      }
    });
    for (const [lat, lon, label, card] of layer.points || []) {
      const text =
        label && layer.labels
          ? `<span class="nav-text">${escapeHtml(label)}</span>`
          : "";
      const marker = L.marker([lat, lon], {
        icon: L.divIcon({
          className: "nav-marker",
          html: navSymbol(card ? card.kind : "FIX") + text,
          iconSize: null,
          iconAnchor: [11, 11],
        }),
      });
      if (card) {
        marker.bindTooltip(cardHtml(card), {
          className: "nav-card",
          direction: "right",
          offset: [14, 0],
          opacity: 1,
        });
      }
      marker.addTo(group);
      bounds.extend([lat, lon]);
    }
    if (!exclusive || groups.length === 1) {
      group.addTo(map);
    }
    const swatch = layer.lines
      ? `<span class="line" style="border-top: 3px solid ${layer.color}"></span>`
      : `<span style="color:${layer.color}">&#9679;</span>`;
    overlays[`${swatch} ${layer.name}`] = group;
  }
  if (layers.length > 1 && !exclusive) {
    L.control
      .layers(null, overlays, { collapsed: false, position: "bottomright" })
      .addTo(map);
  }
  if (labels.length) {
    const place = () => placeSegmentLabels(map, labels);
    map.on("moveend zoomend overlayadd overlayremove", place);
    map.whenReady(place);
  }
  return { bounds, groups };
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
        weight: track.weight ?? (track.markers ? 1.5 : 2),
        opacity: track.opacity ?? (track.markers ? 0.8 : 0.9),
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

// One button per layer, above the map: the layer of the button pressed is
// the only one shown
function layerButtons(element, map, layers, groups) {
  const bar = document.createElement("div");
  bar.className = "leaflet-choice";
  const buttons = layers.map((layer, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "md-button" + (i === 0 ? " md-button--primary" : "");
    button.textContent = layer.name;
    button.addEventListener("click", () => {
      groups.forEach((group, j) => {
        if (j === i) {
          group.addTo(map);
        } else {
          group.remove();
        }
      });
      buttons.forEach((other, j) =>
        other.classList.toggle("md-button--primary", j === i),
      );
    });
    bar.appendChild(button);
    return button;
  });
  element.before(bar);
  return bar;
}

async function renderLeafletMap(element) {
  leafletMaps.get(element)?.map.remove();
  leafletMaps.get(element)?.bar?.remove();
  const response = await fetch(element.dataset.src);
  const data = await response.json();
  const map = L.map(element, { preferCanvas: true });
  tileLayer().addTo(map);

  if (data.layers) {
    const { bounds, groups } = renderLayers(map, data.layers, data.exclusive);
    const bar = data.exclusive
      ? layerButtons(element, map, data.layers, groups)
      : null;
    if (data.view) {
      map.setView(data.view.center, data.view.zoom);
    } else {
      // closer when the shape of an airport is drawn
      const maxZoom = data.layers.some((layer) => layer.geojson) ? 13 : 9;
      map.fitBounds(bounds, { padding: [30, 30], maxZoom });
    }
    leafletMaps.set(element, { map, bar });
    return;
  }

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
