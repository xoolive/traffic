// Render the Altair (Vega-Lite) charts of a page:
// <div class="vega-chart" data-src="path/to/chart.json"></div>
// Charts are rendered again when the colour scheme changes.
const vegaViews = new Map();

function vegaOptions() {
  const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
  return dark
    ? { actions: false, theme: "dark", config: { background: null } }
    : { actions: false, config: { background: null } };
}

function renderVegaChart(element) {
  vegaViews.get(element)?.finalize();
  vegaEmbed(element, element.dataset.src, vegaOptions())
    .then((result) => vegaViews.set(element, result))
    .catch((error) => {
      element.textContent = `Could not load the chart: ${error}`;
    });
}

function renderVegaCharts() {
  vegaViews.clear();
  document
    .querySelectorAll("div.vega-chart[data-src]")
    .forEach(renderVegaChart);
}

new MutationObserver(() => {
  document
    .querySelectorAll("div.vega-chart[data-src]")
    .forEach(renderVegaChart);
}).observe(document.body, {
  attributes: true,
  attributeFilter: ["data-md-color-scheme"],
});

if (typeof document$ !== "undefined") {
  document$.subscribe(renderVegaCharts);
} else {
  document.addEventListener("DOMContentLoaded", renderVegaCharts);
}
