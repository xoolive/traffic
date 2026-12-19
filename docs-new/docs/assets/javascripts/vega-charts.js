// Render the Altair (Vega-Lite) charts of a page:
// <div class="vega-chart" data-src="path/to/chart.json"></div>
// Charts are rendered again when the colour scheme changes.
const vegaViews = new Map();

// SVG text uses the web fonts of the page (Inter, Inconsolata)
const VEGA_BASE = { actions: false, renderer: "svg" };
const CHART_FONTS = ["12px Inter", "bold 12px Inter", "16px Inconsolata"];

function vegaOptions() {
  const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
  return dark
    ? { ...VEGA_BASE, theme: "dark", config: { background: null } }
    : { ...VEGA_BASE, config: { background: null } };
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
  // wait for the fonts, so that text is measured with the right font
  document$.subscribe(() =>
    Promise.all(CHART_FONTS.map((font) => document.fonts.load(font)))
      .catch(() => null)
      .then(renderVegaCharts),
  );
} else {
  document.addEventListener("DOMContentLoaded", renderVegaCharts);
}
