// Render the Altair (Vega-Lite) charts of a page:
// <div class="vega-chart" data-src="path/to/chart.json"></div>
function renderVegaCharts() {
  document.querySelectorAll("div.vega-chart[data-src]").forEach((element) => {
    if (element.dataset.rendered) return;
    element.dataset.rendered = "true";
    const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
    const options = { actions: false };
    if (dark) {
      options.theme = "dark";
      options.config = { background: null };
    }
    vegaEmbed(element, element.dataset.src, options).catch((error) => {
      element.textContent = `Could not load the chart: ${error}`;
    });
  });
}

if (typeof document$ !== "undefined") {
  document$.subscribe(renderVegaCharts);
} else {
  document.addEventListener("DOMContentLoaded", renderVegaCharts);
}
