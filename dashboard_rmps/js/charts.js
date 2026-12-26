/* Chart.js helpers + shared dark theme for the RMPS dashboard.
   Pure presentation code -- no data is invented here; every dataset
   passed in comes from dashboard_rmps/data/*.json, which was built by
   build_data.py from the project's real metrics/history/prediction files. */

const RMPS_CHART_REGISTRY = {};

const MODEL_COLORS = {
  smallcnn: "#5b8def",
  densenet_v1: "#a78bfa",
  densenet_v2: "#4fd1c5",
};
const MODEL_ORDER = ["smallcnn", "densenet_v1", "densenet_v2"];

function modelColor(key) { return MODEL_COLORS[key] || "#8893a8"; }

Chart.defaults.color = "#aab4c8";
Chart.defaults.font.family = "'Segoe UI', Inter, Arial, sans-serif";
Chart.defaults.font.size = 12;
Chart.defaults.borderColor = "#1c2334";

function baseGrid() {
  return { color: "#1c2334", drawTicks: false };
}

function destroyChart(canvasId) {
  if (RMPS_CHART_REGISTRY[canvasId]) {
    RMPS_CHART_REGISTRY[canvasId].destroy();
    delete RMPS_CHART_REGISTRY[canvasId];
  }
}

function makeChart(canvasId, config) {
  destroyChart(canvasId);
  const el = document.getElementById(canvasId);
  if (!el) return null;
  const chart = new Chart(el.getContext("2d"), config);
  RMPS_CHART_REGISTRY[canvasId] = chart;
  return chart;
}

function tooltipBase() {
  return {
    backgroundColor: "#141a2a",
    borderColor: "#242d42",
    borderWidth: 1,
    titleColor: "#eef1f7",
    bodyColor: "#aab4c8",
    padding: 10,
    boxPadding: 4,
    titleFont: { weight: "700", size: 12 },
    bodyFont: { size: 12 },
  };
}

/* Grouped bar chart comparing models on one or more metrics. */
function renderGroupedBar(canvasId, { labels, datasets, yLabel, suggestedMax }) {
  return makeChart(canvasId, {
    type: "bar",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { usePointStyle: true, pointStyle: "rectRounded" } },
        tooltip: tooltipBase(),
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#aab4c8" } },
        y: {
          grid: baseGrid(),
          title: yLabel ? { display: true, text: yLabel, color: "#7986a0" } : undefined,
          suggestedMax,
        },
      },
    },
  });
}

/* Multi-series line chart, e.g. training curves across epochs. */
function renderLineSeries(canvasId, { labels, datasets, yLabel, xLabel }) {
  return makeChart(canvasId, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { usePointStyle: true, pointStyle: "circle" } },
        tooltip: tooltipBase(),
      },
      scales: {
        x: {
          grid: { display: false },
          title: xLabel ? { display: true, text: xLabel, color: "#7986a0" } : undefined,
        },
        y: {
          grid: baseGrid(),
          title: yLabel ? { display: true, text: yLabel, color: "#7986a0" } : undefined,
        },
      },
      elements: { point: { radius: 2, hoverRadius: 4 }, line: { tension: 0.25, borderWidth: 2 } },
    },
  });
}

/* Scatter plot, e.g. actual vs predicted intensity. */
function renderScatter(canvasId, { datasets, xLabel, yLabel, diagonal }) {
  const allVals = datasets.flatMap((d) => d.data.flatMap((p) => [p.x, p.y]));
  const lo = Math.min(0, ...allVals) - 2;
  const hi = Math.max(...allVals, 10) + 5;
  const finalDatasets = [...datasets];
  if (diagonal) {
    finalDatasets.push({
      label: "Perfect prediction",
      type: "line",
      data: [{ x: lo, y: lo }, { x: hi, y: hi }],
      borderColor: "#7986a0",
      borderDash: [6, 5],
      borderWidth: 1.5,
      pointRadius: 0,
      fill: false,
    });
  }
  return makeChart(canvasId, {
    type: "scatter",
    data: { datasets: finalDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { usePointStyle: true, pointStyle: "circle" } },
        tooltip: tooltipBase(),
      },
      scales: {
        x: { min: lo, max: hi, grid: baseGrid(), title: { display: true, text: xLabel, color: "#7986a0" } },
        y: { min: lo, max: hi, grid: baseGrid(), title: { display: true, text: yLabel, color: "#7986a0" } },
      },
      elements: { point: { radius: 3, hoverRadius: 5 } },
    },
  });
}

/* Horizontal bar for stress-test delta MAE. */
function renderHBar(canvasId, { labels, datasets, yLabel }) {
  return makeChart(canvasId, {
    type: "bar",
    data: { labels, datasets },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { usePointStyle: true, pointStyle: "rectRounded" } },
        tooltip: tooltipBase(),
      },
      scales: {
        x: { grid: baseGrid(), title: { display: true, text: yLabel, color: "#7986a0" } },
        y: { grid: { display: false } },
      },
    },
  });
}

/* Doughnut for fusion weights. */
function renderDoughnut(canvasId, { labels, data, colors }) {
  return makeChart(canvasId, {
    type: "doughnut",
    data: {
      labels,
      datasets: [{ data, backgroundColor: colors, borderColor: "#0f1420", borderWidth: 2 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "62%",
      plugins: {
        legend: { position: "bottom", labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 8, padding: 14 } },
        tooltip: tooltipBase(),
      },
    },
  });
}
