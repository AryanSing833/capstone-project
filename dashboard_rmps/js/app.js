/* App shell: data loading, routing between the 7 sections, model selector,
   and presentation mode. No model inference or training happens here --
   this is a pure static viewer over dashboard_rmps/data/*.json. */

const SECTION_ORDER = ["overview", "performance", "predictions", "reliability", "training", "methodology", "limitations"];
const SECTION_TITLES = {
  overview: "Project Overview",
  performance: "Model Performance",
  predictions: "Prediction Showcase",
  reliability: "Reliability & Robustness",
  training: "Training Analytics",
  methodology: "Dataset & Methodology",
  limitations: "Limitations & Future Work",
};
const SECTION_RENDERERS = {
  overview: renderOverview,
  performance: renderPerformance,
  predictions: renderPredictions,
  reliability: renderReliability,
  training: renderTraining,
  methodology: renderMethodology,
  limitations: renderLimitations,
};
const SECTIONS_NEEDING_STATE = new Set(["performance", "predictions", "reliability", "training"]);

const state = {
  activeSection: "overview",
  activeModel: "all",
  presenting: false,
  data: null,
};

async function loadData() {
  const files = ["overview", "model_comparison", "predictions", "stress_test", "training_curves", "methodology"];
  const entries = await Promise.all(
    files.map(async (f) => [f, await fetch(`data/${f}.json`).then((r) => r.json())])
  );
  return Object.fromEntries(entries);
}

function renderSection(name) {
  const el = document.getElementById(`section-${name}`);
  if (!el) return;
  const renderer = SECTION_RENDERERS[name];
  const html = SECTIONS_NEEDING_STATE.has(name) ? renderer(state.data, state) : renderer(state.data);
  el.innerHTML = html;
  attachSectionEvents(name);
}

function attachSectionEvents(name) {
  if (name === "predictions") {
    const sel = document.getElementById("storm-select");
    if (sel) {
      sel.addEventListener("change", () => {
        renderStormTimeSeries(sel.value, activeModelKeys(state), state.data);
      });
    }
  }
}

function setActiveSection(name) {
  state.activeSection = name;
  document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
  document.getElementById(`section-${name}`).classList.add("active");
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.section === name));
  document.getElementById("topbar-crumb").textContent = SECTION_TITLES[name];
  renderSection(name);
  document.getElementById("content").scrollTop = 0;
}

function setActiveModel(key) {
  state.activeModel = key;
  document.querySelectorAll(".model-pill").forEach((b) => b.classList.toggle("active", b.dataset.model === key));
  // Re-render current section if it depends on model selection
  if (SECTIONS_NEEDING_STATE.has(state.activeSection)) {
    renderSection(state.activeSection);
  }
}

function togglePresentation(forceOn) {
  const app = document.getElementById("app");
  state.presenting = forceOn !== undefined ? forceOn : !state.presenting;
  app.classList.toggle("presenting", state.presenting);
  document.getElementById("present-toggle").textContent = state.presenting ? "◼ Exit presentation" : "▶ Presentation mode";
}

function stepSection(delta) {
  const idx = SECTION_ORDER.indexOf(state.activeSection);
  const next = Math.min(Math.max(idx + delta, 0), SECTION_ORDER.length - 1);
  setActiveSection(SECTION_ORDER[next]);
}

function wireNav() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setActiveSection(btn.dataset.section));
  });
  document.querySelectorAll(".model-pill").forEach((btn) => {
    btn.addEventListener("click", () => setActiveModel(btn.dataset.model));
  });
  document.getElementById("present-toggle").addEventListener("click", () => togglePresentation());
  document.getElementById("exit-present").addEventListener("click", () => togglePresentation(false));
  document.getElementById("prev-section").addEventListener("click", () => stepSection(-1));
  document.getElementById("next-section").addEventListener("click", () => stepSection(1));

  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") stepSection(1);
    if (e.key === "ArrowLeft") stepSection(-1);
    if (e.key === "Escape" && state.presenting) togglePresentation(false);
    if (e.key === "p" && e.ctrlKey) { e.preventDefault(); togglePresentation(); }
  });
}

async function init() {
  wireNav();
  try {
    state.data = await loadData();
  } catch (err) {
    document.getElementById("section-overview").innerHTML = `
      <div class="callout bad">
        <b>Could not load dashboard data.</b> Run <code>python dashboard_rmps/build_data.py</code>
        from the project root first, then reload this page. (${err})
      </div>`;
    document.getElementById("section-overview").classList.add("active");
    return;
  }
  setActiveSection("overview");
}

init();
