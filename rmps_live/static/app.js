const state = { models: [], currentModelId: null, lastSampleBatchArgs: null };

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
  return body;
}

function fmtKt(value, sigma) {
  if (value === null || value === undefined) return "n/a";
  const base = `${value.toFixed(1)} kt`;
  return sigma === null || sigma === undefined ? base : `${base} ± ${sigma.toFixed(1)}`;
}

function showError(id, message) {
  const element = document.getElementById(id);
  element.textContent = message;
  element.hidden = false;
}

function clearError(id) {
  const element = document.getElementById(id);
  element.textContent = "";
  element.hidden = true;
}

async function loadModels() {
  state.models = await fetchJSON("/api/models");
  const select = document.getElementById("model-select");
  select.replaceChildren(...state.models.map(model => new Option(model.label, model.id)));
  state.currentModelId = select.value;
  select.addEventListener("change", () => { state.currentModelId = select.value; });
}

async function loadTestSamples() {
  const split = document.getElementById("split-select").value;
  const samples = await fetchJSON(`/api/test_samples?split=${encodeURIComponent(split)}&limit=200`);
  const select = document.getElementById("sample-select");
  select.replaceChildren(...samples.map(sample => new Option(
    `[${sample.sample_index}] ${sample.storm_id} · ${sample.time}`, sample.sample_index
  )));
}

async function loadDegradationOptions() {
  const result = await fetchJSON("/api/degradation_ops");
  document.getElementById("degrade-op").replaceChildren(...result.ops.map(value => new Option(value, value)));
  document.getElementById("degrade-modality").replaceChildren(...result.modalities.map(value => new Option(value.toUpperCase(), value)));
}

function renderImagePrediction(prediction, groundTruth, warnings = []) {
  const resultCard = document.getElementById("result-card");
  resultCard.hidden = false;
  document.getElementById("robustness-card").hidden = !groundTruth;

  const warningBox = document.getElementById("result-warnings");
  warningBox.textContent = warnings.map(message => `⚠ ${message}`).join("\n");
  warningBox.hidden = warnings.length === 0;

  document.getElementById("stat-now").textContent = fmtKt(prediction.vmax_now_kt, prediction.vmax_now_sigma_kt);
  document.getElementById("stat-24h").textContent = fmtKt(prediction.vmax_plus24h_kt, prediction.vmax_plus24h_sigma_kt);
  document.getElementById("stat-ri").textContent = prediction.ri_24h_probability == null
    ? "n/a" : `${(prediction.ri_24h_probability * 100).toFixed(1)}%`;

  const groundTruthCard = document.getElementById("ground-truth-stat");
  groundTruthCard.hidden = !groundTruth;
  if (groundTruth) {
    const now = groundTruth.ground_truth_vmax_now_kt;
    const future = groundTruth.ground_truth_vmax_plus24h_kt;
    document.getElementById("stat-gt").textContent = `${now?.toFixed(1) ?? "n/a"} kt / ${future == null ? "n/a" : `${future.toFixed(1)} kt`}`;
  }

  const body = document.querySelector("#modality-table tbody");
  body.replaceChildren();
  Object.keys(prediction.reliability_by_modality).forEach(modality => {
    const row = document.createElement("tr");
    const observed = prediction.availability_by_modality[modality];
    const reconstructed = prediction.reconstructed_by_modality[modality];
    [modality.toUpperCase(), observed ? "yes" : "no", reconstructed ? "yes" : "—",
      prediction.reliability_by_modality[modality].toFixed(3),
      prediction.fusion_weight_by_modality[modality].toFixed(3)].forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index === 1) cell.className = observed ? "tag-ok" : "tag-bad";
      row.appendChild(cell);
    });
    body.appendChild(row);
  });

  document.getElementById("fused-ok-note").textContent = prediction.fused_ok_last_frame
    ? "At least one channel was usable in the final frame."
    : "No channel was usable in the final frame; the model carried forward its previous state.";
}

async function runNumericPrediction(event) {
  event.preventDefault();
  clearError("numeric-error");
  const button = document.getElementById("run-numeric");
  button.disabled = true;
  try {
    const payload = Object.fromEntries(new FormData(event.currentTarget).entries());
    ["latitude", "longitude", "wind_kt", "pressure_hpa", "wind_change_6h", "pressure_change_6h", "translation_speed_kt", "movement_direction_deg", "horizon"]
      .forEach(key => { payload[key] = Number(payload[key]); });
    const result = await fetchJSON("/api/predict/numeric", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    });
    document.getElementById("numeric-wind").textContent = `${result.wind_kt.toFixed(1)} kt · +${result.horizon_hours}h`;
    document.getElementById("numeric-category").textContent = result.category;
    document.getElementById("numeric-position").textContent = `${result.predicted_latitude.toFixed(2)}°, ${result.predicted_longitude.toFixed(2)}°`;
    document.getElementById("numeric-model-label").textContent = result.model_name.replaceAll("_", " ");
    document.getElementById("numeric-result").hidden = false;
    document.getElementById("numeric-result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    showError("numeric-error", error.message);
  } finally {
    button.disabled = false;
  }
}

async function runHeldOutSample() {
  clearError("sample-error");
  const button = document.getElementById("run-test-sample");
  const sampleIndex = document.getElementById("sample-select").value;
  if (sampleIndex === "") return showError("sample-error", "Select a held-out sample first.");
  button.disabled = true;
  try {
    const split = document.getElementById("split-select").value;
    const result = await fetchJSON("/api/predict/test_sample", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: state.currentModelId, split, sample_index: Number(sampleIndex) })
    });
    renderImagePrediction(result.prediction, result.ground_truth);
    state.lastSampleBatchArgs = { split, sample_index: Number(sampleIndex) };
    document.getElementById("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showError("sample-error", error.message);
  } finally {
    button.disabled = false;
  }
}

async function runImageUpload() {
  clearError("upload-error");
  const input = document.getElementById("upload-file");
  if (!input.files.length) return showError("upload-error", "Choose an .npz image sequence first.");
  const button = document.getElementById("run-upload");
  button.disabled = true;
  try {
    const form = new FormData();
    form.append("model_id", state.currentModelId);
    form.append("file", input.files[0]);
    const result = await fetchJSON("/api/predict/upload", { method: "POST", body: form });
    renderImagePrediction(result.prediction, null, result.warnings || []);
    document.getElementById("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showError("upload-error", error.message);
  } finally {
    button.disabled = false;
  }
}

async function runDegradation() {
  clearError("degrade-error");
  if (!state.lastSampleBatchArgs) return showError("degrade-error", "Run a held-out image sample first.");
  const button = document.getElementById("run-degrade");
  button.disabled = true;
  try {
    const op = document.getElementById("degrade-op").value;
    const modality = document.getElementById("degrade-modality").value;
    const result = await fetchJSON("/api/degrade/test_sample", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: state.currentModelId, op, modality, ...state.lastSampleBatchArgs })
    });
    const clean = result.clean, degraded = result.degraded;
    document.getElementById("degrade-result").innerHTML = `
      <p class="note">Degradation applied: ${result.applied ? "yes" : "no (that channel was unavailable)"}</p>
      <table><thead><tr><th>Output</th><th>Clean</th><th>${op} · ${modality.toUpperCase()}</th></tr></thead><tbody>
        <tr><td>Current Vmax</td><td>${fmtKt(clean.vmax_now_kt, clean.vmax_now_sigma_kt)}</td><td>${fmtKt(degraded.vmax_now_kt, degraded.vmax_now_sigma_kt)}</td></tr>
        <tr><td>Vmax +24h</td><td>${fmtKt(clean.vmax_plus24h_kt, clean.vmax_plus24h_sigma_kt)}</td><td>${fmtKt(degraded.vmax_plus24h_kt, degraded.vmax_plus24h_sigma_kt)}</td></tr>
        <tr><td>RI probability</td><td>${(clean.ri_24h_probability * 100).toFixed(1)}%</td><td>${(degraded.ri_24h_probability * 100).toFixed(1)}%</td></tr>
        <tr><td>Reliability</td><td>${clean.reliability_by_modality[modality].toFixed(3)}</td><td>${degraded.reliability_by_modality[modality].toFixed(3)}</td></tr>
        <tr><td>Fusion share</td><td>${clean.fusion_weight_by_modality[modality].toFixed(3)}</td><td>${degraded.fusion_weight_by_modality[modality].toFixed(3)}</td></tr>
      </tbody></table>`;
  } catch (error) {
    showError("degrade-error", error.message);
  } finally {
    button.disabled = false;
  }
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach(button => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(tab => {
        const active = tab === button;
        tab.classList.toggle("active", active);
        tab.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach(panel => {
        const active = panel.id === `tab-${button.dataset.tab}`;
        panel.classList.toggle("active", active);
        panel.hidden = !active;
      });
    });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  document.getElementById("numeric-form").addEventListener("submit", runNumericPrediction);
  document.getElementById("run-test-sample").addEventListener("click", runHeldOutSample);
  document.getElementById("run-upload").addEventListener("click", runImageUpload);
  document.getElementById("run-degrade").addEventListener("click", runDegradation);
  document.getElementById("split-select").addEventListener("change", () => loadTestSamples().catch(error => showError("sample-error", error.message)));
  document.getElementById("upload-file").addEventListener("change", event => {
    const file = event.target.files[0];
    document.getElementById("upload-file-info").textContent = file
      ? `${file.name} · ${(file.size / (1024 * 1024)).toFixed(2)} MB`
      : "Choose a sequence file to see its name and size.";
  });
  try {
    await Promise.all([loadModels(), loadTestSamples(), loadDegradationOptions()]);
  } catch (error) {
    showError("sample-error", `Could not load RMPS model options: ${error.message}`);
  }
});
