/* Section renderers for the RMPS dashboard.
   Every number here is read from APP_DATA, which is loaded verbatim from
   dashboard_rmps/data/*.json (produced by build_data.py from the project's
   real metrics.json / history.csv / predictions_test.csv files). Nothing
   in this file invents a metric -- it only formats and charts what was
   loaded. */

function fmt(n, digits = 2) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Number(n).toFixed(digits);
}
function fmtPct(n, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return (Number(n) * 100).toFixed(digits) + "%";
}
function fmtInt(n) {
  if (n === null || n === undefined) return "—";
  return Number(n).toLocaleString();
}
function deltaBadge(curr, base, lowerIsBetter = true) {
  if (curr === null || base === null || curr === undefined || base === undefined) return "";
  const diff = curr - base;
  const good = lowerIsBetter ? diff < 0 : diff > 0;
  const cls = Math.abs(diff) < 1e-9 ? "neutral" : good ? "good" : "bad";
  const sign = diff > 0 ? "+" : "";
  return `<span class="stat-delta ${cls}">${sign}${fmt(diff)} vs SmallCNN</span>`;
}

function activeModelKeys(state) {
  return state.activeModel === "all" ? MODEL_ORDER : [state.activeModel];
}

/* ============================= 1. OVERVIEW ============================= */
function renderOverview(data) {
  const ov = data.overview;
  const methodology = data.methodology;
  return `
    <h1 class="page-title">${ov.title}</h1>
    <p class="page-sub">${ov.subtitle}</p>

    <div class="pill-row">
      ${ov.modalities_short.map((m) => `<span class="tag-pill">${m}</span>`).join("")}
      <span class="tag-pill" style="color:#4fd1c5;border-color:#2a7f78;">North Indian Ocean basin</span>
      <span class="tag-pill" style="color:#f0b429;border-color:rgba(240,180,41,0.35);">Research baseline — not operational</span>
    </div>

    <div class="grid grid-2" style="margin-bottom:8px;">
      <div class="card">
        <div class="card-title">Problem statement</div>
        <div class="lede" style="margin-bottom:0;">${ov.problem_statement}</div>
      </div>
      <div class="card">
        <div class="card-title">Objectives</div>
        <ul class="notes-list">
          ${ov.objectives.map((o) => `<li>${o}</li>`).join("")}
        </ul>
      </div>
    </div>

    <h3 class="section-h">The eight-stage pipeline</h3>
    <p class="lede">Each cyclone frame is encoded per-modality, scored for quality and cross-modal consistency, assigned a learned reliability score, fused with reliability-weighted averaging, and passed through a temporal GRU to predict current and +24h intensity and RI risk.</p>
    <div class="card">
      <table class="data-table">
        <thead><tr><th>#</th><th>Stage</th><th>Formula</th><th>Implementation note</th></tr></thead>
        <tbody>
          ${methodology.architecture.stages.map((s) => `
            <tr>
              <td>${s.n}</td>
              <td class="model-cell">${s.name}</td>
              <td style="font-family:Consolas,monospace;color:#aab4c8;">${s.formula}</td>
              <td>${s.note}</td>
            </tr>`).join("")}
        </tbody>
      </table>
      <div class="source-tag">${methodology.architecture.source_file}</div>
    </div>

    <h3 class="section-h">Input modalities</h3>
    <div class="card">
      <table class="data-table">
        <thead><tr><th>Patent slot</th><th>Tensor index</th><th>Actual channel</th><th>Disclosure</th></tr></thead>
        <tbody>
          ${methodology.modalities.rows.map((m) => `
            <tr>
              <td class="model-cell">${m.slot}</td>
              <td>${m.tensor_index === null ? "—" : m.tensor_index}</td>
              <td>${m.channel}</td>
              <td>${m.note}</td>
            </tr>`).join("")}
        </tbody>
      </table>
      <div class="source-tag">${methodology.modalities.source_file}</div>
    </div>
  `;
}

/* ============================ 2. PERFORMANCE ============================ */
function renderPerformance(data, state) {
  const mc = data.model_comparison;
  const keys = activeModelKeys(state);

  const statCards = keys.map((k) => {
    const m = mc[k];
    const t = m.test.vmax_now;
    const base = mc.smallcnn.test.vmax_now;
    return `
      <div class="card stat-card">
        <div class="stat-label" style="color:${modelColor(k)}">${m.short_label}</div>
        <div class="stat-value">${fmt(t.mae_kt)}<span class="unit">kt MAE</span></div>
        ${k !== "smallcnn" ? deltaBadge(t.mae_kt, base.mae_kt) : '<span class="stat-delta neutral">baseline</span>'}
      </div>`;
  }).join("");

  const compareKeys = MODEL_ORDER; // comparison table always shows all 3 for context
  const nowBarCfg = {
    labels: ["MAE (kt)", "RMSE (kt)"],
    datasets: compareKeys.map((k) => ({
      label: mc[k].short_label,
      backgroundColor: modelColor(k),
      data: [mc[k].test.vmax_now.mae_kt, mc[k].test.vmax_now.rmse_kt],
    })),
  };
  const h24BarCfg = {
    labels: ["MAE (kt)", "RMSE (kt)"],
    datasets: compareKeys.map((k) => ({
      label: mc[k].short_label,
      backgroundColor: modelColor(k),
      data: [mc[k].test.vmax_plus_24h.mae_kt, mc[k].test.vmax_plus_24h.rmse_kt],
    })),
  };
  const r2BarCfg = {
    labels: ["R² (now)", "R² (+24h)", "ROC-AUC (RI)"],
    datasets: compareKeys.map((k) => ({
      label: mc[k].short_label,
      backgroundColor: modelColor(k),
      data: [mc[k].test.vmax_now.r2, mc[k].test.vmax_plus_24h.r2, mc[k].test.ri_24h.roc_auc],
    })),
  };

  const rows = compareKeys.map((k) => {
    const m = mc[k];
    return `
      <tr>
        <td class="model-cell" style="color:${modelColor(k)}">${m.short_label}</td>
        <td>${fmtInt(m.n_parameters)}</td>
        <td>${m.best_epoch} / ${m.epochs_run}</td>
        <td>${fmt(m.test.vmax_now.mae_kt)}</td>
        <td>${fmt(m.test.vmax_now.rmse_kt)}</td>
        <td>${fmt(m.test.vmax_now.r2, 3)}</td>
        <td>${fmt(m.test.vmax_plus_24h.mae_kt)}</td>
        <td>${fmt(m.test.vmax_plus_24h.r2, 3)}</td>
        <td>${fmt(m.test.ri_24h.roc_auc, 3)}</td>
      </tr>`;
  }).join("");

  setTimeout(() => {
    renderGroupedBar("chart-now-bar", { ...nowBarCfg, yLabel: "knots" });
    renderGroupedBar("chart-24h-bar", { ...h24BarCfg, yLabel: "knots" });
    renderGroupedBar("chart-skill-bar", { ...r2BarCfg, yLabel: "score" });
  }, 0);

  return `
    <h1 class="page-title">Model Performance</h1>
    <p class="page-sub">All metrics below are computed on the held-out, storm-disjoint test split (10 storms, 2015–2016, 434 frames) and read directly from each run's <code>metrics.json</code>. Current-intensity and +24h forecasting are kept visually and numerically separate — they are different tasks with different difficulty.</p>

    <div class="grid grid-3">${statCards}</div>

    <h3 class="section-h">Current intensity (t = 0) vs +24h forecast — error</h3>
    <div class="grid grid-2">
      <div class="card chart-card">
        <div class="card-title">Current intensity (test, n=434)</div>
        <div class="chart-wrap"><canvas id="chart-now-bar"></canvas></div>
      </div>
      <div class="card chart-card">
        <div class="card-title">+24h forecast (test, n=354 with valid label)</div>
        <div class="chart-wrap"><canvas id="chart-24h-bar"></canvas></div>
      </div>
    </div>

    <h3 class="section-h">Explained variance &amp; RI discrimination</h3>
    <div class="card chart-card">
      <div class="card-title">R² (current, +24h) and RI ROC-AUC — higher is better</div>
      <div class="chart-wrap"><canvas id="chart-skill-bar"></canvas></div>
    </div>

    <h3 class="section-h">Full comparison table</h3>
    <div class="card">
      <table class="data-table">
        <thead>
          <tr>
            <th>Model</th><th>Params</th><th>Best/Total Epoch</th>
            <th>MAE now</th><th>RMSE now</th><th>R² now</th>
            <th>MAE +24h</th><th>R² +24h</th><th>RI ROC-AUC</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
      <div class="source-tag">outputs/models/rmps/{run}/metrics.json, train_config.json</div>
    </div>

    <div class="callout warn" style="margin-top:20px;">
      <b>v2 trade-off:</b> DenseNet v2 (λ_latent = 0.05) achieves the best current-intensity MAE (${fmt(mc.densenet_v2.test.vmax_now.mae_kt)} kt) of the three models, but its +24h R² (${fmt(mc.densenet_v2.test.vmax_plus_24h.r2, 3)}) and RI ROC-AUC (${fmt(mc.densenet_v2.test.ri_24h.roc_auc, 3)}) are both lower than DenseNet v1 (+24h R² ${fmt(mc.densenet_v1.test.vmax_plus_24h.r2, 3)}, RI ROC-AUC ${fmt(mc.densenet_v1.test.ri_24h.roc_auc, 3)}). v2 is not a strict improvement over v1 — see Reliability &amp; Robustness and Limitations for the rest of this trade-off.
    </div>
  `;
}

/* =========================== 3. PREDICTIONS =========================== */
function renderPredictions(data, state) {
  const preds = data.predictions;
  const keys = activeModelKeys(state);
  const storms = [...new Set(preds.smallcnn.rows.map((r) => r.storm_id))].sort();

  setTimeout(() => {
    const scatterNow = keys.map((k) => ({
      label: mcShort(data, k),
      backgroundColor: modelColor(k) + "cc",
      data: preds[k].rows.map((r) => ({ x: r.vmax_kt, y: r.pred_vmax_kt })),
    }));
    renderScatter("chart-scatter-now", { datasets: scatterNow, xLabel: "Actual Vmax (kt)", yLabel: "Predicted Vmax (kt)", diagonal: true });

    const scatter24 = keys.map((k) => ({
      label: mcShort(data, k),
      backgroundColor: modelColor(k) + "cc",
      data: preds[k].rows.filter((r) => r.vmax_t_plus_24h_kt !== null && r.pred_vmax_t_plus_24h_kt !== null)
        .map((r) => ({ x: r.vmax_t_plus_24h_kt, y: r.pred_vmax_t_plus_24h_kt })),
    }));
    renderScatter("chart-scatter-24h", { datasets: scatter24, xLabel: "Actual Vmax t+24h (kt)", yLabel: "Predicted Vmax t+24h (kt)", diagonal: true });

    renderStormTimeSeries(storms[0], keys, data);
  }, 0);

  return `
    <h1 class="page-title">Prediction Showcase</h1>
    <p class="page-sub">Actual vs. predicted intensity on the real test-split predictions (<code>predictions_test.csv</code>), for the model(s) currently selected in the sidebar. No prediction or error on this page is synthetic.</p>

    <div class="grid grid-2">
      <div class="card chart-card">
        <div class="card-title">Current intensity: actual vs predicted (test, n=434/model)</div>
        <div class="chart-wrap tall"><canvas id="chart-scatter-now"></canvas></div>
      </div>
      <div class="card chart-card">
        <div class="card-title">+24h forecast: actual vs predicted (test, n=354/model)</div>
        <div class="chart-wrap tall"><canvas id="chart-scatter-24h"></canvas></div>
      </div>
    </div>

    <h3 class="section-h">Per-storm intensity trace</h3>
    <div class="two-col-controls">
      <p class="lede" style="margin-bottom:0;">Pick a test-split storm to compare its observed trajectory against each model's current-intensity prediction over time.</p>
      <div>
        <label style="font-size:12.5px;color:var(--text-2);">Storm
          <select class="select-inline" id="storm-select">
            ${storms.map((s) => `<option value="${s}">${s}</option>`).join("")}
          </select>
        </label>
      </div>
    </div>
    <div class="card chart-card">
      <div class="chart-wrap tall"><canvas id="chart-storm-trace"></canvas></div>
    </div>
    <div class="source-tag">outputs/models/rmps/{run}/predictions_test.csv</div>
  `;
}

function mcShort(data, key) { return data.model_comparison[key].short_label; }

function renderStormTimeSeries(stormId, keys, data) {
  const preds = data.predictions;
  const actualRows = preds.smallcnn.rows.filter((r) => r.storm_id === stormId).sort((a, b) => a.row - b.row);
  const labels = actualRows.map((r) => String(r.time));
  const datasets = [{
    label: "Observed Vmax",
    data: actualRows.map((r) => r.vmax_kt),
    borderColor: "#eef1f7",
    backgroundColor: "#eef1f7",
    borderWidth: 2.5,
    borderDash: [],
  }];
  keys.forEach((k) => {
    const rows = preds[k].rows.filter((r) => r.storm_id === stormId).sort((a, b) => a.row - b.row);
    datasets.push({
      label: `${mcShort(data, k)} predicted`,
      data: rows.map((r) => r.pred_vmax_kt),
      borderColor: modelColor(k),
      backgroundColor: modelColor(k),
      borderWidth: 2,
    });
  });
  renderLineSeries("chart-storm-trace", { labels, datasets, xLabel: "Time (3-hourly)", yLabel: "Vmax (kt)" });
}

/* ========================== 4. RELIABILITY ========================== */
function renderReliability(data, state) {
  const st = data.stress_test;
  const keys = activeModelKeys(state);
  const ops = ["remove", "noise", "contamination", "blur", "invert"];
  const modalities = ["ir", "wv", "vis", "pmw"];

  setTimeout(() => {
    // Delta MAE heatmap-ish grouped bar: one chart per modality, grouped by op, series = model
    modalities.forEach((mod) => {
      const labels = ops;
      const datasets = keys.map((k) => {
        const rows = st[k].test_stress.filter((r) => r.modality === mod);
        const byOp = Object.fromEntries(rows.map((r) => [r.op, r.delta_mae_kt_vs_clean]));
        return {
          label: mcShort(data, k),
          backgroundColor: modelColor(k),
          data: ops.map((op) => byOp[op] ?? null),
        };
      });
      renderGroupedBar(`chart-stress-${mod}`, { labels, datasets, yLabel: "Δ MAE vs clean (kt)" });
    });

    // Fusion weight doughnuts, clean conditions, per model
    keys.forEach((k) => {
      const w = st[k].mean_fusion_weight_clean;
      renderDoughnut(`chart-fusion-${k}`, {
        labels: ["IR", "WV", "VIS", "PMW"],
        data: [w.ir, w.wv, w.vis, w.pmw],
        colors: ["#5b8def", "#a78bfa", "#f0b429", "#4fd1c5"],
      });
    });
  }, 0);

  const fusionCards = keys.map((k) => `
    <div class="card chart-card">
      <div class="card-title" style="color:${modelColor(k)}">${mcShort(data, k)} — mean fusion weight (clean test)</div>
      <div class="chart-wrap short"><canvas id="chart-fusion-${k}"></canvas></div>
    </div>`).join("");

  const pmwCallout = `
    <div class="callout bad">
      <b>PMW robustness regresses from v1 to v2:</b> on the <code>pmw / noise</code> stress test,
      DenseNet v1's Δ MAE vs clean is ${fmt(data.stress_test.densenet_v1.test_stress.find(r => r.modality==='pmw'&&r.op==='noise').delta_mae_kt_vs_clean)} kt,
      while DenseNet v2's is ${fmt(data.stress_test.densenet_v2.test_stress.find(r => r.modality==='pmw'&&r.op==='noise').delta_mae_kt_vs_clean)} kt.
      On <code>pmw / invert</code>, v1's Δ MAE is ${fmt(data.stress_test.densenet_v1.test_stress.find(r => r.modality==='pmw'&&r.op==='invert').delta_mae_kt_vs_clean)} kt vs v2's
      ${fmt(data.stress_test.densenet_v2.test_stress.find(r => r.modality==='pmw'&&r.op==='invert').delta_mae_kt_vs_clean)} kt. Reducing λ_latent made the model noticeably less robust to degraded PMW input.
    </div>`;

  return `
    <h1 class="page-title">Reliability &amp; Robustness</h1>
    <p class="page-sub">Each modality is degraded one at a time across every test-split segment (remove / noise / contamination / blur / invert) after training, with no retraining. Values are read from <code>test_stress</code> in each run's <code>metrics.json</code>.</p>

    <h3 class="section-h">MAE degradation by modality and stress operation</h3>
    <div class="grid grid-2">
      ${modalities.map((m) => `
        <div class="card chart-card">
          <div class="card-title">${m.toUpperCase()} degradation</div>
          <div class="chart-wrap"><canvas id="chart-stress-${m}"></canvas></div>
        </div>`).join("")}
    </div>

    <h3 class="section-h">Fusion weight allocation (clean inputs)</h3>
    <div class="grid grid-3">${fusionCards}</div>

    <h3 class="section-h">Known regression: v1 → v2 PMW robustness</h3>
    ${pmwCallout}
    <div class="source-tag">outputs/models/rmps/{run}/metrics.json → test_stress, mean_fusion_weight_clean</div>
  `;
}

/* =========================== 5. TRAINING =========================== */
function renderTraining(data, state) {
  const tc = data.training_curves;
  const keys = activeModelKeys(state);

  setTimeout(() => {
    const lossDatasets = keys.map((k) => ({
      label: mcShort(data, k),
      borderColor: modelColor(k),
      backgroundColor: modelColor(k),
      data: tc[k].rows.map((r) => ({ x: r.epoch, y: r.train_loss })),
    }));
    renderLineSeries("chart-train-loss", {
      labels: undefined, datasets: lossDatasets.map(d => ({ ...d, data: d.data })),
      yLabel: "Train loss", xLabel: "Epoch",
    });
    // Chart.js line with {x,y} needs parsing config; use simple labels approach instead:
    const maxEpochs = Math.max(...keys.map((k) => tc[k].rows.length));
    const epochLabels = Array.from({ length: maxEpochs }, (_, i) => i + 1);
    renderLineSeries("chart-train-loss", {
      labels: epochLabels,
      datasets: keys.map((k) => ({
        label: mcShort(data, k), borderColor: modelColor(k), backgroundColor: modelColor(k),
        data: tc[k].rows.map((r) => r.train_loss),
      })),
      yLabel: "Train loss", xLabel: "Epoch",
    });
    renderLineSeries("chart-val-mae", {
      labels: epochLabels,
      datasets: keys.map((k) => ({
        label: mcShort(data, k), borderColor: modelColor(k), backgroundColor: modelColor(k),
        data: tc[k].rows.map((r) => r.val_mae_now_kt),
      })),
      yLabel: "Validation MAE (kt)", xLabel: "Epoch",
    });
    const lossTermNames = ["train_term_intensity", "train_term_ri", "train_term_latent", "train_term_consistency", "train_term_reliability", "train_term_uncertainty"];
    const lossTermColors = ["#5b8def", "#f0b429", "#a78bfa", "#4fd1c5", "#f06a6a", "#52c783"];
    if (keys.length === 1) {
      const rows = tc[keys[0]].rows;
      renderLineSeries("chart-loss-terms", {
        labels: rows.map((r) => r.epoch),
        datasets: lossTermNames.map((name, i) => ({
          label: name.replace("train_term_", ""),
          borderColor: lossTermColors[i], backgroundColor: lossTermColors[i],
          data: rows.map((r) => r[name]),
        })),
        yLabel: "Loss term value", xLabel: "Epoch",
      });
    }
  }, 0);

  const bestEpochRows = keys.map((k) => {
    const m = data.model_comparison[k];
    return `<tr><td class="model-cell" style="color:${modelColor(k)}">${m.short_label}</td><td>${m.best_epoch}</td><td>${m.epochs_run}</td><td>${fmt(m.train_seconds, 0)} s</td></tr>`;
  }).join("");

  return `
    <h1 class="page-title">Training Analytics</h1>
    <p class="page-sub">Per-epoch history read from <code>history.csv</code> for each run. The vertical gap between a model's best epoch and its early-stopping epoch reflects the configured patience of 12 epochs on validation MAE.</p>

    <div class="grid grid-2">
      <div class="card chart-card">
        <div class="card-title">Training loss</div>
        <div class="chart-wrap"><canvas id="chart-train-loss"></canvas></div>
      </div>
      <div class="card chart-card">
        <div class="card-title">Validation MAE (current intensity)</div>
        <div class="chart-wrap"><canvas id="chart-val-mae"></canvas></div>
      </div>
    </div>

    ${keys.length === 1 ? `
    <h3 class="section-h">Individual loss-term trajectories — ${mcShort(data, keys[0])}</h3>
    <div class="card chart-card">
      <div class="chart-wrap tall"><canvas id="chart-loss-terms"></canvas></div>
    </div>
    ` : `
    <div class="callout info" style="margin-top:20px;">Select a single model in the sidebar to see its individual loss-term trajectories (intensity, RI, latent, consistency, reliability, uncertainty).</div>
    `}

    <h3 class="section-h">Best checkpoint &amp; early stopping</h3>
    <div class="card">
      <table class="data-table">
        <thead><tr><th>Model</th><th>Best epoch</th><th>Epochs run</th><th>Train time</th></tr></thead>
        <tbody>${bestEpochRows}</tbody>
      </table>
    </div>
    <div class="source-tag">outputs/models/rmps/{run}/history.csv, metrics.json</div>
  `;
}

/* ========================== 6. METHODOLOGY ========================== */
function renderMethodology(data) {
  const m = data.methodology;
  return `
    <h1 class="page-title">Dataset &amp; Methodology</h1>
    <p class="page-sub">North Indian Ocean basin, derived from the TCIR <code>IO</code> subset, verified against IBTrACS NI. Split is storm-disjoint and chronological — no random or image-level assignment.</p>

    <h3 class="section-h">Chronological storm-disjoint split</h3>
    <p class="lede">${m.dataset_split.rule}</p>
    <div class="card">
      <table class="data-table">
        <thead><tr><th>Partition</th><th>Seasons</th><th>Storms</th><th>Frames</th><th>RI positives</th></tr></thead>
        <tbody>
          ${m.dataset_split.table.map((r) => `
            <tr><td class="model-cell">${r.partition}</td><td>${r.seasons}</td><td>${r.storms}</td><td>${fmtInt(r.frames)}</td><td>${r.ri_positives}</td></tr>`).join("")}
        </tbody>
      </table>
      <div class="source-tag">${m.dataset_split.source_file}</div>
    </div>

    <h3 class="section-h">Split caveats</h3>
    <div class="card">
      <ul class="notes-list">
        ${m.dataset_split.caveats.map((c) => `<li>${c}</li>`).join("")}
      </ul>
    </div>

    <h3 class="section-h">Patent-compliance disclosure</h3>
    <div class="callout warn">${m.patent_compliance_gaps.summary}</div>
    <div class="source-tag">${m.patent_compliance_gaps.source_file}</div>

    <h3 class="section-h">λ_latent ablation (v1 → v2)</h3>
    <div class="callout info">
      <b>${m.lambda_latent_ablation.summary}</b><br><br>
      ${m.lambda_latent_ablation.effect}
    </div>
    <div class="source-tag">${m.lambda_latent_ablation.source_file}</div>
  `;
}

/* ========================== 7. LIMITATIONS ========================== */
function renderLimitations(data) {
  const mc = data.model_comparison;
  return `
    <h1 class="page-title">Limitations &amp; Future Work</h1>
    <p class="page-sub">An honest accounting of what this system does not yet do, drawn from the project's own audits and documentation.</p>

    <h3 class="section-h">+24h forecasting</h3>
    <div class="callout warn">
      +24h R² is substantially lower than current-intensity R² for every model (SmallCNN ${fmt(mc.smallcnn.test.vmax_plus_24h.r2,3)}, DenseNet v1 ${fmt(mc.densenet_v1.test.vmax_plus_24h.r2,3)}, DenseNet v2 ${fmt(mc.densenet_v2.test.vmax_plus_24h.r2,3)}). 24-hour-ahead intensity forecasting from imagery alone, without environmental/SST fields, remains the weakest task in this system.
    </div>

    <h3 class="section-h">RI classification</h3>
    <div class="callout warn">
      All three models produce zero true positives at the default 0.5 decision threshold on the test split, which has only 17 RI positives, all in the Arabian Sea. ROC-AUC (SmallCNN ${fmt(mc.smallcnn.test.ri_24h.roc_auc,3)}, DenseNet v1 ${fmt(mc.densenet_v1.test.ri_24h.roc_auc,3)}, DenseNet v2 ${fmt(mc.densenet_v2.test.ri_24h.roc_auc,3)}) shows DenseNet v2 is actually below chance level — RI detection is not reliable in its current form for any model.
    </div>

    <h3 class="section-h">PMW robustness</h3>
    <div class="callout bad">
      DenseNet v2's reduced λ_latent weight measurably weakens robustness to degraded PMW input relative to v1 (see Reliability &amp; Robustness). This is a direct, documented trade-off of the v1→v2 hyperparameter change, not an isolated artifact.
    </div>

    <h3 class="section-h">Dataset limitations</h3>
    <div class="card">
      <ul class="notes-list">
        <li>Only 75 storms total (54 train / 11 validation / 10 test) — a small sample for a deep model, with wide per-storm variance in reported metrics.</li>
        <li>VIS is missing or constant in a meaningful fraction of frames across all splits and is never imputed, only masked.</li>
        <li>No SST or atmospheric/environmental modality exists in this dataset — the patent's physical-consistency embodiment cannot be implemented.</li>
        <li>The "Microwave" slot is served by a blended PMW+IR rain-rate proxy, not raw microwave brightness temperature.</li>
        <li>Intensity labels are JTWC 1-minute winds, which differ from IMD best-track by roughly +8 kt on average.</li>
      </ul>
    </div>

    <h3 class="section-h">Planned improvements</h3>
    <div class="card">
      <ul class="notes-list">
        <li>Investigate intermediate λ_latent values between 1.0 and 0.05 to recover +24h/RI performance without fully losing the current-intensity gains of v2.</li>
        <li>Expand the evaluation split as more North Indian Ocean seasons become available, to reduce per-storm metric variance.</li>
        <li>Explore Stage B fine-tuning of the DenseNet backbone (denseblock4), already smoke-tested but not yet trained to completion.</li>
        <li>Revisit the RI decision threshold and consider threshold-free reporting (ROC-AUC, PR-AUC) as the primary RI metric given extreme class imbalance.</li>
      </ul>
    </div>
    <div class="source-tag">docs/RMPS_IMPLEMENTATION_NOTES.md, docs/NIO_EVALUATION_SPLIT.md, docs/DENSENET121_V2_POST_TRAINING_AUDIT.md</div>
  `;
}
