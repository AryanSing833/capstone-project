const FEATURES = ["latitude", "longitude", "wind_kt", "pressure_hpa", "wind_change_6h", "pressure_change_6h", "translation_speed_kt", "movement_direction_deg"];
let predictionMap;
let historyMap;

function createMap(elementId, center = [15, 80]) {
  const map = L.map(elementId).setView(center, 5);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);
  return map;
}

function showError(message) {
  const error = document.getElementById("error");
  error.textContent = message;
  error.classList.remove("hidden");
}

function clearError() {
  document.getElementById("error").classList.add("hidden");
}

function drawPredictionMap(initial, predicted) {
  if (!predictionMap) predictionMap = createMap("prediction-map");
  predictionMap.eachLayer(layer => { if (layer instanceof L.Marker || layer instanceof L.Polyline) predictionMap.removeLayer(layer); });
  const start = [initial.latitude, initial.longitude];
  const end = [predicted.predicted_latitude, predicted.predicted_longitude];
  L.marker(start).addTo(predictionMap).bindPopup("Initial position").openPopup();
  L.marker(end).addTo(predictionMap).bindPopup("Predicted position (12h)");
  L.polyline([start, end], { color: "#f85149", weight: 3, dashArray: "8 6" }).addTo(predictionMap);
  predictionMap.fitBounds([start, end], { padding: [40, 40] });
}

async function runPrediction(event) {
  event.preventDefault();
  clearError();
  const form = new FormData(event.target);
  const payload = Object.fromEntries(form.entries());
  FEATURES.forEach(feature => { payload[feature] = Number(payload[feature]); });
  payload.horizon = Number(payload.horizon);
  try {
    const response = await fetch("/api/predict", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed");
    document.getElementById("wind-result").textContent = `${result.wind_kt.toFixed(1)} kt`;
    document.getElementById("category-result").textContent = result.category;
    document.getElementById("position-result").textContent = `${result.predicted_latitude.toFixed(2)}, ${result.predicted_longitude.toFixed(2)}`;
    drawPredictionMap(payload, result);
  } catch (error) { showError(error.message); }
}

async function loadHistory(stormId) {
  const response = await fetch(`/api/history/${encodeURIComponent(stormId)}`);
  const records = await response.json();
  if (!response.ok) throw new Error(records.error || "History unavailable");
  if (!historyMap) historyMap = createMap("history-map");
  historyMap.eachLayer(layer => { if (layer instanceof L.Marker || layer instanceof L.Polyline) historyMap.removeLayer(layer); });
  const points = records.map(record => [record.latitude, record.longitude]);
  L.polyline(points, { color: "#2f81f7", weight: 3 }).addTo(historyMap);
  points.forEach((point, index) => L.circleMarker(point, { radius: 3, color: "#2f81f7" }).addTo(historyMap).bindPopup(`${records[index].timestamp}<br>Wind: ${records[index].wind_kt} kt`));
  historyMap.fitBounds(points, { padding: [20, 20] });
  document.getElementById("history-table").innerHTML = `<table><thead><tr><th>Timestamp</th><th>Wind (kt)</th><th>Pressure (hPa)</th></tr></thead><tbody>${records.map(record => `<tr><td>${record.timestamp}</td><td>${record.wind_kt ?? "--"}</td><td>${record.pressure_hpa ?? "--"}</td></tr>`).join("")}</tbody></table>`;
}

async function bootstrap() {
  try {
    const data = await (await fetch("/api/bootstrap")).json();
    document.getElementById("dataset-summary").textContent = `${data.rows.toLocaleString()} training rows | ${data.storm_count.toLocaleString()} storms`;
    document.getElementById("metrics").textContent = JSON.stringify({ intensity: data.metrics.intensity, category: data.metrics.category, path: data.metrics.path }, null, 2);
    const select = document.getElementById("storm-select");
    data.storms.forEach(storm => select.add(new Option(storm, storm)));
    select.addEventListener("change", () => loadHistory(select.value).catch(error => showError(error.message)));
    await loadHistory(data.storms[0]);
  } catch (error) { showError(error.message); }
}

document.getElementById("prediction-form").addEventListener("submit", runPrediction);
bootstrap();
