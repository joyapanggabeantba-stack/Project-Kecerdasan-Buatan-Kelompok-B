"use strict";

/* ==========================================================
   Simulasi Prediksi Hasil Tangkapan Ikan
   Simple Linear Regression (OLS): ŷ = b0 + b1 · X
   ========================================================== */


/* ---------- 1. DATA (Tabel 4.2) ---------- */
// Format: [jumlah trip per bulan, hasil tangkapan (kg)]
const DATA = [
  [12, 1034], [15, 956],  [18, 1116], [20, 1227],
  [22, 1196], [25, 1383], [28, 1498], [30, 1417],
  [32, 1744], [35, 1822], [38, 1827], [40, 1945],
];

const X_VALUES = DATA.map(([x]) => x);
const X_MIN = Math.min(...X_VALUES);   // batas bawah rentang data
const X_MAX = Math.max(...X_VALUES);   // batas atas rentang data

const QUICK_TRIPS = [20, 30, 40, 45, 50];
const DEFAULT_TRIP = 30;


/* ---------- 2. FUNGSI BANTU ---------- */
const $ = (id) => document.getElementById(id);

const mean = (values) =>
  values.reduce((sum, v) => sum + v, 0) / values.length;

// Format angka gaya Indonesia (koma desimal, titik ribuan)
const fmt = (value, digits = 1) =>
  value.toLocaleString("id-ID", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });


/* ---------- 3. PELATIHAN MODEL (OLS) ---------- */
// b1 = Σ(X − x̄)(Y − ȳ) / Σ(X − x̄)²   |   b0 = ȳ − b1·x̄
function trainOLS(data) {
  const meanX = mean(data.map(([x]) => x));
  const meanY = mean(data.map(([, y]) => y));

  let sxx = 0;
  let sxy = 0;
  data.forEach(([x, y]) => {
    sxx += (x - meanX) ** 2;
    sxy += (x - meanX) * (y - meanY);
  });

  const b1 = sxy / sxx;
  const b0 = meanY - b1 * meanX;
  return { b0, b1 };
}

const { b0, b1 } = trainOLS(DATA);
const predict = (x) => b0 + b1 * x;


/* ---------- 4. EVALUASI MODEL ---------- */
function evaluate(data) {
  const n = data.length;
  const meanY = mean(data.map(([, y]) => y));

  let sst = 0;    // total variasi
  let sse = 0;    // jumlah kuadrat galat
  let sae = 0;    // jumlah galat absolut
  let sape = 0;   // jumlah galat persentase

  data.forEach(([x, y]) => {
    const error = y - predict(x);
    sst += (y - meanY) ** 2;
    sse += error ** 2;
    sae += Math.abs(error);
    sape += Math.abs(error) / y;
  });

  const r2 = 1 - sse / sst;
  const mse = sse / n;

  return {
    n,
    r2,
    r: Math.sqrt(r2),
    mse,
    rmse: Math.sqrt(mse),
    mae: sae / n,
    mape: (sape / n) * 100,
    s: Math.sqrt(sse / (n - 2)),   // standar galat estimasi
  };
}

const metrics = evaluate(DATA);


/* ---------- 5. TAMPILAN STATIS (model, metrik, tabel) ---------- */
function renderModel() {
  $("eq").textContent = `ŷ = ${fmt(b0, 2)} + ${fmt(b1, 2)} · X`;
  $("eqnote").textContent =
    `Setiap tambahan 1 trip per bulan dikaitkan dengan kenaikan hasil tangkapan ` +
    `rata-rata sekitar ${fmt(b1, 2)} kg. Model dilatih pada rentang ` +
    `${X_MIN} sampai ${X_MAX} trip.`;
}

function renderMetrics() {
  const rows = [
    ["Jumlah data (n)", metrics.n],
    ["Korelasi (r)", fmt(metrics.r, 3)],
    ["Determinasi (R²)", fmt(metrics.r2, 3)],
    ["MSE", fmt(metrics.mse, 1)],
    ["RMSE", `${fmt(metrics.rmse, 2)} kg`],
    ["MAE", `${fmt(metrics.mae, 2)} kg`],
    ["MAPE", `${fmt(metrics.mape, 2)}%`],
    ["Standar galat estimasi (s)", `${fmt(metrics.s, 2)} kg`],
  ];

  $("metrics").innerHTML = rows
    .map(([label, value]) => `<dt>${label}</dt><dd>${value}</dd>`)
    .join("");
}

function renderTable() {
  const header =
    "<tr><th>Bulan</th><th>Trip (X)</th><th>Aktual (kg)</th>" +
    "<th>Prediksi (kg)</th><th>Galat (kg)</th><th>Galat (%)</th></tr>";

  const body = DATA.map(([x, y], i) => {
    const predicted = predict(x);
    const error = y - predicted;
    const errorPct = (Math.abs(error) / y) * 100;

    return (
      `<tr><td>${i + 1}</td><td>${x}</td><td>${fmt(y, 0)}</td>` +
      `<td>${fmt(predicted, 1)}</td><td>${fmt(error, 1)}</td>` +
      `<td>${fmt(errorPct, 1)}%</td></tr>`
    );
  }).join("");

  $("tbl").innerHTML = header + body;
}


/* ---------- 6. PREDIKSI INTERAKTIF ---------- */
let currentTrip = DEFAULT_TRIP;

function updatePrediction(value) {
  currentTrip = Math.max(1, Math.min(80, Number(value) || 1));

  const predicted = predict(currentTrip);
  const outOfRange = currentTrip < X_MIN || currentTrip > X_MAX;

  $("xin").value = currentTrip;
  $("xr").value = Math.min(currentTrip, 60);   // slider maksimal 60

  $("yout").textContent = `${fmt(predicted, 1)} kg`;
  $("calc").textContent =
    `ŷ = ${fmt(b0, 2)} + ${fmt(b1, 2)} × ${currentTrip} = ${fmt(predicted, 1)} kg`;
  $("range").textContent =
    `Kisaran perkiraan (±1 RMSE): ${fmt(predicted - metrics.rmse, 0)} ` +
    `sampai ${fmt(predicted + metrics.rmse, 0)} kg`;
  $("warn").textContent = outOfRange
    ? `Di luar rentang data (${X_MIN} sampai ${X_MAX} trip). ` +
      `Ini ekstrapolasi, hasilnya kurang andal.`
    : "";

  drawChart();
}


/* ---------- 7. DIAGRAM SEBAR (canvas) ---------- */
const CHART_PADDING = { left: 54, right: 14, top: 12, bottom: 40 };

function drawChart() {
  const canvas = $("cv");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;

  // Siapkan kanvas (tajam di layar resolusi tinggi)
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  // Ambil warna dari variabel CSS (otomatis ikut mode terang/gelap)
  const styles = getComputedStyle(document.documentElement);
  const color = (name) => styles.getPropertyValue(name).trim();

  // Skala sumbu: menyesuaikan jika prediksi melewati batas bawaan
  const { left, right, top, bottom } = CHART_PADDING;
  const predicted = predict(currentTrip);
  const xAxisMax = Math.max(55, currentTrip + 5);
  const yAxisMax = Math.max(2400, predicted + 150);

  const toPx = (x) => left + (x / xAxisMax) * (width - left - right);
  const toPy = (y) => top + (1 - y / yAxisMax) * (height - top - bottom);

  // --- Garis kisi dan label sumbu ---
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillStyle = color("--mute");
  ctx.strokeStyle = color("--line");
  ctx.lineWidth = 1;

  for (let y = 0; y <= yAxisMax; y += 500) {
    ctx.beginPath();
    ctx.moveTo(left, toPy(y));
    ctx.lineTo(width - right, toPy(y));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(fmt(y, 0), left - 6, toPy(y) + 4);
  }

  const xStep = xAxisMax > 70 ? 20 : 10;
  for (let x = 0; x <= xAxisMax; x += xStep) {
    ctx.textAlign = "center";
    ctx.fillText(x, toPx(x), height - bottom + 16);
  }

  ctx.textAlign = "center";
  ctx.fillText("Jumlah trip per bulan", (left + width - right) / 2, height - 6);

  ctx.save();
  ctx.translate(12, (top + height - bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Hasil tangkapan (kg)", 0, 0);
  ctx.restore();

  // --- Garis regresi (putus-putus di luar rentang data) ---
  ctx.strokeStyle = color("--ln");
  ctx.lineWidth = 2.5;

  const drawSegment = (xStart, xEnd, dash) => {
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(toPx(xStart), toPy(predict(xStart)));
    ctx.lineTo(toPx(xEnd), toPy(predict(xEnd)));
    ctx.stroke();
  };

  drawSegment(0, X_MIN, [6, 5]);
  drawSegment(X_MIN, X_MAX, []);
  drawSegment(X_MAX, xAxisMax, [6, 5]);
  ctx.setLineDash([]);

  // --- Titik data aktual ---
  ctx.fillStyle = color("--pt");
  DATA.forEach(([x, y]) => {
    ctx.beginPath();
    ctx.arc(toPx(x), toPy(y), 5, 0, Math.PI * 2);
    ctx.fill();
  });

  // --- Titik prediksi pengguna beserta garis bantunya ---
  ctx.strokeStyle = color("--ink");
  ctx.fillStyle = color("--ink");
  ctx.lineWidth = 1.5;

  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(toPx(currentTrip), toPy(0));
  ctx.lineTo(toPx(currentTrip), toPy(predicted));
  ctx.lineTo(toPx(0), toPy(predicted));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillRect(toPx(currentTrip) - 6, toPy(predicted) - 6, 12, 12);
}


/* ---------- 8. EVENT DAN INISIALISASI ---------- */
$("quick").innerHTML = QUICK_TRIPS
  .map((v) => `<button type="button" data-v="${v}">${v} trip</button>`)
  .join("");

$("quick").addEventListener("click", (e) => {
  if (e.target.dataset.v) updatePrediction(e.target.dataset.v);
});
$("xin").addEventListener("input", (e) => updatePrediction(e.target.value));
$("xr").addEventListener("input", (e) => updatePrediction(e.target.value));
window.addEventListener("resize", drawChart);

renderModel();
renderMetrics();
renderTable();
updatePrediction(DEFAULT_TRIP);
