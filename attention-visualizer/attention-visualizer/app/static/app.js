/* Attention Visualizer front-end (vanilla JS, no build step).
 *
 * The API returns attention as [head][target_token][source_token]. This file
 * renders one head (or the head average) as a heatmap or as alignment lines,
 * plus small thumbnails of every head for quick comparison.
 */
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const AVERAGE = -1;

const state = { data: null, head: AVERAGE, view: "heatmap", threshold: 0.1 };
const $ = (id) => document.getElementById(id);

/* ---------- small helpers ---------- */

function el(tag, { className, text, attrs = {}, dataset = {} } = {}, children = []) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  Object.entries(dataset).forEach(([k, v]) => (node.dataset[k] = v));
  children.forEach((c) => node.appendChild(c));
  return node;
}

function svgEl(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Mean over heads: [head][T][S] -> [T][S]. */
function averageHeads(attention) {
  const heads = attention.length;
  return attention[0].map((row, t) => row.map((_, s) => attention.reduce((sum, h) => sum + h[t][s], 0) / heads));
}

function currentMatrix() {
  const { attention } = state.data;
  return state.head === AVERAGE ? averageHeads(attention) : attention[state.head];
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
  return body;
}

/* ---------- tooltip ---------- */

const tooltip = el("div", { attrs: { id: "tooltip", role: "tooltip" } });
document.body.appendChild(tooltip);

function showTooltip(event, message) {
  tooltip.textContent = message;
  tooltip.style.left = `${event.clientX + 12}px`;
  tooltip.style.top = `${event.clientY + 12}px`;
  tooltip.style.opacity = 1;
}
const hideTooltip = () => (tooltip.style.opacity = 0);

/* ---------- heatmap ---------- */

function renderHeatmap(container, matrix, src, tgt, { compact = false } = {}) {
  const grid = el("div", { className: compact ? "heatmap compact" : "heatmap" });
  grid.style.gridTemplateColumns = `${compact ? "" : "auto "}repeat(${src.length}, ${compact ? "14px" : "minmax(40px, 1fr)"})`;

  grid.appendChild(el("div", { className: "hm-corner" }));
  src.forEach((token, c) => grid.appendChild(el("div", { className: "hm-col", text: token, dataset: { c } })));

  tgt.forEach((token, r) => {
    grid.appendChild(el("div", { className: "hm-row", text: token, dataset: { r } }));
    src.forEach((_, c) => {
      const weight = matrix[r][c];
      const fill = el("div", { className: "fill" });
      fill.style.opacity = Math.pow(weight, 0.75).toFixed(3);
      const label = weight >= 0.1 ? el("span", { text: weight.toFixed(2) }) : null;
      if (label && weight > 0.45) label.style.color = "#fff";
      const cell = el("div", {
        className: "hm-cell", dataset: { r, c },
        attrs: { "aria-label": `${tgt[r]} attends to ${src[c]}: ${weight.toFixed(2)}` },
      }, label ? [fill, label] : [fill]);
      grid.appendChild(cell);
    });
  });

  if (!compact) wireHeatmapHover(grid, matrix, src, tgt);
  container.replaceChildren(grid);
}

function wireHeatmapHover(grid, matrix, src, tgt) {
  const highlight = (r, c) => {
    grid.querySelectorAll("[data-r], [data-c]").forEach((node) => {
      const isRow = node.classList.contains("hm-row"), isCol = node.classList.contains("hm-col");
      const inRow = node.dataset.r === String(r), inCol = node.dataset.c === String(c);
      node.classList.toggle("active", (isRow && inRow) || (isCol && inCol));
      const related = isRow ? inRow : isCol ? (c === null || inCol) : inRow || (c !== null && inCol);
      node.classList.toggle("dim", !related);
    });
  };
  const clear = () => grid.querySelectorAll(".dim, .active").forEach((n) => n.classList.remove("dim", "active"));

  grid.addEventListener("mouseover", (event) => {
    const node = event.target.closest("[data-r], [data-c]");
    if (!node) return;
    const r = node.dataset.r !== undefined ? Number(node.dataset.r) : null;
    const c = node.dataset.c !== undefined ? Number(node.dataset.c) : null;
    if (r !== null) highlight(r, c);
    if (r !== null && c !== null) showTooltip(event, `“${tgt[r]}” ← “${src[c]}”: ${matrix[r][c].toFixed(3)}`);
  });
  grid.addEventListener("mousemove", (e) => tooltip.style.opacity === "1" && showTooltip(e, tooltip.textContent));
  grid.addEventListener("mouseleave", () => { clear(); hideTooltip(); });
  grid.addEventListener("mouseout", (e) => { if (e.target.closest(".hm-cell")) hideTooltip(); });
}

/* ---------- alignment lines ---------- */

function renderLines(container, matrix, src, tgt, threshold) {
  const slot = 92, boxW = 78, boxH = 30, pad = 12, gap = 190;
  const width = Math.max(src.length, tgt.length) * slot + pad * 2;
  const height = boxH * 2 + gap + pad * 2;
  const svg = svgEl("svg", { class: "lines-view", viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
    "aria-label": "Alignment lines between source and target tokens" });

  const xs = (i, n) => pad + ((width - pad * 2) / n) * (i + 0.5);
  const yTop = pad + boxH, yBottom = pad + boxH + gap;

  const lines = svgEl("g");
  tgt.forEach((_, t) => src.forEach((__, s) => {
    const w = matrix[t][s];
    if (w < threshold) return;
    lines.appendChild(svgEl("line", {
      x1: xs(s, src.length), y1: yTop, x2: xs(t, tgt.length), y2: yBottom,
      "stroke-width": (1 + 5 * w).toFixed(2), opacity: Math.min(1, 0.15 + w).toFixed(2), "data-t": t, "data-s": s,
    }));
  }));
  svg.appendChild(lines);

  const drawTokens = (tokens, y, kind) => tokens.forEach((token, i) => {
    const x = xs(i, tokens.length);
    const group = svgEl("g", { class: "tok", "data-kind": kind, "data-i": i });
    group.appendChild(svgEl("rect", { x: x - boxW / 2, y: y - (kind === "src" ? boxH : 0), width: boxW, height: boxH, rx: 6 }));
    group.appendChild(svgEl("text", { x, y: y + (kind === "src" ? -boxH / 2 : boxH / 2) + 5 }, token));
    svg.appendChild(group);
  });
  drawTokens(src, yTop, "src");
  drawTokens(tgt, yBottom, "tgt");

  svg.addEventListener("mouseover", (event) => {
    const group = event.target.closest(".tok");
    if (!group) return;
    const attr = group.dataset.kind === "tgt" ? "t" : "s";
    group.classList.add("active");
    lines.querySelectorAll("line").forEach((l) => l.classList.toggle("dim", l.dataset[attr] !== group.dataset.i));
  });
  svg.addEventListener("mouseout", () => {
    svg.querySelectorAll(".active").forEach((n) => n.classList.remove("active"));
    lines.querySelectorAll(".dim").forEach((l) => l.classList.remove("dim"));
  });
  container.replaceChildren(svg);
}

/* ---------- page assembly ---------- */

function renderMain() {
  const { source_tokens: src, target_tokens: tgt } = state.data;
  const matrix = currentMatrix();
  $("threshold-group").hidden = state.view !== "lines";
  if (state.view === "heatmap") renderHeatmap($("main-view"), matrix, src, tgt);
  else renderLines($("main-view"), matrix, src, tgt, state.threshold);

  document.querySelectorAll("#head-buttons button").forEach((b) =>
    b.setAttribute("aria-pressed", String(Number(b.dataset.head) === state.head)));
  document.querySelectorAll(".mini").forEach((b) =>
    b.setAttribute("aria-pressed", String(Number(b.dataset.head) === state.head)));
}

function buildHeadControls() {
  const { n_heads: nHeads, attention, source_tokens: src, target_tokens: tgt } = state.data;
  const choices = [{ head: AVERAGE, label: "Average" }, ...Array.from({ length: nHeads }, (_, h) => ({ head: h, label: `Head ${h + 1}` }))];

  $("head-buttons").replaceChildren(...choices.map(({ head, label }) =>
    el("button", { text: label, attrs: { type: "button" }, dataset: { head } })));

  $("small-multiples").replaceChildren(...choices.map(({ head, label }) => {
    const holder = el("div");
    renderHeatmap(holder, head === AVERAGE ? averageHeads(attention) : attention[head], src, tgt, { compact: true });
    return el("button", { className: "mini", attrs: { type: "button" }, dataset: { head } },
      [el("div", { className: "mini-title", text: label }), holder]);
  }));
}

function showResult(data) {
  state.data = data;
  state.head = AVERAGE;
  $("translation").textContent = data.translation || "(empty output)";
  const warning = $("unknown-warning");
  warning.hidden = data.unknown_tokens.length === 0;
  warning.textContent = `Unknown word(s): ${data.unknown_tokens.join(", ")} — the model maps them to <unk>, so the translation is unreliable. See “Words the model knows” below.`;
  buildHeadControls();
  renderMain();
  $("result").hidden = false;
  $("compare").hidden = false;
}

async function translate(sentence) {
  const status = $("status"), button = document.querySelector("#translate-form button");
  status.className = "status";
  status.textContent = "Translating…";
  button.disabled = true;
  try {
    showResult(await api("/api/translate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sentence }),
    }));
    status.textContent = "";
  } catch (err) {
    status.className = "status error";
    status.textContent = err.message;
  } finally {
    button.disabled = false;
  }
}

function bindEvents() {
  $("translate-form").addEventListener("submit", (e) => { e.preventDefault(); translate($("sentence").value.trim()); });

  document.addEventListener("click", (event) => {
    const headBtn = event.target.closest("#head-buttons button, .mini");
    if (headBtn) { state.head = Number(headBtn.dataset.head); renderMain(); }
    const viewBtn = event.target.closest("[data-view]");
    if (viewBtn) {
      state.view = viewBtn.dataset.view;
      document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b === viewBtn)));
      renderMain();
    }
  });

  $("threshold").addEventListener("input", (e) => {
    state.threshold = Number(e.target.value);
    $("threshold-value").textContent = state.threshold.toFixed(2);
    renderMain();
  });
}

async function init() {
  bindEvents();
  try {
    const [health, examples, vocab] = await Promise.all([api("/api/health"), api("/api/examples"), api("/api/vocab")]);
    const m = health.metrics || {};
    $("model-info").textContent =
      `Bidirectional GRU encoder → GRU decoder with ${health.n_heads}-head attention (1 layer). ` +
      `Source vocab ${health.src_vocab}, target vocab ${health.tgt_vocab}. ` +
      (m.train_pairs ? `Trained on ${m.train_pairs.toLocaleString()} pairs; held-out test BLEU ${m.test_bleu}, exact match ${(m.test_exact_match * 100).toFixed(1)}%.` : "");
    $("vocab-list").textContent = vocab.words.join(" · ");
    $("examples").replaceChildren(...examples.examples.map((text) =>
      el("button", { text, attrs: { type: "button" } })));
    $("examples").addEventListener("click", (e) => {
      if (e.target.tagName !== "BUTTON") return;
      $("sentence").value = e.target.textContent;
      translate(e.target.textContent);
    });
    $("sentence").value = examples.examples[0];
    translate(examples.examples[0]);
  } catch (err) {
    $("status").className = "status error";
    $("status").textContent = `Could not reach the API: ${err.message}`;
  }
}

init();
