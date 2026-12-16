// Rendering hasil prediksi. Semua teks dari server dimasukkan lewat textContent / atribut, bukan innerHTML.
const $ = (id) => document.getElementById(id);
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const SVG_NS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

export function renderModelChip(info) {
  const chip = $("model-chip");
  chip.dataset.state = info.is_mock ? "mock" : "real";
  $("model-chip-text").textContent = info.is_mock ? "Mode simulasi" : `Model asli · ${info.device}`;
  chip.title = `${info.name}. ${info.note}`;
}

export function renderModelError() {
  $("model-chip").dataset.state = "error";
  $("model-chip-text").textContent = "Server tidak terjangkau";
}

function renderBars(actions) {
  const list = $("action-bars");
  list.replaceChildren();
  const top = Math.max(...actions.map((a) => a.probability));
  for (const a of [...actions].sort((x, y) => y.probability - x.probability)) {
    const li = document.createElement("li");
    li.className = "bar";
    li.dataset.cheat = String(a.is_cheat);
    li.dataset.top = String(a.probability === top);
    const name = document.createElement("span");
    name.textContent = a.label;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    track.append(fill);
    const out = document.createElement("output");
    out.textContent = pct(a.probability, 1);
    li.append(name, track, out);
    list.append(li);
    requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = pct(a.probability))));
  }
}

function renderTimeline(values, threshold) {
  const W = 300, H = 92, PAD = 6;
  const x = (i) => PAD + (i / (values.length - 1 || 1)) * (W - 2 * PAD);
  const y = (v) => H - PAD - v * (H - 2 * PAD);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none" });
  root.append(svg("line", { x1: PAD, x2: W - PAD, y1: y(threshold), y2: y(threshold), stroke: "#111", "stroke-dasharray": "4 3", "stroke-width": 1 }));
  const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`);
  root.append(svg("polygon", { points: `${x(0)},${y(0)} ${pts.join(" ")} ${x(values.length - 1)},${y(0)}`, fill: "rgba(255,75,65,0.18)" }));
  root.append(svg("polyline", { points: pts.join(" "), fill: "none", stroke: "#e0362d", "stroke-width": 2, "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" }));
  $("timeline").replaceChildren(root);
}

export function renderResult(p) {
  const isCheat = p.verdict === "cheat";
  $("result").hidden = false;

  const pill = $("verdict-pill");
  pill.textContent = isCheat ? "Cheat" : "Normal";
  pill.className = `pill ${isCheat ? "pill-bad" : "pill-ok"}`;
  $("cheat-pct").textContent = pct(p.cheat_probability);

  const meter = $("meter");
  meter.dataset.verdict = p.verdict;
  meter.setAttribute("aria-label", `Probabilitas cheat ${pct(p.cheat_probability)}, ambang ${pct(p.threshold)}`);
  $("meter-tick").style.left = pct(p.threshold);
  const fill = $("meter-fill");
  fill.style.width = "0";
  requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = pct(p.cheat_probability))));

  const top = p.actions.find((a) => a.name === p.top_action);
  $("verdict-note").textContent = `Aksi paling mungkin: ${top.label} (${pct(top.probability)}). Klip ditandai cheat bila probabilitas melewati ${pct(p.threshold)}.`;

  renderBars(p.actions);
  renderTimeline(p.frame_cheat_probability, p.threshold);
  $("result-meta").textContent = `${p.n_frames} frame · ${(p.inference_ms / 1000).toFixed(2)} dtk${p.is_mock ? " · hasil simulasi, bukan prediksi model" : ""}`;
}

export function clearResult() {
  $("result").hidden = true;
}
