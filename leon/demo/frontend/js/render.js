// Rendering hasil prediksi. Semua teks dari server dimasukkan lewat textContent / atribut, bukan innerHTML.
const $ = (id) => document.getElementById(id);
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const SVG_NS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

export function renderModelInfo(info) {
  $("mode-note").hidden = !info.is_mock;
}

export function renderModelError() {
  const box = $("form-error");
  box.textContent = "Server tidak terjangkau. Periksa koneksi lalu muat ulang halaman.";
  box.hidden = false;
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
  root.append(svg("line", { class: "tl-threshold", x1: PAD, x2: W - PAD, y1: y(threshold), y2: y(threshold), "stroke-dasharray": "4 3", "stroke-width": 1 }));
  const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`);
  root.append(svg("polygon", { class: "tl-area", points: `${x(0)},${y(0)} ${pts.join(" ")} ${x(values.length - 1)},${y(0)}` }));
  root.append(svg("polyline", { class: "tl-line", points: pts.join(" "), "stroke-width": 2, "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" }));
  $("timeline").replaceChildren(root);
}

export function renderResult(p) {
  const isCheat = p.verdict === "cheat";
  $("result").hidden = false;

  const pill = $("verdict-pill");
  pill.textContent = isCheat ? "Cheat" : "Normal";
  pill.className = `pill ${isCheat ? "pill-bad" : "pill-ok"}`;
  $("cheat-pct").textContent = pct(p.cheat_probability);
  const label = (p.score_label ?? "Probabilitas cheat");
  $("score-label").textContent = label.toLowerCase();

  const meter = $("meter");
  meter.dataset.verdict = p.verdict;
  meter.setAttribute("aria-label", `${label} ${pct(p.cheat_probability)}, ambang ${pct(p.threshold)}`);
  $("meter-tick").style.left = pct(p.threshold);
  const fill = $("meter-fill");
  fill.style.width = "0";
  requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = pct(p.cheat_probability))));

  const top = p.actions.find((a) => a.name === p.top_action);
  $("verdict-note").textContent = `Aksi paling mungkin: ${top.label} (${pct(top.probability)}). Klip ditandai cheat bila ${label.toLowerCase()} melewati ${pct(p.threshold)}.`;

  renderBars(p.actions);
  renderTimeline(p.frame_cheat_probability, p.threshold);
  renderComponents(p.components);
  $("result-meta").textContent = `${p.n_frames} frame · ${(p.inference_ms / 1000).toFixed(2)} dtk${p.is_mock ? " · hasil simulasi, bukan prediksi model" : ""}`;
}

function renderComponents(list) {
  const box = $("components");
  box.hidden = !list?.length;
  if (!list?.length) return;
  const body = $("components-body");
  body.replaceChildren();
  for (const c of list) {
    const tr = document.createElement("tr");
    for (const text of [c.name, c.weight.toFixed(c.weight % 1 ? 1 : 0), pct(c.score)]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    body.append(tr);
  }
}

export const fmtClock = (sec) => `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;

// Analisis seluruh video: baris waktu (satu kotak per detik), daftar detik yang ditandai cheat, dan progres.
export function renderAnalysis(job, onSeek) {
  $("analysis").hidden = false;
  const running = job.status === "running";
  const flagged = job.results.filter((r) => r.verdict === "cheat").length;
  const status = { running: `Memeriksa detik ke-${job.start_second + job.done_seconds + 1}…`, done: "Pemeriksaan selesai", cancelled: "Dibatalkan", error: job.error ?? "Terjadi kesalahan" };
  $("analysis-status").textContent = status[job.status] ?? job.status;
  $("analysis-count").textContent = `${job.done_seconds} dari ${job.total_seconds} detik`;
  $("progress-fill").style.width = pct(job.done_seconds / job.total_seconds);

  const bySecond = new Map(job.results.map((r) => [r.second, r]));
  const strip = $("strip");
  strip.replaceChildren();
  for (let i = 0; i < job.total_seconds; i++) {
    const sec = job.start_second + i;
    const r = bySecond.get(sec);
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "cell";
    cell.dataset.state = r ? r.verdict : "pending";
    cell.setAttribute("role", "listitem");
    cell.title = r ? `${fmtClock(sec)} · ${pct(r.score)} · ${r.verdict}` : `${fmtClock(sec)} · belum diperiksa`;
    const n = document.createElement("span");
    n.textContent = String(sec);
    cell.append(n);
    if (r) cell.addEventListener("click", () => onSeek(sec));
    strip.append(cell);
  }

  const flags = $("flags");
  flags.replaceChildren();
  for (const seg of job.flagged_segments) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "flag";
    const t = document.createElement("strong");
    t.textContent = `${fmtClock(seg.start)} - ${fmtClock(seg.end)}`;
    const len = document.createElement("span");
    len.textContent = `${seg.end - seg.start} detik`;
    btn.append(t, len);
    btn.addEventListener("click", () => onSeek(seg.start));
    li.append(btn);
    flags.append(li);
  }
  if (!job.flagged_segments.length) {
    const li = document.createElement("li");
    li.className = "flags-empty";
    li.textContent = running ? "Belum ada detik yang ditandai." : "Tidak ada detik yang ditandai cheat.";
    flags.append(li);
  }
  const per = job.done_seconds ? job.elapsed_ms / 1000 / job.done_seconds : 0;
  $("analysis-meta").textContent = `${flagged} dari ${job.done_seconds} detik ditandai cheat · ${job.score_label.toLowerCase()} di atas ${pct(job.threshold)}${job.done_seconds ? ` · rata-rata ${per.toFixed(1).replace('.', ',')} dtk per detik video` : ""}`;
}

export function clearAnalysis() {
  $("analysis").hidden = true;
}

export function clearResult() {
  $("result").hidden = true;
  clearAnalysis();
}
