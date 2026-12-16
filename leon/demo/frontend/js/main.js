import * as api from "./api.js";
import { clearResult, renderModelChip, renderModelError, renderResult } from "./render.js";

const $ = (id) => document.getElementById(id);
const VIDEO_RE = /\.(mp4|mov|m4v|webm|avi|mkv)$/i;
const IMAGE_RE = /\.(jpe?g|png|webp|bmp)$/i;
const MAX_MB = window.APP_CONFIG?.maxUploadMb ?? 60;

const state = { mode: "upload", files: [], sample: null, objectUrls: [], flipTimer: null, busy: false };

/* ---------- util UI ---------- */
function showError(message) {
  const box = $("form-error");
  box.textContent = message ?? "";
  box.hidden = !message;
}

function refreshRunButton() {
  const ready = state.mode === "upload" ? state.files.length > 0 : state.sample !== null;
  $("run-btn").disabled = !ready || state.busy;
}

function stopPreview() {
  clearInterval(state.flipTimer);
  state.flipTimer = null;
  state.objectUrls.forEach((u) => URL.revokeObjectURL(u));
  state.objectUrls = [];
  const video = $("preview-video");
  video.pause();
  video.removeAttribute("src");
  video.hidden = true;
  $("preview-img").hidden = true;
  $("preview-empty").hidden = false;
}

function showVideo(file) {
  stopPreview();
  const objectUrl = URL.createObjectURL(file);
  state.objectUrls = [objectUrl];
  const video = $("preview-video");
  video.src = objectUrl;
  video.hidden = false;
  $("preview-empty").hidden = true;
  video.play().catch(() => {});
}

// Putar 30 frame sebagai flipbook 30 fps (1 detik) berulang.
function showFlipbook(urls) {
  stopPreview();
  const img = $("preview-img");
  img.hidden = false;
  $("preview-empty").hidden = true;
  let i = 0;
  img.src = urls[0];
  state.flipTimer = setInterval(() => (img.src = urls[(i = (i + 1) % urls.length)]), 1000 / 30);
}

/* ---------- tab ---------- */
function setMode(mode) {
  state.mode = mode;
  for (const name of ["upload", "sample"]) {
    const on = name === mode;
    const tab = $(`tab-${name}`);
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    $(`panel-${name}`).hidden = !on;
  }
  showError(null);
  clearResult();
  refreshRunButton();
  if (mode === "sample" && state.sample) showSamplePreview(state.sample);
  else if (mode === "upload") showUploadPreview();
}

/* ---------- unggah ---------- */
function showUploadPreview() {
  const { files } = state;
  if (!files.length) return stopPreview();
  if (files.length === 1 && VIDEO_RE.test(files[0].name)) return showVideo(files[0]);
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name));
  const urls = sorted.map((f) => URL.createObjectURL(f));
  showFlipbook(urls);
  state.objectUrls = urls; // diset setelah showFlipbook, karena showFlipbook memanggil stopPreview lebih dulu
}

function acceptFiles(fileList) {
  const files = [...fileList];
  const videos = files.filter((f) => VIDEO_RE.test(f.name));
  const images = files.filter((f) => IMAGE_RE.test(f.name));
  showError(null);
  clearResult();

  if (!(videos.length === 1 && files.length === 1) && !(images.length === files.length && images.length > 0)) {
    state.files = [];
    $("drop-title").textContent = "Seret video ke sini atau klik untuk memilih";
    $("start-field").hidden = true;
    $("dropzone").classList.remove("has-file");
    stopPreview();
    refreshRunButton();
    return showError("Pilih satu video (MP4/MOV/WebM) atau kumpulan gambar (JPG/PNG).");
  }
  const totalMb = files.reduce((s, f) => s + f.size, 0) / 1024 / 1024;
  if (totalMb > MAX_MB) {
    return showError(`Ukuran total ${totalMb.toFixed(1)} MB melebihi batas ${MAX_MB} MB.`);
  }
  state.files = files;
  const isVideo = videos.length === 1;
  $("drop-title").textContent = isVideo ? files[0].name : `${files.length} gambar dipilih`;
  $("drop-hint").textContent = `${totalMb.toFixed(1)} MB · klik untuk mengganti`;
  $("dropzone").classList.add("has-file");
  $("start-field").hidden = !isVideo;
  showUploadPreview();
  refreshRunButton();
}

function wireDropzone() {
  const zone = $("dropzone"), input = $("file-input");
  input.addEventListener("change", () => input.files.length && acceptFiles(input.files));
  for (const ev of ["dragenter", "dragover"]) zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("is-over"); });
  for (const ev of ["dragleave", "drop"]) zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("is-over"); });
  zone.addEventListener("drop", (e) => e.dataTransfer.files.length && acceptFiles(e.dataTransfer.files));
}

/* ---------- sampel ---------- */
function showSamplePreview(sample) {
  showFlipbook(Array.from({ length: sample.n_frames }, (_, i) => api.url(sample.frames_url.replace("{n}", i + 1))));
}

async function loadSamples() {
  let items = [];
  try { items = await api.getSamples(); } catch { /* ditampilkan sebagai kosong */ }
  const box = $("samples");
  $("samples-empty").hidden = items.length > 0;
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample";
    btn.setAttribute("aria-pressed", "false");
    const img = document.createElement("img");
    img.src = api.url(item.thumbnail_url);
    img.alt = "";
    img.loading = "lazy";
    const label = document.createElement("span");
    label.textContent = item.id.replace(/_/g, " ");
    btn.append(img, label);
    btn.addEventListener("click", () => {
      for (const b of box.children) b.setAttribute("aria-pressed", String(b === btn));
      state.sample = item;
      showError(null);
      clearResult();
      showSamplePreview(item);
      refreshRunButton();
    });
    box.append(btn);
  }
}

/* ---------- jalankan ---------- */
async function run() {
  if (state.busy) return;
  state.busy = true;
  const btn = $("run-btn");
  btn.dataset.busy = "true";
  btn.querySelector(".btn-label").textContent = "Memproses…";
  refreshRunButton();
  showError(null);
  clearResult();
  try {
    const result = state.mode === "sample"
      ? await api.predictSample(state.sample.id)
      : await api.predictUpload(state.files, Number($("start-input").value) || 0);
    renderResult(result);
    $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    showError(err.message);
  } finally {
    state.busy = false;
    btn.dataset.busy = "false";
    btn.querySelector(".btn-label").textContent = "Jalankan model";
    refreshRunButton();
  }
}

/* ---------- init ---------- */
function init() {
  $("tab-upload").addEventListener("click", () => setMode("upload"));
  $("tab-sample").addEventListener("click", () => setMode("sample"));
  $("run-btn").addEventListener("click", run);
  wireDropzone();
  loadSamples();
  api.getModel().then(renderModelChip).catch(renderModelError);
}

init();
