// Klien API tipis. Semua URL dibangun dari APP_CONFIG.apiBase (kosong = origin yang sama).
const BASE = (window.APP_CONFIG?.apiBase ?? "").replace(/\/$/, "");
export const url = (path) => `${BASE}${path}`;

async function request(path, options) {
  let res;
  try {
    res = await fetch(url(path), options);
  } catch {
    throw new Error("Tidak bisa terhubung ke server. Periksa koneksi lalu coba lagi.");
  }
  if (!res.ok) {
    let detail = `Permintaan gagal (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = "Masukan tidak valid.";
    } catch { /* body bukan JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

export const getModel = () => request("/api/model");
export const getSamples = () => request("/api/samples");
export const predictSample = (id) => request(`/api/predict/sample/${encodeURIComponent(id)}`, { method: "POST" });

export function predictUpload(files, start) {
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  form.append("start", String(start));
  return request("/api/predict", { method: "POST", body: form });
}

export function analyzeVideo(file, start, seconds) {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("start", String(start));
  form.append("seconds", String(seconds));
  return request("/api/analyze", { method: "POST", body: form });
}
export const getAnalysis = (id) => request(`/api/analyze/${encodeURIComponent(id)}`);
export const cancelAnalysis = (id) => request(`/api/analyze/${encodeURIComponent(id)}/cancel`, { method: "POST" });
