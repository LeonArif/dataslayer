// Penghitung waktu (stopwatch) yang berjalan selama model bekerja dan tetap tampil sesudah selesai.
const $ = (id) => document.getElementById(id);

export const fmtTimer = (ms) => {
  const t = Math.max(0, ms) / 1000;
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
};

let handle = null;
let t0 = 0;

export function startTimer(label) {
  stopTimer();
  $("timer").hidden = false;
  $("timer").dataset.state = "running";
  $("timer-label").textContent = label;
  t0 = performance.now();
  $("timer-value").textContent = fmtTimer(0);
  handle = setInterval(() => ($("timer-value").textContent = fmtTimer(performance.now() - t0)), 100);
}

// ms opsional: waktu dari server (dipakai untuk analisis video agar angkanya sama dengan yang dihitung server).
export function finishTimer(label, ms) {
  const elapsed = ms ?? performance.now() - t0;
  stopTimer();
  $("timer").dataset.state = "done";
  $("timer-label").textContent = label;
  $("timer-value").textContent = fmtTimer(elapsed);
  return elapsed;
}

export function stopTimer() {
  clearInterval(handle);
  handle = null;
}

export function hideTimer() {
  stopTimer();
  $("timer").hidden = true;
}
