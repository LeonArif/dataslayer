"""Analisis seluruh video: tiap detik dipotong menjadi satu klip 30 frame, diprediksi, lalu detik yang ditandai cheat dikumpulkan.

Pekerjaan berjalan di thread latar belakang dan hasilnya bisa dibaca bertahap lewat `GET /api/analyze/{id}`, jadi halaman
dapat menampilkan progres dan detik cheat yang sudah ditemukan sebelum seluruh video selesai.
"""
from __future__ import annotations

import logging
import tempfile
import threading
import time
import uuid
from pathlib import Path

from app.schemas import AnalysisJob, AnalysisSecond, Segment
from app.services import frames as frame_service
from app.services.inference import run

log = logging.getLogger(__name__)
MAX_JOBS_KEPT = 20


def flagged_segments(results: list[AnalysisSecond]) -> list[Segment]:
    """Detik cheat yang berurutan digabung menjadi satu rentang."""
    segments: list[Segment] = []
    for r in sorted(results, key=lambda x: x.second):
        if r.verdict != "cheat":
            continue
        if segments and segments[-1].end == r.second:
            segments[-1].end = r.second + 1
        else:
            segments.append(Segment(start=r.second, end=r.second + 1))
    return segments


class Job:
    def __init__(self, filename: str, start_second: int, total: int, duration: float, threshold: float, score_label: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.filename, self.start_second, self.total, self.duration = filename, start_second, total, duration
        self.threshold, self.score_label = threshold, score_label
        self.status = "running"
        self.results: list[AnalysisSecond] = []
        self.error: str | None = None
        self.cancel = threading.Event()
        self.t0 = time.perf_counter()
        self.t_end: float | None = None

    def snapshot(self) -> AnalysisJob:
        end = self.t_end if self.t_end is not None else time.perf_counter()
        results = list(self.results)
        return AnalysisJob(
            job_id=self.id, status=self.status, filename=self.filename, start_second=self.start_second,
            total_seconds=self.total, done_seconds=len(results), duration=self.duration,
            elapsed_ms=(end - self.t0) * 1000, threshold=self.threshold, score_label=self.score_label,
            results=results, flagged_segments=flagged_segments(results), error=self.error,
        )


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job
            for old in [j for j in self._jobs.values() if j.status != "running"][:-MAX_JOBS_KEPT]:
                self._jobs.pop(old.id, None)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def running(self) -> Job | None:
        return next((j for j in self._jobs.values() if j.status == "running"), None)


def start_analysis(store: JobStore, predictor, threshold: float, data: bytes, filename: str, start: float, seconds: int, max_seconds: int) -> Job:
    """Memeriksa video lalu memulai pekerjaan latar belakang. Melempar InputError bila video tidak bisa dipakai."""
    suffix = Path(filename).suffix.lower()
    tmp = tempfile.TemporaryDirectory()
    path = Path(tmp.name) / f"video{suffix}"
    path.write_bytes(data)
    try:
        cap, fps, total_frames, duration = frame_service.open_video(path)
    except frame_service.InputError:
        tmp.cleanup()
        raise
    first = int(min(max(start, 0.0), duration - 1.0))
    available = int(duration) - first
    n = max(1, min(seconds if seconds > 0 else available, available, max_seconds))
    info = predictor.info()
    job = Job(filename, first, n, duration, threshold, info.score_label)
    store.add(job)

    def work() -> None:
        try:
            for sec in range(first, first + n):
                if job.cancel.is_set():
                    job.status = "cancelled"
                    return
                frames = frame_service.read_clip(cap, fps, total_frames, float(sec))
                pred = run(predictor, frames, threshold)
                job.results.append(AnalysisSecond(second=sec, score=pred.cheat_probability, verdict=pred.verdict, top_action=pred.top_action, ms=pred.inference_ms))
            job.status = "done"
        except Exception as e:  # noqa: BLE001 - pekerjaan latar belakang tidak boleh mematikan server
            log.exception("analisis video gagal")
            job.status, job.error = "error", "Analisis berhenti karena kesalahan di server."
            log.error("%s", e)
        finally:
            job.t_end = time.perf_counter()
            cap.release()
            tmp.cleanup()

    threading.Thread(target=work, name=f"analysis-{job.id}", daemon=True).start()
    return job
