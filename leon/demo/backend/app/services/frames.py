"""Mengubah input pengguna (video atau gambar) menjadi satu klip 30 frame dalam "format test".

Format test kompetisi: 30 frame berurutan (1 detik, 30 fps), 640x360, JPEG. Model B dilatih dengan frame
yang melewati format yang sama (resize 640x360 INTER_AREA lalu JPEG kualitas 90), jadi input pengguna
diseragamkan dengan cara yang sama supaya distribusinya cocok.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLIP_LEN = 30
CLIP_FPS = 30
TEST_W, TEST_H = 640, 360
JPEG_QUALITY = 90
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class InputError(ValueError):
    """Masukan pengguna tidak bisa dipakai (pesan aman ditampilkan ke pengguna)."""


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    data: bytes


def to_test_format(bgr: np.ndarray) -> np.ndarray:
    """BGR berukuran bebas -> RGB 640x360 yang sudah melewati kompresi JPEG q90."""
    small = cv2.resize(bgr, (TEST_W, TEST_H), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:  # pragma: no cover - encoder gagal hanya pada memori habis
        raise InputError("Gagal memproses frame.")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InputError("Salah satu gambar tidak bisa dibaca.")
    return img


def frames_from_images(files: list[UploadedFile]) -> list[np.ndarray]:
    """Urutkan menurut nama file, lalu ambil tepat 30 frame (rata bila jumlahnya berbeda)."""
    files = sorted(files, key=lambda f: f.filename)
    idx = np.linspace(0, len(files) - 1, CLIP_LEN).round().astype(int) if len(files) != CLIP_LEN else range(CLIP_LEN)
    return [to_test_format(_decode_image(files[i].data)) for i in idx]


def open_video(path: Path) -> tuple[cv2.VideoCapture, float, int, float]:
    """Buka video. Mengembalikan (capture, fps, jumlah frame, durasi detik)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise InputError("Video tidak bisa dibuka. Coba format MP4 atau MOV.")
    fps = cap.get(cv2.CAP_PROP_FPS) or CLIP_FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0 or fps <= 0:
        cap.release()
        raise InputError("Durasi video tidak terbaca.")
    duration = total / fps
    if duration < 1.0:
        cap.release()
        raise InputError(f"Video terlalu pendek ({duration:.2f} detik), minimal 1 detik.")
    return cap, fps, total, duration


def read_clip(cap: cv2.VideoCapture, fps: float, total: int, start: float) -> list[np.ndarray]:
    """30 frame berurutan sepanjang 1 detik mulai dari detik `start`, diseragamkan ke format test.

    Frame dipilih menurut waktu (bukan nomor), jadi video 24/25/60 fps tetap menghasilkan 1 detik nyata.
    """
    first = int(round(start * fps))
    wanted = [min(total - 1, first + int(round(i * fps / CLIP_FPS))) for i in range(CLIP_LEN)]
    frames: list[np.ndarray] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pos = first
    for target in wanted:
        bgr = None
        while pos <= target:
            ok, img = cap.read()
            if not ok:
                break
            pos += 1
            bgr = img
        if bgr is None:
            if not frames:
                raise InputError("Frame video tidak bisa dibaca.")
            frames.append(frames[-1])
        else:
            frames.append(to_test_format(bgr))
    return frames


def frames_from_video(data: bytes, suffix: str, start: float = 0.0) -> tuple[list[np.ndarray], float]:
    """Ambil 1 detik (30 frame) mulai dari detik `start`. Mengembalikan (frame, detik mulai yang benar-benar dipakai)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"clip{suffix}"
        path.write_bytes(data)
        cap, fps, total, duration = open_video(path)
        try:
            start = float(min(max(start, 0.0), duration - 1.0))
            return read_clip(cap, fps, total, start), start
        finally:
            cap.release()


def load_clip(files: list[UploadedFile], start: float = 0.0) -> list[np.ndarray]:
    """Titik masuk: satu video, atau satu/banyak gambar -> 30 frame RGB 640x360."""
    if not files:
        raise InputError("Belum ada file yang diunggah.")
    exts = {Path(f.filename).suffix.lower() for f in files}
    if len(files) == 1 and exts <= VIDEO_EXTS:
        return frames_from_video(files[0].data, next(iter(exts)), start)[0]
    if exts <= IMAGE_EXTS:
        return frames_from_images(files)
    raise InputError("Unggah satu video (MP4/MOV/WebM) atau kumpulan gambar (JPG/PNG).")


def load_sample(folder: Path) -> list[np.ndarray]:
    """Sampel = 30 frame test kompetisi yang sudah 640x360 JPEG, jadi dibaca apa adanya.

    Tidak dikompres ulang: JPEG kedua akan menggeser peluang sekitar 0,01 dibanding jalur notebook
    (`scripts/kaggle_infer_test.py`), yang membaca frame test langsung.
    """
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(files) != CLIP_LEN:
        raise InputError("Sampel tidak lengkap.")
    frames: list[np.ndarray] = []
    for p in files:
        bgr = _decode_image(p.read_bytes())
        if bgr.shape[:2] != (TEST_H, TEST_W):
            bgr = cv2.resize(bgr, (TEST_W, TEST_H), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames
