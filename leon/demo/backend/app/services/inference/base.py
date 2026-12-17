"""Kontrak antarmuka model + pengolahan keluaran yang dipakai semua backend."""
from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from app.schemas import ACTIONS, CHEAT_ACTIONS, ActionScore, ModelInfo, Prediction


class Predictor(Protocol):
    """Backend model. Cukup mengimplementasikan tiga anggota ini untuk menambah model baru."""

    is_mock: bool

    def info(self) -> ModelInfo: ...

    def frame_log_probs(self, frames: list[np.ndarray]) -> np.ndarray:
        """30 frame RGB uint8 (360x640x3) -> log-probabilitas 8 aksi per frame, bentuk (30, 8)."""
        ...


def build_prediction(log_probs: np.ndarray, threshold: float, elapsed_ms: float, is_mock: bool) -> Prediction:
    """Log-probabilitas (30, 8) -> Prediction.

    Sama dengan notebook utama: probabilitas cheating sebuah frame = jumlah probabilitas 4 aksi cheat,
    skor klip = rata-rata 30 frame.
    """
    probs = np.exp(log_probs.astype(np.float64))
    probs /= probs.sum(1, keepdims=True)
    n_cheat = len(CHEAT_ACTIONS)
    per_frame = probs[:, :n_cheat].sum(1)
    clip_cheat = float(per_frame.mean())
    clip_actions = probs.mean(0)
    actions = [
        ActionScore(name=n, label=n.replace("_", " "), is_cheat=i < n_cheat, probability=float(clip_actions[i]))
        for i, n in enumerate(ACTIONS)
    ]
    return Prediction(
        verdict="cheat" if clip_cheat > threshold else "normal",
        cheat_probability=clip_cheat,
        threshold=threshold,
        top_action=ACTIONS[int(clip_actions.argmax())],
        actions=actions,
        frame_cheat_probability=[float(x) for x in per_frame],
        n_frames=len(log_probs),
        inference_ms=elapsed_ms,
        is_mock=is_mock,
    )


def run(predictor: Predictor, frames: list[np.ndarray], threshold: float) -> Prediction:
    if getattr(predictor, "is_blend", False):  # blend penuh memakai ambangnya sendiri (0,68) dan menghitung semua komponen
        return predictor.predict_clip(frames)
    t0 = time.perf_counter()
    log_probs = predictor.frame_log_probs(frames)
    return build_prediction(log_probs, threshold, (time.perf_counter() - t0) * 1000, predictor.is_mock)
