"""Backend simulasi: tidak memakai model apa pun.

Dipakai agar UI dan deploy bisa dicoba tanpa bobot / GPU. Hasilnya ditandai `is_mock=True` dan UI
menampilkan lencana "simulasi", jadi tidak bisa tertukar dengan prediksi model asli. Keluaran deterministik
untuk input yang sama (di-seed dari isi frame).
"""
from __future__ import annotations

import hashlib

import numpy as np

from app.config import Settings
from app.schemas import ACTIONS, ModelInfo


class MockPredictor:
    is_mock = True

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def info(self) -> ModelInfo:
        s = self._settings
        return ModelInfo(
            name="Simulasi (tanpa model)",
            backend="mock",
            is_mock=True,
            device="cpu",
            threshold=s.decision_threshold,
            input_size=[s.img_h, s.img_w],
            frames_per_clip=30,
            actions=ACTIONS,
            note="Bobot model tidak dimuat, hasil ini acak dan hanya untuk mencoba tampilan.",
        )

    def frame_log_probs(self, frames: list[np.ndarray]) -> np.ndarray:
        digest = hashlib.sha256(b"".join(f[::40, ::40].tobytes() for f in frames)).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        base = rng.normal(0, 1.2, len(ACTIONS))
        drift = np.cumsum(rng.normal(0, 0.15, (len(frames), len(ACTIONS))), axis=0)
        logits = base + drift
        logits -= logits.max(1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(1, keepdims=True))
