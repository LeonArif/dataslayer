"""Memilih backend model sesuai konfigurasi."""
from __future__ import annotations

import logging

from app.config import Settings
from app.services.inference.base import Predictor
from app.services.inference.mock import MockPredictor

log = logging.getLogger(__name__)


def build_predictor(settings: Settings) -> Predictor:
    if settings.model_backend == "mock":
        return MockPredictor(settings)

    if settings.model_backend == "blend":
        from app.services.inference.blend import BlendPredictor  # impor lambat: butuh torch, timm, transformers, sklearn

        return BlendPredictor(settings)

    have_weights = settings.weights_path.exists() and settings.head_path.exists()
    if not have_weights:
        msg = f"Bobot tidak ditemukan: {settings.weights_path} dan {settings.head_path}"
        if settings.model_backend == "dinov3":
            raise FileNotFoundError(msg)
        log.warning("%s -> memakai backend simulasi (mock). Letakkan bobot di MODEL_DIR untuk model asli.", msg)
        return MockPredictor(settings)

    from app.services.inference.dinov3 import DinoV3Predictor  # impor lambat: butuh torch + timm

    return DinoV3Predictor(settings)
