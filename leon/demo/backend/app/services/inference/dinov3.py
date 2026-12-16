"""Model B tim: DINOv3 ViT-H+ dengan blok teratas di-fine-tune + kepala 8 aksi.

Mengulang persis jalur `leon/scripts/kaggle_infer_test.py`:
  - (32 - K) blok pertama beku, dijalankan dalam bfloat16
  - K blok teratas + norm dimuat dari `<tag>_weights.pt` (varian EMA), dijalankan fp32 di bawah autocast bf16
  - fitur frame = [CLS ; rata-rata patch token] (2560 dim) -> BatchNorm1d -> Linear(2560, 8) -> log_softmax
File bobot berasal dari notebook Kaggle (`kaggle_finetune_15fps_aug_full*.ipynb`).
"""
from __future__ import annotations

import logging
import threading

import cv2
import numpy as np

from app.config import Settings
from app.schemas import ACTIONS, ModelInfo

log = logging.getLogger(__name__)
CHUNK = 15  # frame per forward pass; 30 frame = 2 chunk, aman untuk VRAM 8 GB


class DinoV3Predictor:
    is_mock = False

    def __init__(self, settings: Settings) -> None:
        import torch  # impor di dalam supaya mode mock tidak perlu torch/timm
        import timm

        self._torch = torch
        self._s = settings
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if settings.device == "auto" else settings.device
        self._lock = threading.Lock()
        hw = (settings.img_h, settings.img_w)

        log.info("memuat %s (pretrained=%s) di %s", settings.timm_model, settings.timm_pretrained, self.device)
        base = timm.create_model(settings.timm_model, pretrained=settings.timm_pretrained, num_classes=0, img_size=hw)
        base = base.to(self.device).eval()
        k, n_frozen = settings.model_k, len(base.blocks) - settings.model_k
        self._n_prefix, self._n_frozen = base.num_prefix_tokens, n_frozen
        self._mean = torch.tensor(base.pretrained_cfg["mean"], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(base.pretrained_cfg["std"], device=self.device).view(1, 3, 1, 1)
        for b in base.blocks[:n_frozen]:
            b.to(torch.bfloat16)

        weights = torch.load(settings.weights_path, weights_only=True, map_location="cpu")
        if weights["K"] != k or len(weights["blocks"]) != k:
            raise ValueError(f"Bobot berisi {len(weights['blocks'])} blok (K={weights['K']}), konfigurasi MODEL_K={k}")
        for i, blk in enumerate(base.blocks[n_frozen:]):
            blk.load_state_dict({n: t.float() for n, t in weights["blocks"][n_frozen + i].items()})
        base.norm.load_state_dict({n: t.float() for n, t in weights["norm"].items()})

        head = torch.load(settings.head_path, weights_only=True, map_location="cpu")
        self._head = [head[n].float().to(self.device) for n in ("0.running_mean", "0.running_var", "2.weight", "2.bias")]
        self._base = base

    def info(self) -> ModelInfo:
        s = self._s
        return ModelInfo(
            name=f"DINOv3 ViT-H+ fine-tune (model B, {s.model_k} blok teratas)",
            backend="dinov3",
            is_mock=False,
            device=self.device,
            threshold=s.decision_threshold,
            input_size=[s.img_h, s.img_w],
            frames_per_clip=30,
            actions=ACTIONS,
            note="Satu anggota dari blend submission. Blend penuh (LeVJEPA, pose, optical flow) tidak dijalankan di demo.",
        )

    def _forward(self, x):
        torch, base = self._torch, self._base
        amp = torch.autocast(self.device, dtype=torch.bfloat16)
        with amp:
            t = base.patch_embed((x - self._mean) / self._std)
            t, rope = base._pos_embed(t)
            t = base.norm_pre(t)
            for i, blk in enumerate(base.blocks):
                t = blk(t.to(torch.bfloat16) if i < self._n_frozen else t, rope=rope)
            t = base.norm(t)
            feat = torch.cat([t[:, 0], t[:, self._n_prefix:].mean(1)], 1).float()
        mean, var, w, b = self._head
        return torch.log_softmax(((feat - mean) / torch.sqrt(var + 1e-5)) @ w.T + b, 1)

    def frame_log_probs(self, frames: list[np.ndarray]) -> np.ndarray:
        torch = self._torch
        hw = (self._s.img_w, self._s.img_h)
        resized = np.stack([cv2.resize(f, hw, interpolation=cv2.INTER_AREA) for f in frames])
        out = []
        with self._lock, torch.inference_mode():
            for i in range(0, len(resized), CHUNK):
                x = torch.from_numpy(resized[i : i + CHUNK]).to(self.device).permute(0, 3, 1, 2).float().div(255)
                out.append(self._forward(x).cpu().numpy())
        return np.concatenate(out)
