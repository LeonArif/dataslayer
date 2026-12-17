"""Ekstraktor fitur untuk blend penuh: pose, optical flow (v2 sampai v6), LeVJEPA, dan DINOv3 (beku dan fine-tune).

Setiap fungsi mengulang persis skrip ekstraksi yang dipakai untuk membuat fitur train dan test
(`leon/scripts/extract_pose_all.py`, `extract_flow2.py` sampai `extract_flow6.py`, `extract_levjepa.py`,
`extract_dino30.py`) dan notebook final, tetapi untuk satu klip: 30 frame RGB uint8 berukuran 360x640.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

CLIP_LEN = 30
TEST_H, TEST_W = 360, 640
CONF = 0.3
VENDOR = Path(__file__).resolve().parents[3] / "vendor" / "searaft"


# ---------------------------------------------------------------------------------------------------------------------
# pose: RT-DETR (box orang) + ViTPose (17 keypoint)
# ---------------------------------------------------------------------------------------------------------------------
class PoseExtractor:
    DET_NAME = "PekingU/rtdetr_r50vd_coco_o365"
    POSE_NAME = "usyd-community/vitpose-base-simple"

    def __init__(self, device: str) -> None:
        from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation

        self.device = device
        self.dp = AutoProcessor.from_pretrained(self.DET_NAME)
        self.dm = RTDetrForObjectDetection.from_pretrained(self.DET_NAME).to(device).eval()
        self.pp = AutoProcessor.from_pretrained(self.POSE_NAME)
        self.pm = VitPoseForPoseEstimation.from_pretrained(self.POSE_NAME).to(device).eval()

    @torch.no_grad()
    def _detect(self, img: np.ndarray) -> np.ndarray:
        """Box orang terbesar x skor, format xywh. Cadangan: seluruh frame."""
        inp = self.dp(images=[img], return_tensors="pt").to(self.device)
        res = self.dp.post_process_object_detection(self.dm(**inp), target_sizes=[(TEST_H, TEST_W)], threshold=0.3)[0]
        m = res["labels"] == 0
        if m.sum() == 0:
            return np.array([0, 0, TEST_W, TEST_H], np.float32)
        b, s = res["boxes"][m].cpu().numpy(), res["scores"][m].cpu().numpy()
        k = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * s))
        x0, y0, x1, y1 = b[k]
        return np.array([x0, y0, x1 - x0, y1 - y0], np.float32)

    @torch.no_grad()
    def __call__(self, frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """30 frame -> keypoint (30, 17, 3) dan box (4,). Box dari frame tengah, pose dihitung pada semua frame."""
        box = self._detect(frames[CLIP_LEN // 2])
        boxes = [[box]] * len(frames)
        inp = self.pp(list(frames), boxes=boxes, return_tensors="pt").to(self.device)
        res = self.pp.post_process_pose_estimation(self.pm(**inp), boxes=boxes)
        kp = np.stack([np.concatenate([r[0]["keypoints"].cpu().numpy(), r[0]["scores"].cpu().numpy()[:, None]], 1) for r in res])
        return kp.astype(np.float32), box


# ---------------------------------------------------------------------------------------------------------------------
# optical flow
# ---------------------------------------------------------------------------------------------------------------------
def _fill_keypoints(kp: np.ndarray) -> np.ndarray:
    """Titik dengan keyakinan < 0.3 diganti median titik itu sepanjang klip."""
    k = np.array(kp, np.float32)
    med = np.nanmedian(np.where(k[..., 2:3] >= CONF, k[..., :2], np.nan), axis=0)
    return np.where(k[..., 2:3] >= CONF, k[..., :2], np.where(np.isnan(med), 0, med)[None])


class FlowExtractor:
    """Lima versi flow. Model RAFT-small (v2, v3), RAFT-large (v4, v5), dan SEA-RAFT (v6)."""

    def __init__(self, device: str) -> None:
        from torchvision.models.optical_flow import Raft_Large_Weights, Raft_Small_Weights, raft_large, raft_small

        self.device = device
        self.small = raft_small(weights=Raft_Small_Weights.C_T_V2).to(device).eval()
        self.large = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()
        self.sea = self._load_searaft()
        s = 256
        self._yy, self._xx = torch.meshgrid(torch.arange(s, device=device).float(), torch.arange(s, device=device).float(), indexing="ij")

    def _load_searaft(self):
        sys.path.insert(0, str(VENDOR / "core"))
        from raft import RAFT  # kode SEA-RAFT (princeton-vl, BSD-3) di backend/vendor/searaft

        args = argparse.Namespace(**json.load(open(VENDOR / "config" / "eval" / "spring-M.json")))
        return RAFT.from_pretrained("MemorySlices/Tartan-C-T-TSKH-spring540x960-M", args=args).to(self.device).eval()

    @torch.inference_mode()
    def v2(self, frames: list[np.ndarray], kp: np.ndarray, box: np.ndarray) -> np.ndarray:
        """RAFT-small pada crop orang 256x256, 27 sinyal per frame."""
        s, pad, dev = 256, 0.15, self.device
        x, y, w, h = [float(v) for v in box]
        cx, cy = x + w / 2, y + h / 2
        w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
        x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        x1, y1 = int(min(TEST_W, cx + w / 2)), int(min(TEST_H, cy + h / 2))
        if x1 - x0 < 16 or y1 - y0 < 16:
            x0, y0, x1, y1 = 0, 0, TEST_W, TEST_H
        sx, sy = s / (x1 - x0), s / (y1 - y0)
        crops = np.stack([cv2.resize(f[y0:y1, x0:x1], (s, s), interpolation=cv2.INTER_AREA) for f in frames])
        t = torch.from_numpy(crops).to(dev).permute(0, 3, 1, 2).float() / 255 * 2 - 1
        fl = self.small(t[:-1].contiguous(), t[1:].contiguous())[-1]
        xy = _fill_keypoints(kp)
        xy = (xy - np.array([x0, y0], np.float32)) * np.array([sx, sy], np.float32)
        xy_t = torch.from_numpy(xy[:29]).to(dev)
        ctr = torch.stack([xy_t[:, :5].mean(1), xy_t[:, 9], xy_t[:, 10], xy_t[:, 5], xy_t[:, 6], xy_t[:, 7], xy_t[:, 8], xy_t[:, [5, 6, 11, 12]].mean(1)], 1)
        rad = torch.full((29, 8), 12.0, device=dev)
        rad[:, 0] = torch.clamp(0.8 * torch.linalg.norm(xy_t[:, 3] - xy_t[:, 4], dim=-1), min=10.0)
        rad[:, 3:5], rad[:, 5:7], rad[:, 7] = 16.0, 14.0, 28.0
        m = (((self._xx[None, None] - ctr[..., 0, None, None]) ** 2 + (self._yy[None, None] - ctr[..., 1, None, None]) ** 2) <= rad[..., None, None] ** 2).float()
        cnt = m.sum((2, 3)).clamp(min=1)
        reg = torch.einsum("tkhw,tchw->tkc", m, fl) / cnt[..., None]
        reg = torch.cat([reg, fl.mean((2, 3))[:, None]], 1)
        reg = reg[:, [0, 1, 2, 8, 3, 4, 5, 6, 7]]
        ch = torch.cat([reg, torch.linalg.norm(reg, dim=-1, keepdim=True)], -1).reshape(29, -1).cpu().numpy()
        return np.concatenate([ch, ch[-1:]]).astype(np.float32)

    @torch.inference_mode()
    def _detail(self, frames, kp, call, side_max, hand, res, step, norm01) -> np.ndarray:
        """Flow pada crop kepala dan kedua pergelangan: grid 3x3 rata-rata (dx, dy) + rata-rata dan sebaran besar gerak, 60 sinyal per frame."""
        from torchvision.ops import roi_align

        dev = self.device
        arr = torch.from_numpy(np.stack(frames)).to(dev).permute(0, 3, 1, 2).float()
        X = arr / 255 * 2 - 1 if norm01 else arr
        xy = _fill_keypoints(kp)
        ear = float(np.median(np.linalg.norm(xy[:, 3] - xy[:, 4], axis=-1)))
        side_h = float(np.clip(3.0 * ear, 48, side_max))
        n = CLIP_LEN - step
        regions = [(xy[:n, :5].mean(1), side_h), (xy[:n, 9], hand), (xy[:n, 10], hand)]
        feats = []
        for c, side in regions:
            bx = torch.from_numpy(np.concatenate([np.arange(n)[:, None], c - side / 2, c + side / 2], 1).astype(np.float32)).to(dev)
            a_ = roi_align(X[:-step], bx, (res, res), 1.0, 2, True)
            b_ = roi_align(X[step:], bx, (res, res), 1.0, 2, True)
            fl = call(a_.contiguous(), b_.contiguous()) * (side / res)
            mag = torch.linalg.norm(fl, dim=1)
            feats.append(torch.cat([torch.nn.functional.adaptive_avg_pool2d(fl, 3).reshape(n, 18), mag.mean((1, 2))[:, None], mag.std((1, 2))[:, None]], 1))
        out = torch.cat(feats, 1).cpu().numpy().astype(np.float32)
        return np.concatenate([out] + [out[-1:]] * step)

    def v3(self, frames, kp):
        return self._detail(frames, kp, lambda a, b: self.small(a, b)[-1], 160, 96.0, 128, 1, True)

    def v4(self, frames, kp):
        return self._detail(frames, kp, lambda a, b: self.large(a, b, num_flow_updates=8)[-1], 192, 128.0, 160, 1, True)

    def v5(self, frames, kp):
        return self._detail(frames, kp, lambda a, b: self.large(a, b, num_flow_updates=8)[-1], 192, 128.0, 160, 2, True)

    def v6(self, frames, kp):
        return self._detail(frames, kp, lambda a, b: self.sea(a, b, iters=4, test_mode=True)["flow"][-1], 192, 128.0, 224, 1, False)

    def all_versions(self, frames, kp, box) -> dict[str, np.ndarray]:
        """v2 = 27 sinyal. v3 sampai v6 = 12 sinyal pertama v2 (kepala, dua pergelangan, seluruh crop orang) + 60 sinyal crop detail = 72."""
        v2 = self.v2(frames, kp, box)
        person = v2[:, :12]
        detail = {"v3": self.v3, "v4": self.v4, "v5": self.v5, "v6": self.v6}
        return {"v2": v2, **{v: np.concatenate([person, fn(frames, kp)], 1) for v, fn in detail.items()}}


# ---------------------------------------------------------------------------------------------------------------------
# LeVJEPA (model video beku): 30 vektor rata-rata patch per frame + 2 token CLS
# ---------------------------------------------------------------------------------------------------------------------
class LeVJEPAExtractor:
    NAME = "galilai-group/LeVJEPA-1.5-Large"

    def __init__(self, device: str) -> None:
        from transformers import AutoModel

        self.device = device
        self.model = AutoModel.from_pretrained(self.NAME, trust_remote_code=True).half().to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1) * 255
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1) * 255

    @torch.inference_mode()
    def __call__(self, frames: list[np.ndarray]) -> np.ndarray:
        clip = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in frames])[None]
        x = torch.from_numpy(clip).to(self.device).permute(0, 4, 1, 2, 3).float()
        x = ((x - self.mean) / self.std).half()
        halves = torch.cat([x[:, :, 0::2], x[:, :, 1::2]])
        h = self.model(pixel_values=halves).last_hidden_state
        pm = h[:, 1:].view(2, 15, 196, -1).float().mean(2)
        cls = h[:, 0].float()
        fr = torch.zeros(1, 30, pm.shape[-1], device=self.device)
        fr[:, 0::2], fr[:, 1::2] = pm[:1], pm[1:]
        out = torch.cat([fr, cls[:1, None], cls[1:, None]], 1)
        return out[0].cpu().numpy().astype(np.float16).astype(np.float32)  # fitur train disimpan fp16


# ---------------------------------------------------------------------------------------------------------------------
# DINOv3 ViT-H+: fitur beku per frame dan dua model fine-tune (12 dan 20 blok teratas)
# ---------------------------------------------------------------------------------------------------------------------
class DinoV3Extractor:
    """Satu salinan bobot DINOv3 dipakai tiga kali (fitur beku, K=12, K=20).

    Hanya blok bawah bf16 (dipakai K=12 dan K=20) dan bagian kecil di depan blok yang tinggal di GPU. Bobot lain tinggal di RAM
    dan dipindah ke GPU satu blok per giliran, supaya muat di GPU 8 GB walau ada program lain yang memakai GPU.
    """

    MODEL = "vit_huge_plus_patch16_dinov3.lvd1689m"
    IMG_HW = (224, 400)
    ACTIONS_N = 8

    def __init__(self, device: str, model_dir: Path, tags: dict[int, str]) -> None:
        import timm

        self.device = device
        base = timm.create_model(self.MODEL, pretrained=True, num_classes=0, img_size=self.IMG_HW).eval()
        self.n_blocks, self.n_prefix = len(base.blocks), base.num_prefix_tokens
        self.mean = torch.tensor(base.pretrained_cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(base.pretrained_cfg["std"], device=device).view(1, 3, 1, 1)
        self.fp32_blocks = base.blocks  # bobot asli fp32, tinggal di RAM
        self.k_max = max(tags)
        lower_n = self.n_blocks - min(tags)  # blok bawah terpanjang yang pernah beku
        self.lower = copy.deepcopy(self.fp32_blocks[:lower_n]).to(device=device, dtype=torch.bfloat16)  # tinggal di GPU
        base.blocks = torch.nn.ModuleList()  # sisanya (patch_embed, rope, norm) kecil
        self.base = base.to(device)
        self.top: dict[int, tuple[torch.nn.ModuleList, torch.nn.Module, list[torch.Tensor]]] = {}
        for k, tag in tags.items():
            w = torch.load(model_dir / f"{tag}_weights.pt", weights_only=True, map_location="cpu")
            if w["K"] != k:
                raise ValueError(f"{tag}: K={w['K']}, diharapkan {k}")
            nf = self.n_blocks - k
            blocks = copy.deepcopy(self.fp32_blocks[nf:])
            for i, b in enumerate(blocks):
                b.load_state_dict({n: t.float() for n, t in w["blocks"][nf + i].items()})
            norm = copy.deepcopy(base.norm).cpu()
            norm.load_state_dict({n: t.float() for n, t in w["norm"].items()})
            h = torch.load(model_dir / f"{tag}_head.pt", weights_only=True, map_location="cpu")
            head = [h[n].float().to(device) for n in ("0.running_mean", "0.running_var", "2.weight", "2.bias")]
            self.top[k] = (blocks, norm, head)

    def _prepare(self, frames: list[np.ndarray]) -> torch.Tensor:
        hw = (self.IMG_HW[1], self.IMG_HW[0])
        x = np.stack([cv2.resize(f, hw, interpolation=cv2.INTER_AREA) for f in frames])
        x = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float().div(255)
        return (x - self.mean) / self.std

    def _run_streamed(self, blocks, t, rope):
        """Menjalankan blok fp32 yang tinggal di RAM: tiap blok dipindah ke GPU, dipakai, lalu dikembalikan."""
        for b in blocks:
            b.to(self.device)
            try:
                t = b(t, rope=rope)
            finally:
                b.to("cpu")
        return t

    def _stem(self, x):
        t = self.base.patch_embed(x)
        t, rope = self.base._pos_embed(t)
        return self.base.norm_pre(t), rope

    @torch.inference_mode()
    def frozen_features(self, frames: list[np.ndarray]) -> np.ndarray:
        """CLS + rata-rata patch (2560 angka) per frame dari DINOv3 beku, seperti `extract_dino30.py`."""
        x = self._prepare(frames)
        with torch.autocast(self.device, dtype=torch.bfloat16):
            t, rope = self._stem(x)
            t = self._run_streamed(self.fp32_blocks, t, rope)
            t = self.base.norm(t)
            feat = torch.cat([t[:, 0], t[:, self.n_prefix:].mean(1)], 1).float()
        return feat.cpu().numpy().astype(np.float16).astype(np.float32)  # fitur train disimpan fp16

    @torch.inference_mode()
    def finetuned_log_probs(self, frames: list[np.ndarray], k: int) -> np.ndarray:
        """Log-probabilitas 8 aksi per frame dari model fine-tune dengan k blok teratas, seperti `load_finetuned`."""
        blocks, norm, (mean, var, w, b) = self.top[k]
        nf = self.n_blocks - k
        x = self._prepare(frames)
        norm.to(self.device)
        try:
            with torch.autocast(self.device, dtype=torch.bfloat16):
                t, rope = self._stem(x)
                for blk in self.lower[:nf]:
                    t = blk(t.to(torch.bfloat16), rope=rope)
                t = self._run_streamed(blocks, t, rope)
                t = norm(t)
                feat = torch.cat([t[:, 0], t[:, self.n_prefix:].mean(1)], 1).float()
        finally:
            norm.to("cpu")
        return torch.log_softmax(((feat - mean) / torch.sqrt(var + 1e-5)) @ w.T + b, 1).cpu().numpy()
