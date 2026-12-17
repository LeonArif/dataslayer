"""Blend penuh tim: gabungan 18 model yang menghasilkan submission 0,9076.

Alurnya sama dengan notebook final:
  1. pose (RT-DETR + ViTPose), optical flow v2 sampai v6, fitur LeVJEPA, fitur DINOv3 beku, dan dua model DINOv3 fine-tune
  2. Logistic Regression (LeVJEPA + pose), 15 model urutan frame (BiGRU, Transformer, Transformer 8 aksi, masing-masing 5 versi flow)
  3. setiap skor diubah ke rank terhadap prediksi held-out train model itu, lalu dirata-rata dengan bobot (total 8)
  4. skor gabungan di atas ambang 0,68 berarti cheat
"""
from __future__ import annotations

# Catatan keamanan: file .pkl (prep.pkl dan lr_levjepa_pose.pkl) dibuat oleh notebook final tim sendiri dan diletakkan di MODEL_DIR.
# Jangan memuat file pickle dari sumber yang tidak dipercaya.
import logging
import pickle
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.config import Settings
from app.schemas import ACTIONS, CHEAT_ACTIONS, ActionScore, ComponentScore, ModelInfo, Prediction
from app.services.inference.blend_extractors import DinoV3Extractor, FlowExtractor, LeVJEPAExtractor, PoseExtractor

log = logging.getLogger(__name__)
CLIP_LEN = 30
FLOW_NUM = {"v2": 2, "v3": 3, "v4": 4, "v5": 5, "v6": 6}

# indeks keypoint COCO yang dipakai notebook (NOSE ... RWR)
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR = range(11)


# ---------------------------------------------------------------------------------------------------------------------
# sinyal pose (sama dengan notebook final)
# ---------------------------------------------------------------------------------------------------------------------
def pose_series(kp: np.ndarray, box: np.ndarray) -> pd.DataFrame:
    box = np.repeat(box[None], len(kp), 0)
    h = box[:, 3:4] + 1e-6
    x, y_, s = (kp[..., 0] - box[:, 0:1]) / h, (kp[..., 1] - box[:, 1:2]) / h, kp[..., 2]
    msx, msy = (x[:, LSH] + x[:, RSH]) / 2, (y_[:, LSH] + y_[:, RSH]) / 2
    sh_w = np.abs(x[:, LSH] - x[:, RSH]) + 1e-3
    d_l = np.hypot(x[:, LWR] - x[:, NOSE], y_[:, LWR] - y_[:, NOSE])
    d_r = np.hypot(x[:, RWR] - x[:, NOSE], y_[:, RWR] - y_[:, NOSE])
    return pd.DataFrame({
        "head_yaw": (x[:, NOSE] - (x[:, LEAR] + x[:, REAR]) / 2) / sh_w,
        "head_down": y_[:, NOSE] - msy,
        "eye_yaw": (x[:, NOSE] - (x[:, LEYE] + x[:, REYE]) / 2) / sh_w,
        "ear_vis": s[:, LEAR] - s[:, REAR],
        "wrist_gap": np.hypot(x[:, LWR] - x[:, RWR], y_[:, LWR] - y_[:, RWR]),
        "hand_face": np.minimum(d_l, d_r),
        "lwr_dx": x[:, LWR] - msx, "lwr_dy": y_[:, LWR] - msy,
        "rwr_dx": x[:, RWR] - msx, "rwr_dy": y_[:, RWR] - msy,
        "lel_dy": y_[:, LEL] - msy, "rel_dy": y_[:, REL] - msy,
        "wrist_score": np.minimum(s[:, LWR], s[:, RWR]),
        "lean_x": msx, "lean_y": msy, "sh_tilt": y_[:, LSH] - y_[:, RSH], "sh_w": sh_w,
        "head_speed": np.r_[0, np.hypot(np.diff(x[:, NOSE]), np.diff(y_[:, NOSE]))],
        "hand_speed": np.r_[0, (np.hypot(np.diff(x[:, LWR]), np.diff(y_[:, LWR])) + np.hypot(np.diff(x[:, RWR]), np.diff(y_[:, RWR]))) / 2],
    })


def pose_signals(kp, box) -> np.ndarray:
    return np.nan_to_num(pose_series(kp, box).values.astype(np.float32))


def pose_vector(kp, box) -> np.ndarray:
    s = pose_series(kp, box)
    return np.nan_to_num(np.concatenate([s.mean(), s.std(), s.diff().abs().mean()]))


def lev_vector(a: np.ndarray) -> np.ndarray:
    f = a[:30].astype(np.float32)
    return np.concatenate([f.mean(0), a[30:].astype(np.float32).mean(0), f.std(0), np.abs(np.diff(f, axis=0)).mean(0)])


# ---------------------------------------------------------------------------------------------------------------------
# model urutan frame (sama dengan notebook final)
# ---------------------------------------------------------------------------------------------------------------------
class GRUNet(nn.Module):
    def __init__(self, d, n_out=1, h=96):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, h), nn.GELU())
        self.rnn = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * h, n_out))
        self.n_out = n_out

    def forward(self, x):
        o, _ = self.rnn(self.inp(x))
        o = self.out(torch.cat([o.mean(1), o.max(1).values], 1))
        return o.squeeze(1) if self.n_out == 1 else o


class TfNet(nn.Module):
    def __init__(self, d, n_out=1, h=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, h))
        self.pos = nn.Parameter(torch.zeros(1, CLIP_LEN, h))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, 0.2, batch_first=True, norm_first=True), 2)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * h, n_out))
        self.n_out = n_out

    def forward(self, x):
        o = self.enc(self.inp(x) + self.pos)
        o = self.out(torch.cat([o.mean(1), o.max(1).values], 1))
        return o.squeeze(1) if self.n_out == 1 else o


def to_prob(model, x):
    out = model(x)
    return torch.sigmoid(out) if model.n_out == 1 else torch.softmax(out, 1)[:, :4].sum(1)


def make_sequence(prep: dict, frames: np.ndarray, pose: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Satu klip -> (1, 30, d): frame diringkas PCA 128 angka, dikurangi rata-rata klip, digabung pose dan flow yang distandarkan."""
    s = prep["pca"].transform(prep["sc"].transform(frames)).astype(np.float32)[None]
    s = s / prep["spread"]
    p = np.clip((pose[None] - prep["pose_mean"]) / prep["pose_std"], -5, 5)
    p = np.concatenate([p, np.clip((flow[None] - prep["flow_mean"]) / prep["flow_std"], -5, 5)], 2).astype(np.float32)
    s = s - s.mean(1, keepdims=True)
    return np.concatenate([s, p], 2).astype(np.float32)


class SequenceMember:
    """15 jaringan (5 fold x 3 seed) untuk satu model urutan frame. Skornya adalah rata-rata 15 prediksi."""

    def __init__(self, directory: Path, net, n_out: int) -> None:
        self.prep = pickle.load(open(directory / "prep.pkl", "rb"))
        states = torch.load(directory / "state_dicts.pt", weights_only=True, map_location="cpu")
        self.nets = []
        for st in states:
            m = net(self.prep["nin"], n_out)
            m.load_state_dict(st)
            self.nets.append(m.eval())

    @torch.inference_mode()
    def predict(self, frames: np.ndarray, pose: np.ndarray, flow: np.ndarray) -> float:
        x = torch.from_numpy(make_sequence(self.prep, frames, pose, flow))
        return float(np.mean([to_prob(m, x).numpy()[0] for m in self.nets]))


# ---------------------------------------------------------------------------------------------------------------------
# predictor blend
# ---------------------------------------------------------------------------------------------------------------------
class BlendPredictor:
    is_mock = False
    is_blend = True

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        if not torch.cuda.is_available():
            raise RuntimeError("Blend penuh membutuhkan GPU (CUDA).")
        self.device = "cuda"
        self._lock = threading.Lock()
        d = settings.model_dir / "blend"
        ref = np.load(d / "blend_ref.npz", allow_pickle=False)
        self.names: list[str] = [str(n) for n in ref["names"]]
        self.weights = np.asarray(ref["weights"], dtype=np.float64)
        self.threshold = float(ref["threshold"])
        self.refs = [np.sort(ref[f"ref_{i}"]) for i in range(len(self.names))]
        self.lr = pickle.load(open(d / "lr_levjepa_pose.pkl", "rb"))

        log.info("memuat ekstraktor: pose, flow, LeVJEPA, DINOv3")
        self.pose = PoseExtractor(self.device)
        self.flow = FlowExtractor(self.device)
        self.lev = LeVJEPAExtractor(self.device)
        self.dino = DinoV3Extractor(self.device, settings.model_dir, {12: "k12_15fps_aug_full", 20: "k20_15fps_aug_full"})

        log.info("memuat 15 model urutan frame")
        self.seq: dict[str, SequenceMember] = {}
        for name in self.names:
            slot, _, version = name.rpartition(" + flow ")
            if not slot:
                continue
            n = FLOW_NUM[version]
            if slot == "BiGRU DINOv3":
                self.seq[name] = SequenceMember(d / "seq" / f"F{n}L3_gru_dyn", GRUNet, 1)
            elif slot == "Transformer DINOv3":
                self.seq[name] = SequenceMember(d / "seq" / f"F{n}L3_transformer_dyn", TfNet, 1)
            elif slot == "Transformer LeVJEPA 8 aksi":
                self.seq[name] = SequenceMember(d / "seq" / f"F{n}L58_old_lev_transformer", TfNet, 8)
            else:
                raise ValueError(f"komponen tidak dikenal: {name}")

    def info(self) -> ModelInfo:
        return ModelInfo(
            name="HONEST (gabungan 18 model)",
            backend="blend",
            is_mock=False,
            device=self.device,
            threshold=self.threshold,
            input_size=[224, 400],
            frames_per_clip=CLIP_LEN,
            actions=ACTIONS,
            score_label="Skor gabungan",
            note="Gabungan DINOv3 fine-tune, LeVJEPA, pose, dan optical flow, sama dengan submission.",
        )

    def rank(self, i: int, p: float) -> float:
        return float(np.searchsorted(self.refs[i], p) / len(self.refs[i]))

    def features(self, frames: list[np.ndarray]) -> dict:
        """Semua fitur dan skor mentah satu klip (dipakai juga oleh skrip verifikasi)."""
        kp, box = self.pose(frames)
        flows = self.flow.all_versions(frames, kp, box)
        lev = self.lev(frames)
        dino = self.dino.frozen_features(frames)
        lp12 = self.dino.finetuned_log_probs(frames, 12)
        lp20 = self.dino.finetuned_log_probs(frames, 20)
        return {"kp": kp, "box": box, "flows": flows, "lev": lev, "dino": dino, "lp12": lp12, "lp20": lp20}

    def raw_scores(self, f: dict) -> dict[str, float]:
        pose_seq = pose_signals(f["kp"], f["box"])
        lr_x = np.concatenate([lev_vector(f["lev"]), pose_vector(f["kp"], f["box"])])[None]
        cheat = lambda lp: float(np.exp(lp[..., :4]).sum(-1).mean())
        out = {
            "DINOv3 + fine-tuned head 12 blok": cheat(f["lp12"]),
            "DINOv3 + fine-tuned head 20 blok": cheat(f["lp20"]),
            "LeVJEPA + pose LR": float(self.lr.predict_proba(lr_x)[0, 1]),
        }
        for name, member in self.seq.items():
            slot, _, version = name.rpartition(" + flow ")
            frames = f["lev"][:CLIP_LEN] if "LeVJEPA" in slot else f["dino"]
            out[name] = member.predict(frames, pose_seq, f["flows"][version])
        return out

    def blend(self, raw: dict[str, float]) -> tuple[float, list[float]]:
        ranks = [self.rank(i, raw[n]) for i, n in enumerate(self.names)]
        return float(np.dot(self.weights, ranks) / self.weights.sum()), ranks

    def predict_clip(self, frames: list[np.ndarray]) -> Prediction:
        t0 = time.perf_counter()
        with self._lock:
            f = self.features(frames)
            raw = self.raw_scores(f)
        score, ranks = self.blend(raw)
        probs = [np.exp(f[k].astype(np.float64)) for k in ("lp12", "lp20")]
        probs = [p / p.sum(1, keepdims=True) for p in probs]
        clip_actions = np.mean([p.mean(0) for p in probs], 0)
        per_frame = np.mean([p[:, :4].sum(1) for p in probs], 0)
        n_cheat = len(CHEAT_ACTIONS)
        comps = [ComponentScore(name=n, weight=float(w), score=float(raw[n]), rank=r) for n, w, r in zip(self.names, self.weights, ranks)]
        return Prediction(
            verdict="cheat" if score > self.threshold else "normal",
            cheat_probability=score,
            threshold=self.threshold,
            top_action=ACTIONS[int(clip_actions.argmax())],
            actions=[ActionScore(name=n, label=n.replace("_", " "), is_cheat=i < n_cheat, probability=float(clip_actions[i])) for i, n in enumerate(ACTIONS)],
            frame_cheat_probability=[float(x) for x in per_frame],
            n_frames=len(frames),
            inference_ms=(time.perf_counter() - t0) * 1000,
            is_mock=False,
            score_label="Skor gabungan",
            components=comps,
        )
