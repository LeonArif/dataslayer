# Test inference of a "B motion" fold model from ft2_train.py (MOTION=diff or stack) on ALL 30 frames of every test sequence.
# Each test frame t becomes the same triplet as in training (ft2_frames_motion.py): gray frames t-MG, t, t+MG of the sequence (t-MG clamped to 0, t+MG past the end -> t),
# then the same transform (mot) as ft2_train.py, the fold's trained blocks + norm + 8-action head.
# Output: cache/ft2/<run>/k<K>_f<fold>_test_logp.npy (1515 sequences in sample_submission order, 30 frames, 8 actions). Resumable per chunk of 32 sequences.
# usage (from leon/): python scripts/ft2_infer_motion_test.py K RUN     env MOTION (diff / stack, default diff), MG (default 3), FOLD (default 0)
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd, timm, torch

ROOT = Path(__file__).resolve().parents[2]
K, RUN = int(sys.argv[1]), sys.argv[2]
MOTION, MG, FOLD = os.environ.get("MOTION", "diff"), int(os.environ.get("MG", 3)), int(os.environ.get("FOLD", 0))
OUT = ROOT / "cache/ft2" / RUN
PARTS = OUT / f"k{K}_f{FOLD}_test_parts"; PARTS.mkdir(exist_ok=True)
IMG_HW, DEVICE, CHUNK = (224, 400), "cuda", 32
cv2.setNumThreads(2)
base = timm.create_model("vit_huge_plus_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=IMG_HW).to(DEVICE).eval()
MEAN = torch.tensor(base.pretrained_cfg["mean"], device=DEVICE).view(1, 3, 1, 1); STD = torch.tensor(base.pretrained_cfg["std"], device=DEVICE).view(1, 3, 1, 1)
NPRE, NF = base.num_prefix_tokens, 32 - K
for b in base.blocks[:NF]: b.to(torch.bfloat16)
W = torch.load(OUT / f"k{K}_f{FOLD}_weights.pt", weights_only=True)
assert W["K"] == K and "head" in W, "weights without the head (rerun ft2_train.py with the head saved)"
for i, b in enumerate(base.blocks[NF:]):
    b.load_state_dict({k: v.float() for k, v in W["blocks"][NF + i].items()})
base.norm.load_state_dict({k: v.float() for k, v in W["norm"].items()})
H = {k: v.float().to(DEVICE) for k, v in W["head"].items()}


def head(f):
    return torch.log_softmax(((f - H["0.running_mean"]) / torch.sqrt(H["0.running_var"] + 1e-5)) @ H["2.weight"].T + H["2.bias"], 1)


def mot(x):
    if MOTION == "diff":
        a, b, c = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return torch.cat([0.5 + 2 * (b - a), 0.5 + 2 * (c - b), 3 * (c - a).abs()], 1).clamp(0, 1)
    return x


def read_seq(seq):
    files = sorted((ROOT / "data/test" / seq).glob("*.jpg")); assert len(files) == 30
    g = [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for p in files]
    return [np.stack([g[max(t - MG, 0)], g[t], g[t + MG] if t + MG < 30 else g[t]], -1) for t in range(30)]


@torch.inference_mode()
def run(frames):
    out = []
    for s in range(0, len(frames), 32):
        x = mot(torch.from_numpy(np.stack(frames[s:s + 32])).to(DEVICE).permute(0, 3, 1, 2).float().div(255))
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            t = base.patch_embed((x - MEAN) / STD); t, rope = base._pos_embed(t); t = base.norm_pre(t)
            for b in base.blocks:
                t = b(t, rope=rope)
            t = base.norm(t)
            f = torch.cat([t[:, 0], t[:, NPRE:].mean(1)], 1).float()
        out.append(head(f).cpu().numpy())
    return np.concatenate(out)


seqs = pd.read_csv(ROOT / "data/sample_submission.csv")["id"].astype(str).tolist()
t0 = time.time(); n_chunks = (len(seqs) + CHUNK - 1) // CHUNK
with ThreadPoolExecutor(4) as pool:
    for c in range(n_chunks):
        part = PARTS / f"{c:03d}.npy"
        if part.exists():
            continue
        chunk = seqs[c * CHUNK:(c + 1) * CHUNK]
        frames = [f for fr in pool.map(read_seq, chunk) for f in fr]
        np.save(part, run(frames).reshape(len(chunk), 30, 8))
        print(f"chunk {c + 1}/{n_chunks} | {time.time() - t0:.0f}s", flush=True)
lp = np.concatenate([np.load(PARTS / f"{c:03d}.npy") for c in range(n_chunks)])
np.save(OUT / f"k{K}_f{FOLD}_test_logp.npy", lp)
print("test logp", lp.shape, "| mean cheat prob", float(np.exp(lp[:, :, :4]).sum(2).mean()), "| done", flush=True)
