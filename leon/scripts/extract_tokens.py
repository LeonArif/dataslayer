# Frozen DINOv3 ViT-H+ PATCH TOKENS for the "token reader" member (temporal module on frozen tokens, the DINOv3 video-probe idea).
# Every train clip of cache/members_2026-11-20/clips.csv (video, second) and every test sequence: 10 frames per clip (frames 0, 3, ..., 27 of the second).
# Train frames go through the test delivery format first (640x360, JPEG q90). Input 224x400 -> 14x25 patch grid, pooled to 7x12 (adaptive average), plus the CLS token
# = 85 tokens x 1280 per frame, fp16, after the final norm (forward_features).
# Output: cache/dino_tokens_7x12/{train.npy (6166, 10, 85, 1280), test.npy (1515, 10, 85, 1280)} as memmaps, resumable (train per video, test per chunk).
# usage (from leon/): python scripts/extract_tokens.py [test|train|both]
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd, timm, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cache/dino_tokens_7x12"; OUT.mkdir(exist_ok=True)
WHAT = sys.argv[1] if len(sys.argv) > 1 else "both"
IMG_HW, DEVICE, FR, GRID, NT = (224, 400), "cuda", list(range(0, 30, 3)), (7, 12), 85
cv2.setNumThreads(2)
base = timm.create_model("vit_huge_plus_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=IMG_HW).to(DEVICE).eval().to(torch.bfloat16)
MEAN = torch.tensor(base.pretrained_cfg["mean"], device=DEVICE).view(1, 3, 1, 1); STD = torch.tensor(base.pretrained_cfg["std"], device=DEVICE).view(1, 3, 1, 1)
NPRE, GH, GW = base.num_prefix_tokens, IMG_HW[0] // 16, IMG_HW[1] // 16


def rgb(img):
    return cv2.cvtColor(cv2.resize(img, (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def recode(img):
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)


@torch.inference_mode()
def tokens(frames):                                     # list of (224, 400, 3) uint8 -> (n, 85, 1280) fp16
    out = []
    for s in range(0, len(frames), 40):
        x = torch.from_numpy(np.stack(frames[s:s + 40])).to(DEVICE).permute(0, 3, 1, 2).float().div(255)
        t = base.forward_features(((x - MEAN) / STD).to(torch.bfloat16))
        p = t[:, NPRE:].float().transpose(1, 2).reshape(len(x), -1, GH, GW)
        p = F.adaptive_avg_pool2d(p, GRID).flatten(2).transpose(1, 2)
        o = torch.cat([t[:, :1].float(), p], 1)
        assert torch.isfinite(o).all()
        out.append(o.half().cpu().numpy())
    return np.concatenate(out)


def run(items, load, save, label):
    t0 = time.time()
    with ThreadPoolExecutor(2) as pool:
        for k, (it, frames) in enumerate(zip(items, pool.map(load, items))):
            save(it, tokens(frames))
            if k % 20 == 0:
                print(f"{label} {k + 1}/{len(items)} | {time.time() - t0:.0f}s", flush=True)


if WHAT in ("test", "both"):
    ids = pd.read_csv(ROOT / "data/sample_submission.csv")["id"].astype(str).tolist()
    f = OUT / "test.npy"; mm = np.lib.format.open_memmap(f, mode="r+" if f.exists() else "w+", dtype=np.float16, shape=(len(ids), len(FR), NT, 1280))
    dfile = OUT / "test_done.txt"; done = set(dfile.read_text().split()) if dfile.exists() else set()
    chunks = [c for c in range(0, len(ids), 20) if str(c) not in done]

    def load_test(c):
        fr = []
        for s in ids[c:c + 20]:
            files = sorted((ROOT / "data/test" / s).glob("*.jpg")); assert len(files) == 30
            fr += [rgb(cv2.imread(str(files[i]))) for i in FR]
        return fr

    def save_test(c, t):
        n = min(20, len(ids) - c); mm[c:c + n] = t.reshape(n, len(FR), NT, 1280); mm.flush()
        with open(dfile, "a") as fh: fh.write(f"{c}\n")
    run(chunks, load_test, save_test, "test")

if WHAT in ("train", "both"):
    clips = pd.read_csv(ROOT / "cache/members_2026-11-20/clips.csv")[["video", "second"]]
    paths = {}
    for p in sorted((ROOT / "data").glob("train/*/*/*.MOV")) + sorted((ROOT / "data").glob("train/*/*/*.mov")):
        paths.setdefault(f"{p.parent.parent.name}/{p.parent.name}/{p.stem}", str(p))
    groups = {v: g for v, g in clips.groupby("video", sort=False)}
    f = OUT / "train.npy"; mm = np.lib.format.open_memmap(f, mode="r+" if f.exists() else "w+", dtype=np.float16, shape=(len(clips), len(FR), NT, 1280))
    dfile = OUT / "train_done.txt"; done = set(dfile.read_text().split("\n")) if dfile.exists() else set()
    todo = [v for v in groups if v not in done]

    def load_train(v):
        g = groups[v]; need = {int(s) * 30 + i for s in g["second"] for i in FR}
        cap, got, i = cv2.VideoCapture(paths[v]), {}, 0
        while cap.grab():
            if i in need:
                ok, img = cap.retrieve()
                if ok: got[i] = rgb(recode(img))
            i += 1
        cap.release()
        return [got.get(int(s) * 30 + j, got[max(k for k in got if k <= int(s) * 30 + j)]) for s in g["second"] for j in FR]

    def save_train(v, t):
        rows = groups[v].index.values; mm[rows] = t.reshape(len(rows), len(FR), NT, 1280); mm.flush()
        with open(dfile, "a") as fh: fh.write(v + "\n")
    print("train videos to do", len(todo), "| clips", len(clips), flush=True)
    run(todo, load_train, save_train, "train")
print("done", flush=True)
