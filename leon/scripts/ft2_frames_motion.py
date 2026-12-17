# Motion input for the "B motion" fine-tune screen: for every row of cache/ft_frames_testfmt/train_meta.csv (every 15th frame of every train video)
# store three GRAYSCALE frames of the same video as one 3-channel image: frame t-G, frame t, frame t+G (G frames apart at 30 fps; clamped at the video edges).
# Every frame goes through the TEST delivery format first (resize to 640x360, JPEG quality 90), then resize to 400x224, then grayscale, like ft2_frames.py.
# ft2_train.py with MOTION=diff turns the triplet into frame differences (pure motion), MOTION=stack feeds the triplet as it is (appearance + motion).
# Output: cache/ft_frames_testfmt/train_frames_motion_g<G>.npy (n, 224, 400, 3) uint8, same row order as train_meta.csv. Resumable per video.
# usage (from leon/): python scripts/ft2_frames_motion.py      env G (default 3)
import os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "cache/ft_frames_testfmt"
G, IMG_HW = int(os.environ.get("G", 3)), (224, 400)
cv2.setNumThreads(2)


def recode(img):
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)


def to_gray(img):
    return cv2.cvtColor(cv2.resize(img, (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


meta = pd.read_csv(FR / "train_meta.csv")
assert (meta["row"].values == np.arange(len(meta))).all()
paths = {}
for p in sorted((ROOT / "data").glob("train/*/*/*.MOV")) + sorted((ROOT / "data").glob("train/*/*/*.mov")):
    paths.setdefault(f"{p.parent.parent.name}/{p.parent.name}/{p.stem}", str(p))
groups = {v: g for v, g in meta.groupby("video")}
assert set(groups) <= set(paths), "videos of train_meta.csv missing on disk"


def load(video):
    g = groups[video]; fr = g["frame"].values.astype(int)
    need = set(np.r_[np.maximum(fr - G, 0), fr, fr + G].tolist())
    cap, got, i = cv2.VideoCapture(paths[video]), {}, 0
    while cap.grab():
        if i in need:
            ok, img = cap.retrieve()
            if ok:
                got[i] = to_gray(recode(img))
        i += 1
    cap.release()
    out = np.stack([np.stack([got[max(f - G, 0)], got[f], got.get(f + G, got[f])], -1) for f in fr])
    return g["row"].values, out


npy, part = FR / f"train_frames_motion_g{G}.npy", FR / f"train_frames_motion_g{G}_done.txt"
mm = np.lib.format.open_memmap(npy, mode="r+" if npy.exists() else "w+", dtype=np.uint8, shape=(len(meta), *IMG_HW, 3))
done = set(part.read_text().split("\n")) if part.exists() else set()
todo = [v for v in groups if v not in done]
print(f"G={G} | videos {len(groups)} | rows {len(meta)} | already done {len(groups) - len(todo)}", flush=True)
t0 = time.time()
with ThreadPoolExecutor(3) as pool, open(part, "a") as fdone:
    for k, (v, (rows, out)) in enumerate(zip(todo, pool.map(load, todo))):
        mm[rows] = out
        fdone.write(v + "\n"); fdone.flush()
        if k % 20 == 0:
            mm.flush(); print(f"video {k}/{len(todo)} | {time.time() - t0:.0f}s", flush=True)
mm.flush()
print("done", npy, f"| {time.time() - t0:.0f}s", flush=True)
