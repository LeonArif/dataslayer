# Multi-frame input for the clip fine-tunes (TokShift / ST-Adapter screens, scripts/ft2_clip_train.py): for every row of cache/ft_frames_testfmt/train_meta.csv
# (every 15th frame f of every train video) store the RGB frames f, f+G, f+2G, f+3G of the same video (G = 4 at 30 fps, so the window covers 0.4 s inside the same half second;
# frames past the video end repeat the last one). Every frame goes through the test delivery format first (640x360, JPEG q90), then resize to 400x224, like ft2_frames.py.
# Output: cache/ft_frames_testfmt/train_frames_clip<T>_g<G>.npy (n, T, 224, 400, 3) uint8, same row order as train_meta.csv. Resumable per video.
# usage (from leon/): python scripts/ft2_frames_clip.py      env T (default 4), G (default 4)
import os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "cache/ft_frames_testfmt"
T, G, IMG_HW = int(os.environ.get("T", 4)), int(os.environ.get("G", 4)), (224, 400)
cv2.setNumThreads(2)


def recode(img):
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)


def to_rgb(img):
    return cv2.cvtColor(cv2.resize(img, (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


meta = pd.read_csv(FR / "train_meta.csv")
assert (meta["row"].values == np.arange(len(meta))).all()
paths = {}
for p in sorted((ROOT / "data").glob("train/*/*/*.MOV")) + sorted((ROOT / "data").glob("train/*/*/*.mov")):
    paths.setdefault(f"{p.parent.parent.name}/{p.parent.name}/{p.stem}", str(p))
groups = {v: g for v, g in meta.groupby("video")}


def load(video):
    g = groups[video]; fr = g["frame"].values.astype(int)
    need = {f + k * G for f in fr for k in range(T)}
    cap, got, i = cv2.VideoCapture(paths[video]), {}, 0
    while cap.grab():
        if i in need:
            ok, img = cap.retrieve()
            if ok:
                got[i] = to_rgb(recode(img))
        i += 1
    cap.release()
    last = lambda j: got[j] if j in got else got[max(k for k in got if k <= j)]
    return g["row"].values, np.stack([np.stack([last(f + k * G) for k in range(T)]) for f in fr])


npy, part = FR / f"train_frames_clip{T}_g{G}.npy", FR / f"train_frames_clip{T}_g{G}_done.txt"
mm = np.lib.format.open_memmap(npy, mode="r+" if npy.exists() else "w+", dtype=np.uint8, shape=(len(meta), T, *IMG_HW, 3))
done = set(part.read_text().split("\n")) if part.exists() else set()
todo = [v for v in groups if v not in done]
print(f"T={T} G={G} | videos {len(groups)} | rows {len(meta)} | already done {len(groups) - len(todo)}", flush=True)
t0 = time.time()
with ThreadPoolExecutor(3) as pool, open(part, "a") as fdone:
    for k, (v, (rows, out)) in enumerate(zip(todo, pool.map(load, todo))):
        mm[rows] = out
        fdone.write(v + "\n"); fdone.flush()
        if k % 20 == 0:
            mm.flush(); print(f"video {k}/{len(todo)} | {time.time() - t0:.0f}s", flush=True)
mm.flush()
print("done", npy, f"| {time.time() - t0:.0f}s", flush=True)
