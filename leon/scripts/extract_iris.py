"""Eye / iris signals per frame from the MediaPipe FaceLandmarker (face_landmarker.task, 478 landmarks incl. iris, blendshapes, facial transformation matrix), same layout as the other signal caches
(cache/iris/flow_series_{train,test}.npy, (6166, 30, 30) and (1515, 30, 30), row order of cache/members_2026-11-20/clips.csv and sample_submission), so they plug into E3 / E58 through FLOW=1 FLOWDIR.
The face is tiny in the 640x360 frame, so every frame is cropped around the head (mean of the cached ViTPose nose / eyes / ears, low-confidence points replaced by the clip median, crop side = 2.6 x the
spread of those points, at least 20 px) and upsampled to 384x384 before the landmarker runs. Frames are decoded and recoded in the test delivery format (640x360, JPEG q90) first.
Channels (30): 0 face found; 1-6 iris position per eye (horizontal ratio along the eye axis, vertical offset from the lid middle / eye width, lid opening / eye width) for the right and the left eye;
7-9 head yaw, pitch, roll from the transformation matrix; 10-29 blendshape scores (eye blink, look down / in / out / up, squint, wide for both eyes, jaw open / left / right, mouth close / funnel / pucker).
Frames without a face are filled with the mean of the found frames of the clip (0 when none was found) and channel 0 stays 0.
Parallel: env WORKER (0..NW-1) and NW split the train videos / test parts; run ASSEMBLE=1 once all workers are done. Resumable per video / test part. env LIMIT = n videos (speed test, saves nothing).
usage (from leon/): WORKER=0 NW=3 python scripts/extract_iris.py ; then ASSEMBLE=1 python scripts/extract_iris.py"""
import os, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "cache/iris"; (OUT / "train").mkdir(parents=True, exist_ok=True); (OUT / "test_parts").mkdir(exist_ok=True)
WORKER, NW, LIMIT, ASSEMBLE = int(os.environ.get("WORKER", 0)), int(os.environ.get("NW", 1)), int(os.environ.get("LIMIT", 0)), int(os.environ.get("ASSEMBLE", 0))
CONF, SZ, SC, NCH = 0.3, 384, 2.6, 30
cv2.setNumThreads(1)
BS_NAMES = ["eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
            "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawOpen", "jawLeft", "jawRight", "mouthClose", "mouthFunnel", "mouthPucker"]
clips = pd.read_csv(ROOT / "cache/members_2026-11-20/clips.csv")
ids = list(pd.read_csv(ROOT / "data/sample_submission.csv")["id"]); parts = [ids[i:i + 50] for i in range(0, len(ids), 50)]


def keypoints(kp):                                            # (30, 17, 3) -> (30, 17, 2), low-confidence points replaced by the clip median of that point
    k = np.array(kp, np.float32); med = np.nanmedian(np.where(k[..., 2:3] >= CONF, k[..., :2], np.nan), axis=0)
    return np.where(k[..., 2:3] >= CONF, k[..., :2], np.where(np.isnan(med), 0, med)[None])


def recode(img):
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def axis_feats(p, c1, c2, up, lo):                            # iris centre p, eye corners c1 / c2, upper / lower lid points (all (2,) in crop pixels)
    a = c2 - c1; w = float(np.linalg.norm(a)) + 1e-6; u = a / w; n = np.array([-u[1], u[0]])
    mid = (up + lo) / 2
    return [float(np.dot(p - c1, a) / (w * w)), float(np.dot(p - mid, n) / w), float(np.linalg.norm(up - lo) / w)]


def make_landmarker():
    import mediapipe as mp
    V = mp.tasks.vision
    opt = V.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(OUT / "face_landmarker.task")), running_mode=V.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.2,
                                  min_face_presence_confidence=0.2, min_tracking_confidence=0.2, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return mp, V.FaceLandmarker.create_from_options(opt)


def feats(frames, kp):                                        # frames: 30 x (360, 640, 3) RGB, kp (30, 17, 3) -> (30, 30)
    xy = keypoints(kp); res = np.zeros((30, NCH), np.float32)
    for t in range(30):
        pts = xy[t, :5]; c = pts.mean(0); w = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 20.0) * SC
        x1, y1 = c[0] - w / 2, c[1] - w / 2
        crop = cv2.warpAffine(frames[t], np.float32([[SZ / w, 0, -x1 * SZ / w], [0, SZ / w, -y1 * SZ / w]]), (SZ, SZ), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        r = LM.detect(MP.Image(image_format=MP.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        if not r.face_landmarks: continue
        L = np.array([[q.x * SZ, q.y * SZ] for q in r.face_landmarks[0]], np.float32)
        right = axis_feats(L[468], L[33], L[133], L[159], L[145]); left = axis_feats(L[473], L[362], L[263], L[386], L[374])
        M = np.array(r.facial_transformation_matrixes[0], np.float32)[:3, :3] if len(r.facial_transformation_matrixes) else np.eye(3, dtype=np.float32)
        yaw, pitch, roll = float(np.arctan2(M[0, 2], M[2, 2])), float(np.arcsin(np.clip(-M[1, 2], -1, 1))), float(np.arctan2(M[1, 0], M[1, 1]))
        bs = {b.category_name: b.score for b in r.face_blendshapes[0]} if r.face_blendshapes else {}
        res[t] = [1.0] + right + left + [yaw, pitch, roll] + [bs.get(n, 0.0) for n in BS_NAMES]
    ok = res[:, 0] > 0
    if ok.any() and not ok.all(): res[~ok, 1:] = res[ok, 1:].mean(0)
    return res


def assemble():
    if not (OUT / "flow_series_test.npy").exists():
        np.save(OUT / "flow_series_test.npy", np.concatenate([np.load(OUT / "test_parts" / f"part_{i:03d}.npy") for i in range(len(parts))])); print("test series saved", flush=True)
    rows = {v: np.load(OUT / "train" / (v.replace("/", "__") + ".npy")) for v in clips.video.unique()}; ctr = {v: 0 for v in rows}; series = []
    for v in clips.video:
        series.append(rows[v][ctr[v]]); ctr[v] += 1
    np.save(OUT / "flow_series_train.npy", np.stack(series)); s = np.stack(series); print("train series saved", s.shape, "| face found in", round(float(s[..., 0].mean()), 3), "of the frames", flush=True)


if ASSEMBLE:
    assemble(); sys.exit()
MP, LM = make_landmarker()
meta = pd.read_csv(ROOT / "cache/pose_vitpose_all/pose_train_s30_meta.csv"); kpall = np.load(ROOT / "cache/pose_vitpose_all/pose_train_s30.npy", mmap_mode="r")
meta["key"] = [("cheat/" if l == 1 else "normal/") + v.replace(".MOV", "") for v, l in zip(meta.video, meta.label)]; look = {(k, s): i for i, (k, s) in enumerate(zip(meta.key, meta.start))}
tm = pd.read_csv(ROOT / "cache/pose_vitpose_all/pose_test_meta.csv"); trow = {i: k for k, i in enumerate(tm["id"])}; kpt = np.load(ROOT / "cache/pose_vitpose_all/pose_test.npy", mmap_mode="r")
t0 = time.time()
for pi, part in enumerate(parts):
    f = OUT / "test_parts" / f"part_{pi:03d}.npy"
    if pi % NW != WORKER or f.exists() or LIMIT: continue
    res = []
    for sid in part:
        files = sorted((ROOT / "data/test" / sid).glob("*.jpg")); assert len(files) == 30
        res.append(feats([cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in files], np.asarray(kpt[trow[sid]])))
    np.save(f, np.stack(res)); print(f"[{WORKER}] test part {pi + 1}/{len(parts)} | {time.time() - t0:.0f}s", flush=True)
groups = [(v, g) for k, (v, g) in enumerate(clips.groupby("video", sort=False)) if k % NW == WORKER and not (OUT / "train" / (v.replace("/", "__") + ".npy")).exists()]
if LIMIT: groups = groups[:LIMIT]
for k, (v, g) in enumerate(groups):
    cap = cv2.VideoCapture(str(ROOT / "data/train" / (v + ".MOV"))); frames = []
    while True:
        ok, im = cap.read()
        if not ok: break
        frames.append(recode(im))
    cap.release(); res = []
    for sec in g.second.astype(int):
        i = look[(v, sec * 30)]; res.append(feats(frames[sec * 30:sec * 30 + 30], np.asarray(kpall[i])))
    r = np.stack(res)
    if not LIMIT: np.save(OUT / "train" / (v.replace("/", "__") + ".npy"), r)
    print(f"[{WORKER}] train {k + 1}/{len(groups)} | {v} | face found {r[..., 0].mean():.2f} | {time.time() - t0:.0f}s", flush=True)
print(f"[{WORKER}] done", flush=True)
