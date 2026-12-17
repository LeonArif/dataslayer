"""Frame pictures for the decorated deck: data examples, EDA strips and grids, frame format and augmentation steps.
Run from the repo root: MPLBACKEND=Agg python ppt/build/make_frames.py"""
import math, re
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "ppt" / "figures" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
starts = pd.read_csv(ROOT / "final" / "train_action_start_eye_all.csv") if (ROOT / "final" / "train_action_start_eye_all.csv").exists() else pd.read_csv(next((ROOT / "final").glob("train_action_start*.csv")))
START = dict(zip(starts["video"], starts["start_eye"]))


def grab(rel, t, size=None):
    cap = cv2.VideoCapture(str(DATA / "train" / (rel + ".MOV")))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, img = cap.read(); cap.release()
    assert ok, (rel, t)
    if size: img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img, n / fps


def save(name, img, q=90):
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, q])


NORMAL_T = {"Checking_Smartwatch": 8.0, "Looking_Around": 9.0}  # seconds where the normal action is visible (checked by eye)


def t_action(rel):  # a time where the action is clearly visible
    if not rel.startswith("cheat"):
        return NORMAL_T[rel.split("/")[-1].split("_", 1)[1]] + (0.5 if "/side_" in rel else 0.0)
    front = rel.replace("/side_", "/front_")
    return START[front] + 2.0 + (0.5 if "/side_" in rel else 0.0)


S = "subject_1"
# data examples
save("data_front.jpg", grab(f"cheat/{S}/front_Reading_Hidden_Notes", 8.0, (960, 540))[0])
save("data_side.jpg", grab(f"cheat/{S}/side_Reading_Hidden_Notes", 8.0, (960, 540))[0])
test_dir = sorted((DATA / "test").iterdir())[0]
cv2.imwrite(str(OUT / "data_test.jpg"), cv2.imread(str(sorted(test_dir.glob("*.jpg"))[14])))

# EDA 1 and EDA 3 grid: four similar actions, front and side
acts = [("cheat", "Using_Smartwatch"), ("normal", "Checking_Smartwatch"), ("cheat", "Repeated_Peeking"), ("normal", "Looking_Around")]
for view in ["front", "side"]:
    for kind, a in acts:
        rel = f"{kind}/{S}/{view}_{a}"
        save(f"act_{view}_{a}.jpg", grab(rel, t_action(rel), (800, 450))[0])

# EDA 2 strip: one cheat video from start to end
rel = f"cheat/{S}/front_Using_Smartwatch"
_, dur = grab(rel, 0.5)
print(rel, "start", START[rel], "duration", round(dur, 2))
for sec in [1, 3, 5, 8, 9, 10]:
    t = min(sec, dur - 0.2)
    save(f"strip_{sec}.jpg", grab(rel, t, (640, 360))[0])

# EDA 3 strip: front and side at the same seconds around the start
for view in ["front", "side"]:
    for t in [4.75, 5.25, 5.75, 6.25]:
        save(f"delay_{view}_{str(t).replace('.', '_')}.jpg", grab(f"cheat/{S}/{view}_Reading_Hidden_Notes", t, (640, 360))[0])

# frame format: original 1280x720, test format 640x360 JPEG 90, model input 224x400
orig, _ = grab(f"cheat/{S}/front_Using_Smartwatch", t_action(f"cheat/{S}/front_Using_Smartwatch"))
print("original size", orig.shape)
save("fmt_1_original.jpg", orig, 95)
small = cv2.imdecode(cv2.imencode(".jpg", cv2.resize(orig, (640, 360), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
save("fmt_2_test_format.jpg", small, 95)
inp = cv2.resize(small, (400, 224), interpolation=cv2.INTER_AREA)
save("fmt_3_input.jpg", inp, 95)

# augmentation steps, using the notebook's own functions; every sub-effect is switched on so each step is visible
src = (ROOT / "final" / "owen_suka_cp.py").read_text(encoding="utf-8")
a, b = src.index("def _u(x, lo, hi):"), src.index("def augment(x):")
ns = {"torch": torch, "F": F, "np": np, "math": math}
exec(src[a:b], ns)
torch.manual_seed(3); np.random.seed(3)
ns["_p"] = lambda x, p: torch.ones(x.shape[0], 1, 1, 1)
x = torch.from_numpy(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255
def to_img(t): return cv2.cvtColor((t[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
x1 = x.flip(3)
x2 = ns["weather"](x1.clone())
calls = {"n": 0}
def first_two(x, p):  # hide: keep only random erase and cutout so the person stays visible
    calls["n"] += 1
    return torch.full((x.shape[0], 1, 1, 1), 1.0 if calls["n"] <= 2 else 0.0)
ns["_p"] = first_two
torch.manual_seed(11); np.random.seed(11)
x3 = ns["hiding"](x2.clone())
for i, t in enumerate([x, x1, x2, x3]):
    save(f"aug_{i}.jpg", cv2.resize(to_img(t), (800, 448), interpolation=cv2.INTER_CUBIC), 95)
print("done")
