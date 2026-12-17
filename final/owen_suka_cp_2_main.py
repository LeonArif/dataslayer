# %% [markdown]
# <hr>
# <br>
# <h1 style="font-family:verdana; font-size:26px"><center>Data Slayer 4.0: Exam Cheating Detection</center></h1>
# <h3 style="font-family:verdana; font-size:14px; color:gray"><center>Klasifikasi klip ujian 1 detik (normal atau cheating) dengan DINOv3 ViT-H+ yang di-fine-tune, LeVJEPA, pose, optical flow, dan blend rank</center></h3>
# <h3 style="font-family:verdana; font-size:14px; color:gray"><center>Notebook 2 dari 2: fine-tune DINOv3 ViT-H+ (20 blok), model LeVJEPA dan sequence, blend, dan submission</center></h3>
# <hr>
#
# <p style="font-size:16px; font-family:verdana">Tim owen suka cp</p>
# <p style="font-size:16px; font-family:verdana">- Leonard Arif Sutiono</p>
# <p style="font-size:16px; font-family:verdana">- Hasri Fayadh Muqaffa</p>
# <p style="font-size:16px; font-family:verdana">- Steven Owen Liauw</p>
# <hr>

# %% [markdown]
# <!-- toc -->
# # Daftar Isi

# %% [markdown]
# # Pendahuluan

# %% [markdown]
# ### Latar Belakang
# Pengawasan ujian secara manual sulit dilakukan secara konsisten, karena satu pengawas harus memperhatikan banyak peserta sekaligus.
# Rekaman kamera ruang ujian memberi kesempatan untuk mendeteksi perilaku curang secara otomatis, sehingga pengawas cukup memeriksa klip yang ditandai.
# Tantangannya, gerakan curang (melirik, membaca catatan tersembunyi, melihat ke bawah meja, memakai smartwatch) sering mirip dengan gerakan normal (berpikir, melihat sekitar, mengecek jam) dan hanya berlangsung singkat.

# %% [markdown]
# ---

# %% [markdown]
# ### Task
# Setiap sequence test berisi 30 frame (1 detik video) dan harus diklasifikasikan menjadi normal (0) atau cheating (1), hanya dari 30 frame sequence itu sendiri.
# - **Data**: 416 video train (26 subjek, kamera front dan side, 4 aksi cheating dan 4 aksi normal) dan 1.515 sequence test berisi 30 frame JPEG.
# - **Metrik**: F1-Macro, rata-rata F1 kelas normal dan kelas cheating, sehingga kedua kelas sama penting walaupun jumlah klip cheating lebih sedikit.
# - **Environment**: Python 3.12 dengan GPU NVIDIA; versi library dikunci di sel pertama.

# %% [markdown]
# ---

# %% [markdown]
# ### Pendekatan
# Model akhir adalah blend rank dari tiga jenis model yang melihat klip dari sudut berbeda:
# 1. **DINOv3 ViT-H+ + fine-tuned head**: backbone gambar DINOv3 ViT-H+ yang blok teratasnya di-fine-tune untuk mengenali 8 aksi per frame (dua versi: 12 dan 20 blok teratas dilatih), skor klip adalah rata-rata 30 frame.
# 2. **LeVJEPA + pose + Logistic Regression**: ringkasan fitur model video LeVJEPA-1.5-Large dan 19 sinyal pose (RT-DETR + ViTPose) per klip.
# 3. **Model sequence (BiGRU dan Transformer)**: membaca 30 frame klip secara berurutan, dari fitur DINOv3 atau LeVJEPA ditambah pose dan sinyal gerak optical flow (RAFT dan SEA-RAFT).
#
# Pipeline dibagi menjadi dua notebook supaya setiap notebook selesai dalam satu sesi 12 jam. Notebook 1 melatih DINOv3 ViT-H+ dengan 12 blok teratas dilatih dan model acuan fold 0; notebook ini melatih versi 20 blok, model lainnya, blend, dan membuat file submission.
# Prediksi setiap model diubah menjadi rank terhadap prediksi held-out data train lalu dirata-rata dengan bobot, dengan threshold tetap 0.68.
# Pada klip held-out train (fold 0, subjek yang tidak pernah dilihat model), blend ini mencapai F1-Macro 0.8462 dan AUC 0.9282.

# %% [markdown]
# ---

# %% [markdown]
# ### Alur Kerja
# 1. Pendahuluan: latar belakang, task, pendekatan, dan alur kerja.
# 2. Sinkronisasi versi modules dan libraries: mengunci versi library.
# 3. Import modules dan libraries: library, konfigurasi, dan lokasi fitur serta model.
# 4. Import datasets: daftar video train, sequence test, dan waktu mulai aksi.
# 5. EDA: kapan aksi cheating dimulai di video train.
# 6. Aggregate: memotong video train menjadi klip 1 detik, memberi label, dan membagi fold per subjek.
# 7. Feature Extraction: fitur DINOv3, pose, LeVJEPA, dan optical flow setiap klip.
# 8. Fine-tuning DINOv3: augmentasi, fine-tune 20 blok teratas DINOv3 ViT-H+ dan inferensi test (dilewati jika model sudah tersimpan), lalu membaca model 12 blok dan model acuan dari notebook 1.
# 9. Classifier Models: Logistic Regression LeVJEPA dan model sequence (dilatih jika model belum tersimpan, jika sudah ada langsung dipakai).
# 10. Blend: rank, bobot, dan threshold.
# 11. Submission: prediksi akhir setiap sequence test.
# 12. Kesimpulan.

# %% [markdown]
# # Sinkronisasi versi modules dan libraries

# %%
import sys
print(sys.version)
%pip install -q scikit-learn==1.8.0 numpy==2.4.4 pandas==2.3.3 matplotlib==3.10.9 torch==2.11.0 timm==1.0.29

# %% [markdown]
# # Import modules dan libraries
# Semua lokasi data, fitur, dan model ada di sini. Folder features berisi fitur hasil ekstraksi dan folder models berisi semua model yang sudah dilatih; setiap langkah berat hanya dijalankan jika hasilnya belum ada.

# %%
import json
import math
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.checkpoint import checkpoint

SEED = 42
DATA = Path("../data")
FEATURES = Path("features")
MODELS = Path("models")
FT_DIR = MODELS / "finetune"
SEQ_DIR = MODELS / "seq"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FOLDS = 5
CLIP_LEN = 30
SIDE_DELAY = 0.5
THRESHOLD = 0.68
# versi optical flow dan bobotnya di dalam setiap slot model sequence (total satu slot = 1)
FLOW_VERSIONS = {"v2": 0.2, "v3": 0.2, "v4": 0.4, "v5": 0.1, "v6": 0.1}
ACTIONS = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch", "Checking_Smartwatch", "Looking_Around", "Thinking", "Writing_Answers"]
WRITE = ACTIONS.index("Writing_Answers")
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR = range(11)
FT_MODEL = "vit_huge_plus_patch16_dinov3.lvd1689m"
IMG_HW = (224, 400)
np.random.seed(SEED)
FT_DIR.mkdir(parents=True, exist_ok=True)
SEQ_DIR.mkdir(parents=True, exist_ok=True)
print("device:", DEVICE)

# %% [markdown]
# # Import datasets
# Daftar video train dibaca dari nama foldernya (kelas, subjek, kamera, aksi). Waktu mulai aksi cheating dibaca manual oleh tim dari video train kamera front.

# %%
rows = []
for path in sorted(DATA.glob("train/*/*/*.MOV")):
    view, action = path.stem.split("_", 1)
    rows.append({
        "video": f"{path.parent.parent.name}/{path.parent.name}/{path.stem}",
        "path": path,
        "label": int(path.parent.parent.name == "cheat"),
        "subject": int(path.parent.name.split("_")[1]),
        "view": view,
        "action": action,
    })
train = pd.DataFrame(rows)
sub = pd.read_csv(DATA / "sample_submission.csv")
eye = pd.read_csv("train_action_start.csv").set_index("video")["start_eye"]
print(train.shape, sub.shape, eye.shape)
train.head()

# %% [markdown]
# # EDA

# %% [markdown]
# ### Awal aksi di train
# Detik saat subjek berhenti menulis dan mulai melakukan aksi cheating. Kamera side merekam take yang sama dengan jeda sekitar 0,5 detik, jadi awal aksinya digeser 0,5 detik.

# %%
train["start"] = [np.nan if not l else eye.get(v.replace("/side_", "/front_"), np.nan) + (SIDE_DELAY if vw == "side" else 0.0)
                  for v, l, vw in zip(train["video"], train["label"], train["view"])]
cheat = train[train["label"] == 1]
print(f"video cheating: {len(cheat)} | awal aksi terbaca: {cheat['start'].notna().sum()} | tidak jelas: {cheat['start'].isna().sum()}")
cheat.groupby("action")["start"].describe()[["count", "min", "50%", "max"]].round(2)

# %% [markdown]
# # Aggregate
# Setiap video train dipotong menjadi klip 1 detik (frame 0-29, 30-59, dst), sama seperti bentuk sequence test, supaya model belajar dari satuan yang sama dengan yang diprediksi.

# %% [markdown]
# ### Label per klip
# Klip video cheating berlabel 1 jika sebagian besar klip ada setelah awal aksi, klip sebelum itu berlabel 0 karena subjek masih menulis. Video cheating yang awal aksinya tidak terbaca tidak dipakai karena label per detiknya tidak diketahui.

# %%
pose_meta = pd.read_csv(FEATURES / "pose" / "pose_train_s30_meta.csv")
pose_kp = np.load(FEATURES / "pose" / "pose_train_s30.npy")
pose_box = np.load(FEATURES / "pose" / "box_train_s30.npy")
pose_meta["video"] = [("cheat/" if l == 1 else "normal/") + v.replace(".MOV", "") for v, l in zip(pose_meta["video"], pose_meta["label"])]
clip_rows, dino_clips, pose_clips = [], [], []
for r in train.itertuples():
    if r.label == 1 and np.isnan(r.start):
        continue
    frames = np.load(FEATURES / "dinov3" / "train" / (r.video.replace("/", "__") + ".npy")).astype(np.float32)
    idx = np.where(pose_meta["video"] == r.video)[0]
    idx = idx[np.argsort(pose_meta["start"].values[idx])]
    for c in range(min(len(frames) // CLIP_LEN, len(idx))):
        dino_clips.append(frames[c * CLIP_LEN:(c + 1) * CLIP_LEN])
        pose_clips.append((pose_kp[idx[c]], pose_box[idx[c]]))
        clip_rows.append({"video": r.video, "subject": r.subject, "view": r.view, "action": r.action, "second": c,
                          "label": int(r.label == 1 and c + 0.5 >= r.start)})
clips = pd.DataFrame(clip_rows)
y = clips["label"].values
print("klip train:", len(clips), "| porsi cheating:", y.mean().round(3))
clips.groupby("second")["label"].mean().round(2).to_frame("porsi klip cheating").T

# %% [markdown]
# ### Pembagian fold per subjek
# Semua video dari satu subjek berada di fold yang sama, sehingga skor validasi mengukur kemampuan model pada orang yang belum pernah dilihat. Fold 0 juga dipakai sebagai data held-out untuk model fine-tune acuan.

# %%
videos = train[["video", "subject", "action"]].copy()
videos["fold"] = -1
splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for fold, (_, val_idx) in enumerate(splitter.split(videos, videos["action"], videos["subject"])):
    videos.loc[val_idx, "fold"] = fold
clips["fold"] = clips["video"].map(videos.set_index("video")["fold"])
train["fold"] = train["video"].map(videos.set_index("video")["fold"])
clips.groupby("fold").agg(subjek=("subject", "nunique"), klip=("video", "count"), cheating=("label", "mean")).round(3)

# %% [markdown]
# ### Label 8 aksi
# Model fine-tune dan Transformer LeVJEPA belajar 8 aksi (4 cheating dan 4 normal), bukan hanya 2 kelas, supaya bisa membedakan gerakan yang mirip. Pada video cheating, aksi video itu berlaku sesudah awal aksi dan menulis (Writing_Answers) sebelumnya, 0,5 detik di sekitar awal aksi tidak dipakai. Pada video normal, aksi video itu berlaku sesudah detik 9,75 dan menulis sebelum detik 4,25, di antaranya tidak dipakai.

# %%
def action_label(action_id, start, t):
    if action_id == WRITE:
        return WRITE
    if not np.isnan(start):
        return action_id if t >= start + 0.5 else (WRITE if t < start - 0.5 else -1)
    return action_id if t >= 9.75 else (WRITE if t < 4.25 else -1)


video_start = train.set_index("video")["start"]
y8 = np.array([action_label(ACTIONS.index(a), video_start[v], s + 0.5) for v, a, s in zip(clips["video"], clips["action"], clips["second"])])
ok8 = y8 >= 0
print("klip berlabel 8 aksi:", int(ok8.sum()), "dari", len(y8), "| per aksi:", np.bincount(y8[ok8], minlength=8).tolist())

# %% [markdown]
# # Feature Extraction
# Fitur setiap frame dan klip diekstrak sekali lalu disimpan, karena model besar (DINOv3, LeVJEPA, RT-DETR, ViTPose, RAFT) terlalu berat untuk dijalankan ulang di setiap percobaan. Semua model ekstraksi dipakai frozen (tidak dilatih), dan frame train diubah ke format test (640x360, JPEG kualitas 90) supaya train dan test terlihat sama.

# %% [markdown]
# ### Fitur DINOv3 per frame
# DINOv3 ViT-H+ (input 224x400) menghasilkan token CLS dan rata-rata token patch (2560 angka) untuk setiap frame. DINOv3 dipilih karena fitur gambarnya kuat untuk mengenali posisi tangan, kepala, dan benda kecil tanpa perlu label.

# %%
test_dino = np.load(FEATURES / "dinov3" / "test.npy").astype(np.float32)
print(len(dino_clips), dino_clips[0].shape, test_dino.shape)

# %% [markdown]
# ### Fitur pose per frame dan per klip
# RT-DETR mencari box orang, lalu ViTPose menghitung 17 keypoint tubuh di setiap frame. Keypoint diubah menjadi 19 sinyal gerakan kepala, tangan, dan badan (relatif terhadap box orang, sehingga tidak bergantung pada posisi kamera). Untuk Logistic Regression sinyal itu diringkas per klip dengan mean, std, dan rata-rata perubahan antar frame.

# %%
def pose_series(kp, box):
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


def pose_signals(kp, box):
    return np.nan_to_num(pose_series(kp, np.repeat(box[None], len(kp), 0)).values.astype(np.float32))


def pose_vector(kp, box):
    s = pose_series(kp, np.repeat(box[None], len(kp), 0))
    return np.nan_to_num(np.concatenate([s.mean(), s.std(), s.diff().abs().mean()]))


test_ids = pd.read_csv(FEATURES / "pose" / "pose_test_meta.csv")["id"]
row_of_id = {i: k for k, i in enumerate(test_ids)}
test_kp_all, test_box_all = np.load(FEATURES / "pose" / "pose_test.npy"), np.load(FEATURES / "pose" / "box_test.npy")
test_kp = np.stack([test_kp_all[row_of_id[i]] for i in sub["id"]])
test_box = np.stack([test_box_all[row_of_id[i]] for i in sub["id"]])
X_pose = np.stack([pose_vector(kp, box) for kp, box in pose_clips])
X_pose_test = np.stack([pose_vector(kp, box) for kp, box in zip(test_kp, test_box)])
pose_seq = np.stack([pose_signals(kp, box) for kp, box in pose_clips])
pose_seq_test = np.stack([pose_signals(kp, box) for kp, box in zip(test_kp, test_box)])
print(X_pose.shape, X_pose_test.shape, pose_seq.shape, pose_seq_test.shape)

# %% [markdown]
# ### Fitur LeVJEPA per klip
# LeVJEPA-1.5-Large adalah model video yang membaca beberapa frame sekaligus, jadi fiturnya sudah memuat gerakan. 30 frame klip dibaca sebagai dua bagian bergantian (frame genap dan ganjil). Untuk setiap klip disimpan 30 vektor rata-rata patch (satu per frame) dan 2 token CLS. Selain itu, setiap klip train punya satu salinan yang diaugmentasi (hide + weather, pengacakan yang sama pada ke-30 frame) dan dibaca dengan LeVJEPA yang sama, sebagai tambahan data training Transformer LeVJEPA.

# %%
lev_clips = []
for v, c in zip(clips["video"], clips["second"]):
    lev_clips.append(np.load(FEATURES / "levjepa" / "train" / (v.replace("/", "__") + ".npy"), mmap_mode="r")[c].copy())
lev_test = np.load(FEATURES / "levjepa" / "test.npy")
lev_aug = np.load(FEATURES / "levjepa_aug" / "train.npy", mmap_mode="r")
assert len(lev_aug) == len(clips)
print(len(lev_clips), lev_clips[0].shape, lev_test.shape, lev_aug.shape)

# %% [markdown]
# ### Fitur optical flow per frame
# Optical flow mengukur arah dan besar gerakan setiap piksel antara dua frame. Flow dihitung pada crop orang dan crop detail (kepala dan kedua pergelangan tangan, dari keypoint pose) lalu diringkas menjadi sinyal gerak per frame (rata-rata dx, dy per grid dan besar gerakan). Gerakan tangan dan kepala yang singkat sering menjadi tanda cheating, dan flow menangkapnya lebih langsung daripada fitur gambar. Lima versi dipakai bersama karena masing-masing menangkap gerakan sedikit berbeda:
# - v2: RAFT-small pada crop orang, 27 sinyal per frame.
# - v3: RAFT-small pada crop orang (12 sinyal) ditambah crop detail kepala dan pergelangan (60 sinyal).
# - v4: seperti v3 tetapi crop detail dihitung dengan RAFT-large pada crop yang lebih besar.
# - v5: seperti v4 tetapi antara frame k dan k+2, sehingga gerakan lambat ikut terlihat.
# - v6: seperti v4 tetapi dengan SEA-RAFT.

# %%
flow_raw = {v: (np.load(FEATURES / f"flow_{v}" / "flow_series_train.npy"), np.load(FEATURES / f"flow_{v}" / "flow_series_test.npy")) for v in FLOW_VERSIONS}
for v, (a, b) in flow_raw.items():
    assert len(a) == len(clips) and len(b) == len(sub)
print({v: (a.shape[2]) for v, (a, b) in flow_raw.items()})

# %% [markdown]
# # Fine-tuning DINOv3
# Blok teratas DINOv3 ViT-H+ dilatih ulang untuk mengenali 8 aksi per frame, dengan kepala 8 aksi di atasnya (BatchNorm, dropout, linear) yang membaca CLS dan rata-rata patch. Probabilitas cheating sebuah frame adalah jumlah probabilitas 4 aksi cheating, dan skor klip adalah rata-rata dari 30 frame. Tiga model dilatih: dua model final pada semua video train (12 dan 20 blok teratas dilatih) dan satu model acuan yang tidak melihat fold 0. Jika weights sudah ada di folder models, training dan inferensi dilewati.

# %% [markdown]
# ### Augmentasi gambar
# Setiap frame training diubah acak di GPU sebelum masuk model: hide menutup sebagian gambar (erase, cutout, griddrop, coarse dropout), weather menambah kabut, bayangan, flare, hujan, dan salju, dan hflip membalik gambar kiri-kanan. Augmentasi ini membuat model tidak bergantung pada satu bagian gambar atau kondisi cahaya tertentu. Pada uji fold 0, AUC model fine-tune naik dari 0.8495 tanpa augmentasi menjadi 0.8866 dengan kombinasi ini.

# %%
def _u(x, lo, hi):
    return lo + (hi - lo) * torch.rand(x.shape[0], 1, 1, 1, device=x.device)


def _p(x, p):
    return (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p).float()


def _conv(x, k):
    k = k.to(x.device, x.dtype); r = k.shape[-1] // 2
    return F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k.expand(3, 1, *k.shape[-2:]).contiguous(), groups=3)


def _gauss_k(sigma, size=5):
    a = torch.exp(-(torch.arange(size) - size // 2) ** 2 / (2 * sigma ** 2)); a = a / a.sum()
    return (a[:, None] * a[None, :])[None, None]


def _line_k(angle, length, size=9):
    k = torch.zeros(size, size); c = size // 2
    for t in np.linspace(-length / 2, length / 2, 6 * size):
        i, j = int(round(c + t * math.sin(angle))), int(round(c + t * math.cos(angle)))
        if 0 <= i < size and 0 <= j < size:
            k[i, j] = 1
    return (k / k.sum())[None, None]


def _blob(x, sig_lo, sig_hi):
    B, _, H, W = x.shape
    X = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W); Y = (torch.linspace(0, 1, H, device=x.device) * H / W).view(1, 1, H, 1)
    cx, cy, s = _u(x, 0, 1), _u(x, 0, H / W), _u(x, sig_lo, sig_hi)
    return torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s ** 2))


def _boxes(x, n, hlo, hhi, wlo, whi):
    B, _, H, W = x.shape
    m = torch.zeros(B, 1, H, W, dtype=torch.bool, device=x.device)
    Y = torch.arange(H, device=x.device).view(1, 1, H, 1); X = torch.arange(W, device=x.device).view(1, 1, 1, W)
    for _ in range(n):
        h, w = _u(x, hlo, hhi) * H, _u(x, wlo, whi) * W
        y0, x0 = torch.rand(B, 1, 1, 1, device=x.device) * (H - h), torch.rand(B, 1, 1, 1, device=x.device) * (W - w)
        m |= (Y >= y0) & (Y < y0 + h) & (X >= x0) & (X < x0 + w)
    return m


def hflip(x):
    return torch.where(torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)


def weather(x):
    B, _, H, W = x.shape
    a = _u(x, 0.1, 0.35) * _p(x, 0.3); x = x * (1 - a) + 0.85 * a
    th = _u(x, 0, 2 * math.pi); X = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W); Y = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1)
    edge = torch.sigmoid(8 * (X * th.cos() + Y * th.sin() - _u(x, -0.4, 0.4)))
    x = x * (1 - _p(x, 0.3) * _u(x, 0.3, 0.6) * edge)
    tint = torch.tensor([1.0, 0.9, 0.7], device=x.device).view(1, 3, 1, 1)
    x = x + _p(x, 0.3) * _u(x, 0.3, 0.8) * _blob(x, 0.05, 0.2) * tint
    dots = (torch.rand(B, 1, H, W, device=x.device) < 0.002).float()
    x = x + _p(x, 0.3) * 0.5 * _conv(dots.expand(B, 3, H, W).contiguous(), _line_k(math.radians(100 + 10 * float(torch.rand(1))), 9) * 9).clamp(0, 1)
    dots = (torch.rand(B, 1, H, W, device=x.device) < 0.003).float()
    x = x + _p(x, 0.3) * 0.8 * _conv(dots.expand(B, 3, H, W).contiguous(), _gauss_k(0.8, 3))
    return x.clamp(0, 1)


def hiding(x):
    fill = torch.rand(x.shape[0], 3, 1, 1, device=x.device)
    m = _boxes(x, 1, 0.15, 0.6, 0.1, 0.4) & (_p(x, 0.5) > 0); x = torch.where(m, fill.expand_as(x), x)
    m = _boxes(x, 2, 0.2, 0.3, 0.12, 0.17) & (_p(x, 0.5) > 0); x = torch.where(m, torch.full_like(x, 0.5), x)
    B, _, H, W = x.shape; unit = int(np.random.randint(32, 57))
    cells = (torch.rand(B, 1, math.ceil(H / unit), math.ceil(W / unit), device=x.device) < 0.3).float()
    m = (F.interpolate(cells, size=(H, W), mode="nearest") > 0) & (_p(x, 0.5) > 0); x = torch.where(m, torch.full_like(x, 0.5), x)
    m = _boxes(x, 10, 0.05, 0.14, 0.03, 0.08) & (_p(x, 0.5) > 0); x = torch.where(m, torch.full_like(x, 0.5), x)
    return x


def augment(x):
    """x float (B, 3, H, W) dalam [0, 1]: hflip, lalu weather, lalu hide."""
    return hiding(weather(hflip(x).clamp(0, 1))).clamp(0, 1)

# %% [markdown]
# ### Frame dalam format test
# Frame video train dibaca setiap frame ke-2 (15 frame per detik), diubah ke 640x360, lalu di-JPEG kualitas 90 seperti frame test, dan disimpan sebagai bytes JPEG di RAM. Label 8 aksi setiap frame mengikuti waktu frame itu.

# %%
def read_video(path, step=2, keep=None):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; out, i = [], 0
    while cap.grab():
        if (keep is None and i % step == 0) or (keep is not None and i in keep):
            ok, img = cap.retrieve()
            if ok:
                img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                out.append((i, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()))
        i += 1
    cap.release()
    return out, fps


def load_frames(table, step=2):
    jpegs, rows_ = [], []
    with ThreadPoolExecutor(4) as pool:
        for (frames, fps), r in zip(pool.map(lambda p: read_video(p, step), table["path"]), table.itertuples()):
            for i, b in frames:
                jpegs.append(b); rows_.append((r.video, i, i / fps, ACTIONS.index(r.action), r.start))
    meta = pd.DataFrame(rows_, columns=["video", "frame", "sec", "action_id", "start"])
    meta["y"] = [action_label(a, s, t) for a, s, t in zip(meta["action_id"], meta["start"], meta["sec"])]
    return jpegs, meta


def decode(jpegs, idx):
    arr = [cv2.cvtColor(cv2.resize(cv2.imdecode(np.frombuffer(jpegs[i], np.uint8), cv2.IMREAD_COLOR), (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in idx]
    return torch.from_numpy(np.stack(arr))

# %% [markdown]
# ### Model dan training
# Blok 1 sampai 32-K dibekukan, K blok teratas dan norm akhir dilatih bersama kepala 8 aksi. Resep: 2 epoch, batch 16, AdamW (learning rate 2e-5 untuk blok, 1e-3 untuk kepala), warmup lalu cosine, bobot kelas, label smoothing 0.1, dan frame menulis dikurangi menjadi sepertiga supaya kelas seimbang. Weights akhir adalah rata-rata (EMA) dari kira-kira 20% step terakhir, yang sedikit lebih stabil daripada weights step terakhir.

# %%
def finetune(tag, K, epochs, use_aug, holdout_fold=None, bs=16, lr_blocks=2e-5, lr_head=1e-3, wd=0.05, ema_frac=0.2):
    torch.manual_seed(SEED); np.random.seed(SEED)
    table = train[train["fold"] != holdout_fold] if holdout_fold is not None else train
    jpegs, meta = load_frames(table)
    base = timm.create_model(FT_MODEL, pretrained=True, num_classes=0, img_size=IMG_HW).to(DEVICE).eval()
    mean = torch.tensor(base.pretrained_cfg["mean"], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor(base.pretrained_cfg["std"], device=DEVICE).view(1, 3, 1, 1)
    embed, npre, nf = base.embed_dim, base.num_prefix_tokens, 32 - K
    amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    for p in base.parameters():
        p.requires_grad_(False)
    blocks = nn.ModuleList(base.blocks[nf:])
    params = list(blocks.parameters()) + list(base.norm.parameters())
    for p in params:
        p.requires_grad_(True)
    head = nn.Sequential(nn.BatchNorm1d(2 * embed, affine=False), nn.Dropout(0.2), nn.Linear(2 * embed, len(ACTIONS))).to(DEVICE)

    def forward(x, training):
        with torch.no_grad(), torch.autocast(DEVICE, dtype=amp):
            t = base.patch_embed(x); t, rope = base._pos_embed(t); t = base.norm_pre(t)
            for b in base.blocks[:nf]:
                t = b(t, rope=rope)
        with torch.autocast(DEVICE, dtype=amp):
            for b in blocks:
                t = checkpoint(b, t, rope=rope, use_reentrant=False) if training else b(t, rope=rope)
            t = base.norm(t)
            f = torch.cat([t[:, 0], t[:, npre:].mean(1)], 1)
        return head(f.float())

    y_np = meta["y"].values; tr_idx = np.where(y_np >= 0)[0]; y_gpu = torch.tensor(y_np, device=DEVICE)

    def make_order():
        wr, act = tr_idx[y_np[tr_idx] == WRITE], tr_idx[y_np[tr_idx] != WRITE]
        return np.random.permutation(np.r_[act, np.random.choice(wr, len(wr) // 3, replace=False)])

    order0 = make_order(); cnt = np.bincount(y_np[order0], minlength=8)
    w = torch.tensor((cnt.sum() / (8 * cnt)) ** 0.5, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW([{"params": params, "lr": lr_blocks}, {"params": list(head.parameters()), "lr": lr_head}], weight_decay=wd)
    scaler = torch.amp.GradScaler(enabled=(amp == torch.float16))
    total = epochs * math.ceil(len(order0) / bs); warm = max(1, total // 20)
    lr_at = lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))
    ema_params = params + list(head.parameters()); ema = [p.detach().clone().float() for p in ema_params]
    step, t0 = 0, time.time()
    for ep in range(epochs):
        head.train(); order = order0 if ep == 0 else make_order()
        for s in range(0, len(order), bs):
            c = np.sort(order[s:s + bs])
            x = decode(jpegs, c).to(DEVICE).permute(0, 3, 1, 2).float().div(255)
            x = augment(x) if use_aug else x
            for g, lr in zip(opt.param_groups, (lr_blocks, lr_head)):
                g["lr"] = lr * lr_at(step)
            loss = F.cross_entropy(forward((x - mean) / std, True), y_gpu[torch.from_numpy(c).to(DEVICE)], weight=w, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ema_params, 1.0); scaler.step(opt); scaler.update(); step += 1
            d = min(1 - 1 / max(1.0, ema_frac * total), (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_mul_(ema, d); torch._foreach_add_(ema, [p.detach().float() for p in ema_params], alpha=1 - d)
            if step % 200 == 0:
                print(f"{tag} step {step}/{total} | loss {float(loss):.3f} | {(time.time() - t0) / 60:.0f} menit", flush=True)
    with torch.no_grad():
        for p, e in zip(ema_params, ema):
            p.copy_(e.to(p.dtype))
    torch.save({"K": K, "blocks": {nf + i: {k: v.half().cpu() for k, v in b.state_dict().items()} for i, b in enumerate(blocks)},
                "norm": {k: v.half().cpu() for k, v in base.norm.state_dict().items()}}, FT_DIR / f"{tag}_weights.pt")
    torch.save(head.state_dict(), FT_DIR / f"{tag}_head.pt")
    del base, blocks, head, opt, jpegs
    torch.cuda.empty_cache()


TRAIN_HERE = ["k20_15fps_aug_full"]  # model yang dilatih di notebook ini
FINETUNES = {  # tag: (K blok dilatih, epoch, augmentasi, fold held-out)
    "k12_15fps_aug_full": (12, 2, True, None),
    "k20_15fps_aug_full": (20, 2, True, None),
    "k12_15fps_fold0": (12, 1, False, 0),
}
for tag in TRAIN_HERE:
    K, epochs, use_aug, holdout = FINETUNES[tag]
    if (FT_DIR / f"{tag}_weights.pt").exists() and (FT_DIR / f"{tag}_head.pt").exists():
        print(tag, "sudah ada, training dilewati")
    else:
        finetune(tag, K, epochs, use_aug, holdout)

# %% [markdown]
# ### Inferensi model fine-tune
# Model yang sudah dilatih dimuat lagi: blok bawah DINOv3 yang frozen dijalankan sekali per frame, lalu blok teratas, norm, dan kepala dari weights hasil fine-tune. Model final memprediksi ke-30 frame setiap sequence test. Model acuan memprediksi frame ke-0 dan ke-15 setiap detik video fold 0, yang tidak pernah dilihatnya saat training; prediksi held-out ini menjadi acuan skala blend.

# %%
def load_finetuned(tag, K):
    base = timm.create_model(FT_MODEL, pretrained=True, num_classes=0, img_size=IMG_HW).to(DEVICE).eval()
    w = torch.load(FT_DIR / f"{tag}_weights.pt", weights_only=True)
    nf = 32 - K
    for i, b in enumerate(base.blocks[nf:]):
        b.load_state_dict({k: x.float() for k, x in w["blocks"][nf + i].items()})
    base.norm.load_state_dict({k: x.float() for k, x in w["norm"].items()})
    for b in base.blocks[:nf]:
        b.to(torch.bfloat16)
    h = torch.load(FT_DIR / f"{tag}_head.pt", weights_only=True, map_location="cpu")
    hp = [h[k].float().to(DEVICE) for k in ["0.running_mean", "0.running_var", "2.weight", "2.bias"]]
    mean = torch.tensor(base.pretrained_cfg["mean"], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor(base.pretrained_cfg["std"], device=DEVICE).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(frames):  # list of (224, 400, 3) RGB uint8 -> log-prob 8 aksi per frame
        out = []
        for s in range(0, len(frames), 32):
            x = torch.from_numpy(np.stack(frames[s:s + 32])).to(DEVICE).permute(0, 3, 1, 2).float().div(255)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                t = base.patch_embed((x - mean) / std); t, rope = base._pos_embed(t); t = base.norm_pre(t)
                for b in base.blocks:
                    t = b(t, rope=rope)
                t = base.norm(t)
                f = torch.cat([t[:, 0], t[:, base.num_prefix_tokens:].mean(1)], 1).float()
            out.append(torch.log_softmax(((f - hp[0]) / torch.sqrt(hp[1] + 1e-5)) @ hp[2].T + hp[3], 1).cpu().numpy())
        return np.concatenate(out)
    return predict


def read_test_sequence(seq):
    files = sorted((DATA / "test" / seq).glob("*.jpg"))
    assert len(files) == 30
    return [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for p in files]


for tag in TRAIN_HERE:
    K, _, _, holdout = FINETUNES[tag]
    if holdout is None and not (FT_DIR / f"{tag}_test_logp_ema.npy").exists():
        predict = load_finetuned(tag, K)
        logp = np.stack([predict(read_test_sequence(s)) for s in sub["id"]])
        np.save(FT_DIR / f"{tag}_test_logp_ema.npy", logp)
    if holdout is not None and not (FT_DIR / f"{tag}_val_logprobs.npy").exists():
        predict = load_finetuned(tag, K)
        val_rows, val_lp = [], []
        for r in train[train["fold"] == holdout].itertuples():
            frames, _ = read_video(r.path, keep=set(range(0, 100000, 15)))
            imgs = [cv2.cvtColor(cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for _, b in frames]
            val_lp.append(predict(imgs)); val_rows += [(r.video, i) for i, _ in frames]
        np.save(FT_DIR / f"{tag}_val_logprobs.npy", np.concatenate(val_lp))
        pd.DataFrame(val_rows, columns=["video", "frame"]).to_csv(FT_DIR / f"{tag}_val_meta.csv", index=False)

# %%
assert all((FT_DIR / f).exists() for f in ("k12_15fps_aug_full_test_logp_ema.npy", "k12_15fps_fold0_val_logprobs.npy")), "jalankan notebook 1 dulu"
cheat_prob = lambda lp: np.exp(lp[..., :4]).sum(-1)
ft_test = {tag: cheat_prob(np.load(FT_DIR / f"{tag}_test_logp_ema.npy")).mean(1) for tag in ("k12_15fps_aug_full", "k20_15fps_aug_full")}
ref_meta = pd.read_csv(FT_DIR / "k12_15fps_fold0_val_meta.csv")
ref_meta["second"] = ref_meta["frame"] // CLIP_LEN
ref_meta["p"] = cheat_prob(np.load(FT_DIR / "k12_15fps_fold0_val_logprobs.npy"))
ref_clip = clips.merge(ref_meta.groupby(["video", "second"], as_index=False)["p"].mean(), on=["video", "second"], how="left")["p"].values
holdout = (clips["fold"] == 0).values & ~np.isnan(ref_clip)
y_ref = y[holdout]
print("klip acuan fold 0:", int(holdout.sum()), "| AUC model acuan:", round(roc_auc_score(y_ref, ref_clip[holdout]), 4))
print("rata-rata skor cheating test, 12 blok:", ft_test["k12_15fps_aug_full"].mean().round(3), "| 20 blok:", ft_test["k20_15fps_aug_full"].mean().round(3))

# %% [markdown]
# # Classifier Models

# %% [markdown]
# ### Logistic Regression pada LeVJEPA + pose
# Fitur LeVJEPA sebuah klip diringkas menjadi mean (apa yang terlihat), token CLS, std, dan rata-rata selisih antar frame (seberapa banyak berubah), lalu digabung dengan ringkasan pose untuk satu Logistic Regression dengan regularisasi kuat (C = 0.001) karena jumlah fiturnya besar dibanding jumlah subjek. Prediksi held-out dihitung per fold, prediksi test memakai model yang dilatih pada semua klip train.

# %%
def lev_vector(a):
    f = a[:30].astype(np.float32)
    return np.concatenate([f.mean(0), a[30:].astype(np.float32).mean(0), f.std(0), np.abs(np.diff(f, axis=0)).mean(0)])


X_lev = np.hstack([np.stack([lev_vector(a) for a in lev_clips]), X_pose])
X_lev_test = np.hstack([np.stack([lev_vector(a) for a in lev_test]), X_pose_test])
make_lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000))
oof_lev = np.zeros(len(clips))
for fold in range(N_FOLDS):
    tr, va = (clips["fold"] != fold).values, (clips["fold"] == fold).values
    oof_lev[va] = make_lr().fit(X_lev[tr], y[tr]).predict_proba(X_lev[va])[:, 1]
test_lev = make_lr().fit(X_lev, y).predict_proba(X_lev_test)[:, 1]
print(f"LeVJEPA + pose | AUC held-out semua fold {roc_auc_score(y, oof_lev):.4f}")

# %% [markdown]
# ### Model sequence
# Model kecil yang membaca 30 frame klip secara berurutan, bukan hanya ringkasannya. Setiap frame diubah menjadi 128 angka (PCA), dikurangi rata-rata klipnya sendiri supaya yang tersisa hanya perubahan antar frame, lalu digabung dengan 19 sinyal pose dan sinyal optical flow frame itu (distandarkan dengan mean dan std train, dipotong di +-5).
# - BiGRU: membaca frame satu per satu ke depan dan ke belakang sambil mengingat yang sudah dilihat.
# - Transformer: setiap frame membandingkan dirinya dengan semua frame lain sekaligus.
#
# Setiap model dilatih 5 fold x 3 seed (25 epoch, AdamW, OneCycle, noise kecil pada input), prediksi test adalah rata-rata 15 model. Jika model sudah tersimpan, notebook langsung memuatnya dan hanya memprediksi test.

# %%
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


def build_prep(frames, flow_train, npc=128):
    """Scaler + PCA dari frame train, spread PCA, dan statistik normalisasi pose dan flow, semuanya hanya dari data train."""
    rng = np.random.default_rng(0)
    allf = np.concatenate(frames)
    sample = allf[rng.choice(len(allf), 60000, replace=False)]
    sc = StandardScaler().fit(sample)
    pca = PCA(npc, random_state=0, svd_solver="randomized").fit(sc.transform(sample))
    S = np.stack([pca.transform(sc.transform(c)) for c in frames]).astype(np.float32)
    P = pose_seq
    return dict(sc=sc, pca=pca, spread=S.reshape(-1, npc).std(0, keepdims=True), pose_mean=P.reshape(-1, P.shape[-1]).mean(0), pose_std=P.reshape(-1, P.shape[-1]).std(0) + 1e-6,
                flow_mean=flow_train.reshape(-1, flow_train.shape[-1]).mean(0), flow_std=flow_train.reshape(-1, flow_train.shape[-1]).std(0) + 1e-6), S


def make_sequences(prep, frames_arr, pose, flow, S=None):
    if S is None:
        n = len(frames_arr)
        S = prep["pca"].transform(prep["sc"].transform(frames_arr.reshape(-1, frames_arr.shape[-1]))).reshape(n, CLIP_LEN, -1).astype(np.float32)
    S = S / prep["spread"]
    P = np.clip((pose - prep["pose_mean"]) / prep["pose_std"], -5, 5)
    P = np.concatenate([P, np.clip((flow - prep["flow_mean"]) / prep["flow_std"], -5, 5)], 2).astype(np.float32)
    S = S - S.mean(1, keepdims=True)
    return np.concatenate([S, P], 2).astype(np.float32)


def fit(Net, n_out, X_tr, y_tr, seed, epochs=25):
    torch.manual_seed(seed)
    m = Net(X_tr.shape[2], n_out).to(DEVICE); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    n = len(X_tr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((n + 127) // 128))
    X = torch.tensor(X_tr, device=DEVICE); Y = torch.tensor(y_tr, dtype=torch.float32 if n_out == 1 else torch.long, device=DEVICE)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 128):
            b = perm[i:i + 128]; out = m(X[b] + 0.1 * torch.randn_like(X[b]))
            loss = F.binary_cross_entropy_with_logits(out, Y[b]) if n_out == 1 else F.cross_entropy(out, Y[b], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m


def sequence_member(name, Net, n_out, frames, frames_test, version, aug_frames=None):
    """Melatih (atau memuat) satu model sequence: 5 fold x 3 seed. Mengembalikan prediksi held-out semua klip train dan prediksi test."""
    d = SEQ_DIR / name
    flow_train, flow_test = flow_raw[version]
    if (d / "state_dicts.pt").exists():
        prep = pickle.load(open(d / "prep.pkl", "rb"))
        X_test = make_sequences(prep, frames_test, pose_seq_test, flow_test)
        states = torch.load(d / "state_dicts.pt", weights_only=True)
        te = []
        for fold in range(N_FOLDS):
            preds = []
            for seed in range(3):
                m = Net(prep["nin"], n_out).to(DEVICE); m.load_state_dict(states[fold * 3 + seed]); m.eval()
                with torch.no_grad():
                    preds.append(to_prob(m, torch.tensor(X_test, device=DEVICE)).cpu().numpy())
            te.append(np.mean(preds, 0))
        return np.load(d / "oof.npy"), np.mean(te, 0)
    prep, S = build_prep(frames, flow_train)
    X = make_sequences(prep, None, pose_seq, flow_train, S=S)
    X_test = make_sequences(prep, frames_test, pose_seq_test, flow_test)
    X_aug = None if aug_frames is None else make_sequences(prep, aug_frames, pose_seq, flow_train)
    target = y if n_out == 1 else y8
    oof, te, states = np.zeros(len(clips)), [], []
    for fold in range(N_FOLDS):
        tr, va = (clips["fold"] != fold).values, (clips["fold"] == fold).values
        if n_out > 1:
            tr = tr & ok8
        X_tr, y_tr = X[tr], target[tr]
        if X_aug is not None:
            X_tr, y_tr = np.concatenate([X_tr, X_aug[tr]]), np.concatenate([y_tr, target[tr]])
        preds = []
        for seed in range(3):
            m = fit(Net, n_out, X_tr, y_tr, seed)
            states.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
            with torch.no_grad():
                preds.append([to_prob(m, torch.tensor(p, device=DEVICE)).cpu().numpy() for p in (X[va], X_test)])
        oof[va] = np.mean([p[0] for p in preds], 0); te.append(np.mean([p[1] for p in preds], 0))
    d.mkdir(parents=True, exist_ok=True)
    prep["nin"] = X.shape[2]
    torch.save(states, d / "state_dicts.pt"); pickle.dump(prep, open(d / "prep.pkl", "wb")); np.save(d / "oof.npy", oof)
    return oof, np.mean(te, 0)

# %% [markdown]
# ### BiGRU dan Transformer pada DINOv3 + pose + flow
# Satu BiGRU dan satu Transformer untuk setiap versi flow, keluaran 2 kelas (normal atau cheating).

# %%
VNUM = {"v2": 2, "v3": 3, "v4": 4, "v5": 5, "v6": 6}
seq_members = {}
for version in FLOW_VERSIONS:
    for slot, Net, suffix in (("BiGRU DINOv3", GRUNet, "gru_dyn"), ("Transformer DINOv3", TfNet, "transformer_dyn")):
        name = f"F{VNUM[version]}L3_{suffix}"
        seq_members[(slot, version)] = sequence_member(name, Net, 1, dino_clips, test_dino, version)
        print(f"{slot} + flow {version} | AUC held-out semua fold {roc_auc_score(y, seq_members[(slot, version)][0]):.4f}")

# %% [markdown]
# ### Transformer pada LeVJEPA + pose + flow
# Model sequence yang sama pada 30 vektor LeVJEPA per frame + pose + flow, dengan keluaran 8 aksi (skor cheating = jumlah probabilitas 4 aksi cheating) dan dilatih pada klip asli ditambah salinan augmentasinya. Salinan augmentasi diproyeksikan dengan scaler dan PCA dari klip asli dan memakai pose + flow klip aslinya.

# %%
lev_frames = [a[:CLIP_LEN].astype(np.float32) for a in lev_clips]
lev_frames_test = lev_test[:, :CLIP_LEN].astype(np.float32)
lev_frames_aug = np.asarray(lev_aug[:, :CLIP_LEN], dtype=np.float32)
for version in FLOW_VERSIONS:
    name = f"F{VNUM[version]}L58_old_lev_transformer"
    seq_members[("Transformer LeVJEPA 8 aksi", version)] = sequence_member(name, TfNet, 8, lev_frames, lev_frames_test, version, aug_frames=lev_frames_aug)
    print(f"Transformer LeVJEPA 8 aksi + flow {version} | AUC held-out semua fold {roc_auc_score(y, seq_members[('Transformer LeVJEPA 8 aksi', version)][0]):.4f}")

# %% [markdown]
# # Blend

# %% [markdown]
# ### Rank dan bobot
# Probabilitas setiap model diubah menjadi rank, yaitu posisinya di antara prediksi held-out train model itu sendiri, supaya skala semua model sama. Model fine-tune final dilatih pada semua data dan tidak punya prediksi held-out, jadi keduanya memakai acuan model fine-tune yang tidak melihat fold 0; acuan semua model adalah klip fold 0 itu.
#
# Bobot: DINOv3 + fine-tuned head 12 blok 2, DINOv3 + fine-tuned head 20 blok 2, Logistic Regression LeVJEPA + pose 1, dan tiga slot model sequence (BiGRU DINOv3, Transformer DINOv3, Transformer LeVJEPA 8 aksi) dengan bobot 1 per slot yang dibagi antar versi flow: v2 0.2, v3 0.2, v4 0.4, v5 0.1, v6 0.1. Total bobot 8. Model fine-tune mendapat bobot terbesar karena paling kuat sendirian, dan setiap versi flow dibagi rata dalam satu slot karena kekuatannya hampir sama sehingga campuran yang lebar lebih stabil daripada satu versi.

# %%
rank = lambda p, ref: np.searchsorted(np.sort(ref), p) / len(ref)
members = {
    "DINOv3 + fine-tuned head 12 blok": (ref_clip[holdout], ft_test["k12_15fps_aug_full"], 2.0),
    "DINOv3 + fine-tuned head 20 blok": (ref_clip[holdout], ft_test["k20_15fps_aug_full"], 2.0),
    "LeVJEPA + pose LR": (oof_lev[holdout], test_lev, 1.0),
}
for (slot, version), (oof, test) in seq_members.items():
    members[f"{slot} + flow {version}"] = (oof[holdout], test, FLOW_VERSIONS[version])
names = list(members)
WEIGHTS = np.array([members[n][2] for n in names])
oof_rank = np.stack([rank(members[n][0], members[n][0]) for n in names])
test_rank = np.stack([rank(members[n][1], members[n][0]) for n in names])
blend_oof = (WEIGHTS[:, None] * oof_rank).sum(0) / WEIGHTS.sum()
print(len(names), "model | total bobot", WEIGHTS.sum().round(3))
print(f"blend held-out fold 0 | F1-Macro @ {THRESHOLD}: {f1_score(y_ref, blend_oof > THRESHOLD, average='macro'):.4f} | AUC: {roc_auc_score(y_ref, blend_oof):.4f}")

# %% [markdown]
# ### Skor tiap model
# AUC dan F1-Macro (pada threshold terbaiknya sendiri) setiap model pada klip held-out fold 0, dibandingkan dengan blend.

# %%
thresholds = np.round(np.arange(0.3, 0.96, 0.025), 3)
scores = {n: (roc_auc_score(y_ref, oof_rank[i]), max(f1_score(y_ref, oof_rank[i] > t, average="macro") for t in thresholds)) for i, n in enumerate(names)}
scores["blend"] = (roc_auc_score(y_ref, blend_oof), max(f1_score(y_ref, blend_oof > t, average="macro") for t in thresholds))
pd.DataFrame(scores, index=["AUC", "F1-Macro terbaik"]).T.round(4)

# %% [markdown]
# ### Threshold
# F1-Macro held-out blend pada berbagai threshold. Kurvanya datar di sekitar threshold 0.68 yang dipakai (garis putus-putus), jadi hasilnya tidak sensitif terhadap pilihan threshold yang tepat.

# %%
curve = pd.Series({t: f1_score(y_ref, blend_oof > t, average="macro") for t in thresholds}, name="F1-Macro")
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(curve.index, curve.values, marker="o")
ax.axvline(THRESHOLD, color="gray", linestyle="--")
ax.set_xlabel("threshold rank blend")
ax.set_ylabel("F1-Macro held-out")
plt.show()

# %% [markdown]
# # Submission
# Setiap sequence test diberi skor oleh semua model di atas, hanya dari 30 frame sequence itu sendiri, lalu rank-nya dibandingkan dengan prediksi held-out train. Tidak ada informasi dari sequence test lain yang dipakai.

# %%
blend_test = (WEIGHTS[:, None] * test_rank).sum(0) / WEIGHTS.sum()
submission = pd.DataFrame({"id": sub["id"], "label": (blend_test > THRESHOLD).astype(int)})
submission.to_csv("submission.csv", index=False)
print("porsi sequence cheating:", submission["label"].mean().round(3), "| jumlah sequence:", len(submission))
submission.head()

# %% [markdown]
# # Kesimpulan
# - Model akhir adalah blend rank dari DINOv3 ViT-H+ + fine-tuned head (12 dan 20 blok), Logistic Regression LeVJEPA + pose, dan 15 model sequence (BiGRU dan Transformer pada DINOv3 atau LeVJEPA + pose + lima versi optical flow), dengan threshold 0.68.
# - Fine-tune DINOv3 dengan augmentasi hide + weather + hflip adalah komponen terkuat; augmentasi menaikkan AUC held-out dari 0.8495 menjadi 0.8866.
# - Sinyal gerak dari optical flow (terutama crop detail kepala dan pergelangan tangan) menambah informasi yang tidak tertangkap oleh fitur gambar per frame.
# - Keterbatasan: model fine-tune final dilatih pada semua data sehingga skala rank-nya memakai model acuan fold 0, dan label per detik bergantung pada waktu mulai aksi yang dibaca manual.
