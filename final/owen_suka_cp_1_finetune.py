# %% [markdown]
# <hr>
# <br>
# <h1 style="font-family:verdana; font-size:26px"><center>Data Slayer 4.0: Exam Cheating Detection</center></h1>
# <h3 style="font-family:verdana; font-size:14px; color:gray"><center>Klasifikasi klip ujian 1 detik (normal atau cheating) dengan DINOv3 ViT-H+ yang di-fine-tune, LeVJEPA, pose, optical flow, dan blend rank</center></h3>
# <h3 style="font-family:verdana; font-size:14px; color:gray"><center>Notebook 1 dari 2: fine-tune DINOv3 ViT-H+ (12 blok) dan model acuan fold 0</center></h3>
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
# Model akhir adalah blend rank dari DINOv3 ViT-H+ + fine-tuned head (12 dan 20 blok teratas dilatih), Logistic Regression LeVJEPA + pose, dan 15 model sequence (BiGRU dan Transformer pada DINOv3 atau LeVJEPA + pose + optical flow), dengan threshold 0.68.
# Fine-tune DINOv3 adalah bagian terberat, jadi pipeline dibagi menjadi dua notebook supaya setiap notebook selesai dalam satu sesi 12 jam:
# - **Notebook 1 (ini)**: fine-tune DINOv3 ViT-H+ dengan 12 blok teratas dilatih pada semua video train, fine-tune model acuan yang tidak melihat fold 0, lalu inferensi keduanya.
# - **Notebook 2**: fine-tune DINOv3 ViT-H+ dengan 20 blok teratas dilatih, model LeVJEPA dan model sequence, blend, dan file submission.
#
# Semua model disimpan di folder models dan dibaca oleh notebook 2. Jika weights sudah ada, training dilewati.

# %% [markdown]
# ---

# %% [markdown]
# ### Alur Kerja
# 1. Pendahuluan: latar belakang, task, pendekatan, dan alur kerja.
# 2. Sinkronisasi versi modules dan libraries: mengunci versi library.
# 3. Import modules dan libraries: library, konfigurasi, dan lokasi model.
# 4. Import datasets: daftar video train, sequence test, dan waktu mulai aksi.
# 5. EDA: kapan aksi cheating dimulai di video train.
# 6. Aggregate: label 8 aksi dan pembagian fold per subjek.
# 7. Fine-tuning DINOv3: augmentasi, frame format test, fine-tune 12 blok teratas dan model acuan fold 0, lalu inferensi test dan held-out.
# 8. Kesimpulan.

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
# Video train diberi fold per subjek dan label 8 aksi per waktu, yang dipakai fine-tune untuk memberi label setiap frame.

# %% [markdown]
# ### Pembagian fold per subjek
# Semua video dari satu subjek berada di fold yang sama, sehingga skor validasi mengukur kemampuan model pada orang yang belum pernah dilihat. Model acuan dilatih tanpa fold 0, lalu memprediksi video fold 0.

# %%
videos = train[["video", "subject", "action"]].copy()
videos["fold"] = -1
splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for fold, (_, val_idx) in enumerate(splitter.split(videos, videos["action"], videos["subject"])):
    videos.loc[val_idx, "fold"] = fold
train["fold"] = train["video"].map(videos.set_index("video")["fold"])
train.groupby("fold").agg(subjek=("subject", "nunique"), video=("video", "count"), cheating=("label", "mean")).round(3)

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


TRAIN_HERE = ["k12_15fps_aug_full", "k12_15fps_fold0"]  # model yang dilatih di notebook ini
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
for p in sorted(FT_DIR.glob("k12_*")):
    print(f"{p.name:45s} {p.stat().st_size / 1e6:8.1f} MB")

# %% [markdown]
# # Kesimpulan
# - Notebook ini menghasilkan DINOv3 ViT-H+ + fine-tuned head dengan 12 blok teratas dilatih pada semua video train (augmentasi hide + weather + hflip, EMA) beserta prediksi ke-30 frame setiap sequence test.
# - Model acuan yang tidak melihat fold 0 memberi prediksi held-out fold 0, yang dipakai notebook 2 sebagai acuan skala blend.
# - Semua file tersimpan di folder models dan menjadi masukan notebook 2.

