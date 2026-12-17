# Clip fine-tunes of DINOv3 ViT-H+ that see SEVERAL frames at once (fold-0 screens for two temporal ideas from the literature):
#   MODE=tokshift  Token Shift (TokShift, ACM MM 2021 / TSM): the top K blocks are trained as in B, and inside each of them 1/8 of the channels of every token are shifted one
#                  frame forward and 1/8 one frame back before the attention (residual shift: only the attention branch sees the shifted tokens, the skip path keeps the frame's own).
#                  Zero new parameters.
#   MODE=adapter   ST-Adapter (NeurIPS 2022): ALL 32 blocks frozen; in front of each of the top NA blocks a small adapter on the patch tokens: down 1280->128, depthwise 3D conv
#                  (time 3 x 3 x 3) over (frames, 14, 25), up 128->1280 (zero init), added to the tokens. Trained: adapters, final norm, head.
# Input per sample = T frames of one half second (cache train_frames_clip<T>_g<G>.npy from ft2_frames_clip.py: frames f, f+G, ...), the label of row f (B's frame labels),
# the same random augmentation on all T frames of a sample (hide + weather + hflip by default). Logits = mean over the T frames, cross-entropy with B's class weights.
# Saves held-out rows (np.c_[row, log of the mean frame probability]) like ft2_train.py and the test log-probs of every test sequence (windows s, s+G, ... for s = 0, 2, ..., 30-1-(T-1)G).
# usage (from leon/): python scripts/ft2_clip_train.py      env MODE, FT_OUT, K (12), NA (12), T (4), G (4), EPOCHS (2), FOLD (0), AUG
import sys, time, math, os
from pathlib import Path
import cv2, numpy as np, pandas as pd, timm, torch, torch.nn as nn, torch.nn.functional as F
import bitsandbytes as bnb
import ft2_augs
from torch.utils.checkpoint import checkpoint
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "cache/ft_frames_testfmt"
MODE, K, NA, T, G = os.environ.get("MODE", "tokshift"), int(os.environ.get("K", 12)), int(os.environ.get("NA", 12)), int(os.environ.get("T", 4)), int(os.environ.get("G", 4))
EPOCHS, FOLD, SEED = int(os.environ.get("EPOCHS", 2)), int(os.environ.get("FOLD", 0)), 42
OUT = ROOT / "cache/ft2" / os.environ.get("FT_OUT", f"clip_{MODE}"); OUT.mkdir(parents=True, exist_ok=True)
IMG_HW, DEVICE, BS = (224, 400), "cuda", 4                                  # 4 samples x T frames per step
LR_BLOCKS, LR_HEAD, LR_AD, WD = 2e-5, 1e-3, 5e-4, 0.05
OPS = ft2_augs.parse(os.environ.get("AUG", "hide+weather+hflip"))
ACTIONS = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch", "Checking_Smartwatch", "Looking_Around", "Thinking", "Writing_Answers"]
WRITE = ACTIONS.index("Writing_Answers")

# ---- train table, folds and frame labels exactly as in ft2_train.py
rows = []
for path in sorted((ROOT / "data").glob("train/*/*/*.MOV")):
    view, action = path.stem.split("_", 1)
    rows.append({"video": f"{path.parent.parent.name}/{path.parent.name}/{path.stem}", "subject": int(path.parent.name.split("_")[1]), "view": view, "action": action})
train = pd.DataFrame(rows); train["action_id"] = train["action"].map(ACTIONS.index); train["fold"] = -1
for fold, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(train, train["action_id"], train["subject"])):
    train.loc[va, "fold"] = fold
eye = pd.read_csv(ROOT / "leon/train_action_start_eye_all.csv").set_index("video")["start_eye"]
train["start"] = [eye.get(v.replace("/side_", "/front_"), np.nan) + (0.5 if vw == "side" else 0.0) for v, vw in zip(train.video, train.view)]
meta = pd.read_csv(FR / "train_meta.csv").merge(train[["video", "fold", "action_id", "start"]], on="video", how="left")
assert meta["fold"].notna().all() and (meta["row"].values == np.arange(len(meta))).all()


def frame_labels(df):
    lab = np.full(len(df), -1)
    for i, (a, s, t) in enumerate(zip(df.action_id, df.start, df.sec)):
        if a == WRITE: lab[i] = WRITE
        elif not np.isnan(s): lab[i] = a if t >= s + 0.5 else (WRITE if t < s - 0.5 else -1)
        else: lab[i] = a if t >= 9.75 else (WRITE if t < 4.25 else -1)
    return lab


meta["y"] = frame_labels(meta)
FRAMES = np.load(FR / f"train_frames_clip{T}_g{G}.npy", mmap_mode="r")
print(f"MODE {MODE} | K {K} | NA {NA} | T {T} G {G} | rows {len(meta)} | aug {OPS}", flush=True)


class Shift(nn.Module):                     # wraps norm1 of a block: shifts 1/8 of the channels forward and 1/8 back in time, then the original norm
    def __init__(self, norm):
        super().__init__(); self.norm = norm

    def forward(self, x):
        n, L, C = x.shape; f = C // 8; x5 = x.view(n // T, T, L, C); o = x5.clone()
        o[:, 1:, :, :f] = x5[:, :-1, :, :f]; o[:, 0, :, :f] = 0
        o[:, :-1, :, f:2 * f] = x5[:, 1:, :, f:2 * f]; o[:, -1, :, f:2 * f] = 0
        return self.norm(o.view(n, L, C))


class Adapter(nn.Module):                   # ST-Adapter on the patch tokens, zero-initialised output
    def __init__(self, C, npre, gh, gw, r=128):
        super().__init__(); self.npre, self.gh, self.gw = npre, gh, gw
        self.down, self.up = nn.Linear(C, r), nn.Linear(r, C); self.conv = nn.Conv3d(r, r, 3, padding=1, groups=r)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        n, L, C = x.shape; p = self.down(x[:, self.npre:])
        p = p.view(n // T, T, self.gh, self.gw, -1).permute(0, 4, 1, 2, 3)
        p = self.conv(p).permute(0, 2, 3, 4, 1).reshape(n, self.gh * self.gw, -1)
        return torch.cat([x[:, :self.npre], x[:, self.npre:] + self.up(F.gelu(p))], 1)


class Net(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base; E = base.embed_dim; self.npre = base.num_prefix_tokens
        self.ntrain = K if MODE == "tokshift" else 0
        self.nfrozen = 32 - (K if MODE == "tokshift" else NA)                     # blocks run without grad below this index
        self.head = nn.Sequential(nn.BatchNorm1d(2 * E, affine=False), nn.Dropout(0.2), nn.Linear(2 * E, len(ACTIONS)))
        for p in base.parameters(): p.requires_grad_(False)
        if MODE == "tokshift":
            for b in base.blocks[self.nfrozen:]:
                b.norm1 = Shift(b.norm1)
                for p in b.parameters(): p.requires_grad_(True)
            self.adapters = nn.ModuleList()
        else:
            self.adapters = nn.ModuleList([Adapter(E, self.npre, IMG_HW[0] // 16, IMG_HW[1] // 16) for _ in range(NA)])
            for b in base.blocks[self.nfrozen:]: b.to(torch.bfloat16)
        for p in base.norm.parameters(): p.requires_grad_(True)
        for b in base.blocks[:self.nfrozen]: b.to(torch.bfloat16)

    def forward(self, x):                   # x (n*T, 3, H, W) sample-major -> logits (n, 8) = mean of the frame logits
        base = self.base
        with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
            t = base.patch_embed(x); t, rope = base._pos_embed(t); t = base.norm_pre(t)
            for b in base.blocks[:self.nfrozen]: t = b(t, rope=rope)
        t = t.detach()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            for i, b in enumerate(base.blocks[self.nfrozen:]):
                if MODE == "adapter":
                    t = checkpoint(lambda u, a=self.adapters[i], bb=b: bb(a(u), rope=rope), t, use_reentrant=False) if self.training else b(self.adapters[i](t), rope=rope)
                else:
                    t = checkpoint(b, t, rope=rope, use_reentrant=False) if self.training else b(t, rope=rope)
            t = base.norm(t); f = torch.cat([t[:, 0], t[:, self.npre:].mean(1)], 1).float()
        lo = self.head(f)
        return lo.view(-1, T, lo.shape[-1]).mean(1), lo


def to_x(raw):                              # uint8 (n, T, H, W, 3) numpy -> float (n*T, 3, H, W) in [0, 1] on the GPU
    return torch.from_numpy(raw).to(DEVICE).flatten(0, 1).permute(0, 3, 1, 2).float().div(255)


MEAN, STD = None, None


def augment_same(x, n):                     # the same random augmentation for all T frames of a sample: one seed, replayed per frame position
    x5 = x.view(n, T, *x.shape[1:]); seed = int(np.random.randint(1 << 30)); out = []
    for k in range(T):
        torch.manual_seed(seed); np.random.seed(seed); out.append(ft2_augs.augment(x5[:, k].contiguous(), None, OPS)[0])
    torch.manual_seed(seed + 1); np.random.seed(seed + 1)
    return torch.stack(out, 1).flatten(0, 1)


@torch.no_grad()
def predict_rows(m, idx):
    m.eval(); out = []
    for s in range(0, len(idx), 8):
        b = idx[s:s + 8]; _, lo = m((to_x(np.stack([FRAMES[i] for i in b])) - MEAN) / STD)
        out.append(torch.log(F.softmax(lo.float(), 1).view(len(b), T, -1).mean(1)).cpu().numpy())
    return np.concatenate(out)


torch.manual_seed(SEED + FOLD); np.random.seed(SEED + FOLD)
base = timm.create_model("vit_huge_plus_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=IMG_HW).to(DEVICE).eval()
MEAN = torch.tensor(base.pretrained_cfg["mean"], device=DEVICE).view(1, 3, 1, 1); STD = torch.tensor(base.pretrained_cfg["std"], device=DEVICE).view(1, 3, 1, 1)
m = Net(base).to(DEVICE)
blocks_params = [p for b in base.blocks[m.nfrozen:] for p in b.parameters() if p.requires_grad] + list(base.norm.parameters())
print(f"trainable: blocks+norm {sum(p.numel() for p in blocks_params) / 1e6:.1f}M | adapters {sum(p.numel() for p in m.adapters.parameters()) / 1e6:.2f}M", flush=True)
opts = {p: bnb.optim.AdamW8bit([p], lr=LR_BLOCKS, weight_decay=WD) for p in blocks_params}
def hook(p):
    opts[p].step(); opts[p].zero_grad(set_to_none=True)
handles = [p.register_post_accumulate_grad_hook(hook) for p in blocks_params]
head_opt = torch.optim.AdamW([{"params": list(m.head.parameters()), "lr": LR_HEAD}] + ([{"params": list(m.adapters.parameters()), "lr": LR_AD}] if len(m.adapters) else []), weight_decay=WD)
ema_params = blocks_params + list(m.head.parameters()) + list(m.adapters.parameters()); ema = [p.detach().clone().float() for p in ema_params]

va = np.where((meta.fold == FOLD).values)[0]
tr = np.where((meta.fold != FOLD).values & (meta.y >= 0).values)[0]
y_all = torch.tensor(meta.y.values, device=DEVICE)
tr_write, tr_act = tr[meta.y.values[tr] == WRITE], tr[meta.y.values[tr] != WRITE]; n_write = len(tr_write) // 3
cnt = np.bincount(meta.y.values[tr_act], minlength=8); cnt[WRITE] = n_write; n_epoch = len(tr_act) + n_write
w = torch.tensor((cnt.sum() / (8 * cnt)) ** 0.5, dtype=torch.float32, device=DEVICE)
steps = EPOCHS * math.ceil(n_epoch / BS); warm = max(1, steps // 20)
lr_at = lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))
EMA_FRAC = 0.2
t0, step = time.time(), 0
from concurrent.futures import ThreadPoolExecutor
pool = ThreadPoolExecutor(2)
for ep in range(EPOCHS):
    m.train(); base.blocks[:m.nfrozen].eval()
    if MODE == "adapter": base.blocks.eval()
    perm = np.random.permutation(np.r_[tr_act, np.random.choice(tr_write, n_write, replace=False)])
    chunks = [np.sort(perm[s:s + BS]) for s in range(0, len(perm), BS)]
    fut = pool.submit(lambda c: np.stack([FRAMES[i] for i in c]), chunks[0]); tot = 0.0
    for k, b in enumerate(chunks):
        raw = fut.result()
        if k + 1 < len(chunks): fut = pool.submit(lambda c: np.stack([FRAMES[i] for i in c]), chunks[k + 1])
        f = lr_at(step)
        for o in opts.values(): o.param_groups[0]["lr"] = LR_BLOCKS * f
        head_opt.param_groups[0]["lr"] = LR_HEAD * f
        if len(head_opt.param_groups) > 1: head_opt.param_groups[1]["lr"] = LR_AD * f
        x = to_x(raw)
        if OPS: x = augment_same(x, len(b))
        lo, _ = m((x - MEAN) / STD)
        loss = F.cross_entropy(lo, y_all[torch.from_numpy(b).to(DEVICE)], weight=w, label_smoothing=0.1)
        head_opt.zero_grad(set_to_none=True); loss.backward(); head_opt.step()
        step += 1; tot += loss.item() * len(b)
        d = min(1 - 1 / max(1.0, EMA_FRAC * steps), (1 + step) / (10 + step))
        with torch.no_grad(): torch._foreach_mul_(ema, d); torch._foreach_add_(ema, [p.detach().float() for p in ema_params], alpha=1 - d)
        if step % 200 == 0:
            print(f"  step {step}/{steps} loss {loss.item():.3f} | {time.time() - t0:.0f}s | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    print(f"epoch {ep} loss {tot / len(perm):.4f} | {time.time() - t0:.0f}s", flush=True)
for h in handles: h.remove()
with torch.no_grad():                       # predict with the averaged (EMA) weights, as the Kaggle B
    for p, e in zip(ema_params, ema): p.copy_(e.to(p.dtype))
pv = predict_rows(m, va); yv = meta.y.values[va]; ok = yv >= 0
print(f"held-out frame accuracy {(pv.argmax(1)[ok] == yv[ok]).mean():.4f} | {time.time() - t0:.0f}s", flush=True)
np.save(OUT / f"f{FOLD}_val.npy", np.c_[va, pv])

# ---- test: windows of T frames (s, s+G, ...) for s = 0, 2, ..., the last start that fits in 30 frames; sequence log-probs per window
ids = pd.read_csv(ROOT / "data/sample_submission.csv")["id"].astype(str).tolist()
starts = list(range(0, 30 - (T - 1) * G, 2))


def read_seq(seq):
    files = sorted((ROOT / "data/test" / seq).glob("*.jpg")); assert len(files) == 30
    g = [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (IMG_HW[1], IMG_HW[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for p in files]
    return np.stack([np.stack([g[s + k * G] for k in range(T)]) for s in starts])


res = []; t1 = time.time(); m.eval()
with torch.no_grad():
    for c in range(0, len(ids), 8):
        wins = list(pool.map(read_seq, ids[c:c + 8])); arr = np.concatenate(wins)             # (n_seq * n_win, T, H, W, 3)
        out = []
        for s in range(0, len(arr), 8):
            _, lo = m((to_x(arr[s:s + 8]) - MEAN) / STD); out.append(F.log_softmax(lo.float(), 1).view(-1, T, 8).cpu().numpy())
        res.append(np.concatenate(out).reshape(len(wins), len(starts), T, 8))
        if c % 160 == 0: print(f"test {c}/{len(ids)} | {time.time() - t1:.0f}s", flush=True)
lp = np.concatenate(res); np.save(OUT / f"f{FOLD}_test_logp.npy", lp)
print("test logp", lp.shape, "| mean cheat prob", float(np.exp(lp[..., :4]).sum(-1).mean()), "| done", flush=True)
torch.save({"mode": MODE, "K": K, "NA": NA, "T": T, "G": G, "blocks": {m.nfrozen + i: {k: v.half().cpu() for k, v in b.state_dict().items()} for i, b in enumerate(base.blocks[m.nfrozen:])} if MODE == "tokshift" else {},
            "adapters": {k: v.float().cpu() for k, v in m.adapters.state_dict().items()}, "norm": {k: v.half().cpu() for k, v in base.norm.state_dict().items()},
            "head": {k: v.float().cpu() for k, v in m.head.state_dict().items()}}, OUT / f"f{FOLD}_weights.pt")
print("saved", flush=True)
