"""Backgrounds, cover, photo crops and paper-style tables for the decorated deck.
Run from the repo root: MPLBACKEND=Agg python ppt/build/make_assets.py"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ppt" / "figures" / "deck"
PH = OUT / "photos"


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


# ---------------------------------------------------------------- content background: thin blue -> lavender -> pink
W, H = 2000, 1125
yy, xx = np.mgrid[0:H, 0:W]
t = ((xx / W) * 0.62 + (yy / H) * 0.38)[..., None]
c0, c1, c2 = hexrgb("E6F4FF"), hexrgb("F3EFFF"), hexrgb("FFEFF6")
img = np.where(t < 0.5, c0 + (c1 - c0) * (t / 0.5), c1 + (c2 - c1) * ((t - 0.5) / 0.5))
for cx, cy, r, col, a in [(0.92, 0.08, 0.45, "CFE6FF", 0.55), (0.05, 0.95, 0.5, "FFD9EC", 0.45)]:
    d = np.sqrt(((xx / W - cx) * 16 / 9) ** 2 + (yy / H - cy) ** 2)
    m = (np.clip(1 - d / r, 0, 1) ** 2 * a)[..., None]
    img = img * (1 - m) + hexrgb(col) * m
Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(OUT / "bg_content.png")

# ---------------------------------------------------------------- dark background for cover band, closing and dividers
c0, c1 = hexrgb("161C4E"), hexrgb("4A2F7E")
t = ((xx / W) * 0.7 + (yy / H) * 0.3)[..., None]
img = c0 + (c1 - c0) * t
for cx, cy, r, col, a in [(0.85, 0.15, 0.6, "E07BB9", 0.35), (0.1, 0.9, 0.6, "79AEE5", 0.28)]:
    d = np.sqrt(((xx / W - cx) * 16 / 9) ** 2 + (yy / H - cy) ** 2)
    m = (np.clip(1 - d / r, 0, 1) ** 2 * a)[..., None]
    img = img * (1 - m) + hexrgb(col) * m
Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(OUT / "bg_dark.png")

# ---------------------------------------------------------------- cover: dark gradient on the left, photo on the right with a soft edge
ph = Image.open(PH / "cover.jpg").convert("RGB")  # 2400 x 1600, the student sits in the left-centre
pw, phh = ph.size
reg = ph.crop((int(pw * 0.08), int(phh * 0.02), int(pw * 0.08) + int(phh * 0.98 * 0.9), int(phh * 0.02) + int(phh * 0.98)))
reg = reg.resize((int(1350 * reg.size[0] / reg.size[1]), 1350), Image.LANCZOS)
canvas = np.asarray(Image.open(OUT / "bg_dark.png").convert("RGB").resize((2400, 1350), Image.LANCZOS)).astype(float)
rw = reg.size[0]
x0 = 2400 - rw
photo = np.asarray(reg).astype(float)
tint = hexrgb("2A2466")
photo = photo * 0.82 + tint * 0.18
ramp = np.clip(np.arange(rw) / 420.0, 0, 1)[None, :, None] ** 1.4
canvas[:, x0:] = canvas[:, x0:] * (1 - ramp) + photo * ramp
Image.fromarray(canvas.clip(0, 255).astype(np.uint8)).save(OUT / "cover_bg.jpg", quality=92)

# ---------------------------------------------------------------- photo crops for the problem cards (aspect 2.55 : 1)
def crop(name, cx, cy, aspect=2.55, zoom=1.0):
    im = Image.open(PH / f"{name}.jpg").convert("RGB")
    w, h = im.size
    cw = min(w, int(h * aspect)) / zoom
    ch = cw / aspect
    x0 = int(np.clip(cx * w - cw / 2, 0, w - cw)); y0 = int(np.clip(cy * h - ch / 2, 0, h - ch))
    im.crop((x0, y0, int(x0 + cw), int(y0 + ch))).resize((1020, 400), Image.LANCZOS).save(OUT / f"card_{name}.jpg", quality=90)


crop("p1", 0.6, 0.5, zoom=1.15)
crop("p2", 0.45, 0.45)
crop("p3", 0.5, 0.62, zoom=1.2)

# ---------------------------------------------------------------- paper-style tables (Computer Modern, booktabs rules)
mpl_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
REG = font_manager.FontProperties(fname=str(mpl_dir / "cmr10.ttf"))
BOLD = font_manager.FontProperties(fname=str(mpl_dir / "cmb10.ttf"))
plt.rcParams.update({"mathtext.fontset": "cm", "axes.unicode_minus": False})
RED, GREEN = "#B42318", "#1E7A46"


def paper_table(rows, colw, path, size=10.5, row_h=0.27, bold_rows=(), align=None, delta_col=None):
    n = len(rows)
    fw, fh = sum(colw), row_h * n + 0.16
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, fw); ax.set_ylim(fh, 0); ax.axis("off")
    xs = np.cumsum([0] + list(colw))
    y0 = 0.08
    ax.plot([0, fw], [y0, y0], color="black", lw=1.1)
    ax.plot([0, fw], [y0 + row_h, y0 + row_h], color="black", lw=0.6)
    ax.plot([0, fw], [y0 + row_h * n, y0 + row_h * n], color="black", lw=1.1)
    for i, r in enumerate(rows):
        yc = y0 + row_h * (i + 0.5)
        for j, cell in enumerate(r):
            a = (align or ["left"] * len(r))[j]
            x = xs[j] + 0.08 if a == "left" else (xs[j] + xs[j + 1]) / 2
            fp = BOLD if (i == 0 or i in bold_rows) else REG
            color = "black"
            txt = str(cell)
            if delta_col is not None and j == delta_col and i > 0 and txt:
                if txt.startswith("-"):
                    color, txt = RED, r"$\downarrow$ " + txt[1:]
                elif txt.startswith("+"):
                    color, txt = GREEN, r"$\uparrow$ " + txt[1:]
            ax.text(x, yc, txt, fontproperties=fp, fontsize=size, color=color, ha="left" if a == "left" else "center", va="center")
    fig.savefig(path, transparent=True)
    plt.close(fig)
    print(path.name, round(fw, 2), "x", round(fh, 2), "in")


paper_table([
    ["Backbone", "F1-Macro", "Selisih", "Keputusan"],
    ["LeVJEPA-VideoMix-Large", "0,7742", "+0,0037", "Lebih tinggi sendirian, skor gabungan turun"],
    ["V-JEPA 2 ViT-g", "0,7729", "+0,0024", "Lebih tinggi sendirian, skor gabungan turun"],
    ["LeVJEPA-1.5-Large", "0,7705", "", "Dipakai"],
    ["V-JEPA 2.1 ViT-g (1B)", "0,7700", "-0,0005", "Tidak terpilih"],
    ["V-JEPA 2.1 ViT-L", "0,7556", "-0,0149", "Tidak terpilih"],
    ["VideoMAE v2 giant (1B)", "0,6912", "-0,0793", "Tidak terpilih"],
], [3.2, 1.25, 1.35, 4.6], OUT / "tbl_bench_video.png", size=13, row_h=0.36, bold_rows=(3,), align=["left", "center", "center", "left"], delta_col=2)

paper_table([
    ["Backbone", "F1-Macro (BiGRU / Transformer)", "Keputusan"],
    ["DINOv3 ViT-H+", "0,7729 / 0,7741", "Dipakai"],
    ["EVA-02 Large", "0,7239 / 0,7105", "Tidak terpilih"],
], [3.2, 3.6, 3.6], OUT / "tbl_bench_image.png", size=13, row_h=0.36, bold_rows=(1,), align=["left", "center", "left"])

paper_table([
    ["Konfigurasi", "F1-Macro", "Selisih", "Keputusan"],
    ["HONEST (Gabungan final)", "0,8462", "", "Model akhir"],
    ["Tanpa head Logistic Regression", "0,8408", "-0,0054", "Tidak terpilih"],
    ["Bobot semua model disamakan", "0,8405", "-0,0057", "Tidak terpilih"],
    ["Satu versi optical flow saja (terbaik, v2)", "0,8403", "-0,0059", "Tidak terpilih"],
    ["Tanpa head BiGRU", "0,8396", "-0,0066", "Tidak terpilih"],
    ["Tanpa head Transformer (DINOv3)", "0,8385", "-0,0077", "Tidak terpilih"],
    ["Tanpa optical flow", "0,8367", "-0,0095", "Tidak terpilih"],
    ["Tanpa head Transformer 8 aksi (LeVJEPA)", "0,8317", "-0,0145", "Tidak terpilih"],
    ["Tanpa DINOv3 fine-tuned", "0,8203", "-0,0259", "Tidak terpilih"],
    ["Tanpa semua model urutan frame", "0,7968", "-0,0494", "Tidak terpilih"],
    ["LeVJEPA + pose + flow, head Transformer 8 aksi, sendirian", "0,7974", "-0,0488", "Komponen gabungan"],
    ["DINOv3 fine-tuned, sendirian", "0,7968", "-0,0494", "Komponen gabungan"],
    ["DINOv3 + pose + flow, head Transformer, sendirian", "0,7803", "-0,0659", "Komponen gabungan"],
    ["DINOv3 + pose + flow, head BiGRU, sendirian", "0,7669", "-0,0793", "Komponen gabungan"],
    ["LeVJEPA + pose, head Logistic Regression, sendirian", "0,7209", "-0,1253", "Komponen gabungan"],
], [4.15, 0.85, 0.95, 1.5], OUT / "tbl_ablation.png", size=10.5, row_h=0.285, bold_rows=(1,), align=["left", "center", "center", "left"], delta_col=2)

paper_table([
    ["Varian", "F1 validasi", "F1 public"],
    ["+ fitur tangan (RTMW)", "0,8531", "0,9062"],
    ["HONEST (Gabungan final)", "0,8462", "0,9076"],
    ["Optical flow v2 + v3 + v4", "0,8457", "0,9051"],
    ["Optical flow v1 + Transformer 8 aksi flow v3", "0,8426", "0,8992"],
], [2.75, 0.75, 0.7], OUT / "tbl_tambahan.png", size=9.5, row_h=0.3, bold_rows=(2,), align=["left", "center", "center"])
paper_table([
    ["Optical flow di semua head", "F1-Macro", "Selisih"],
    ["Campuran 5 versi (gabungan final)", "0,8462", ""],
    ["Hanya v2", "0,8403", "-0,0059"],
    ["Hanya v6", "0,8401", "-0,0061"],
    ["Hanya v3", "0,8398", "-0,0064"],
    ["Hanya v4", "0,8394", "-0,0068"],
    ["Hanya v5", "0,8369", "-0,0093"],
    ["Tanpa optical flow", "0,8367", "-0,0095"],
], [2.75, 0.85, 0.9], OUT / "tbl_apx_flow.png", size=9.5, row_h=0.4, bold_rows=(1,), align=["left", "center", "center"], delta_col=2)

paper_table([
    ["Varian", "F1 validasi", "Selisih"],
    ["HONEST (Gabungan final)", "0,8462", ""],
    ["+ optical flow v8", "0,8528", "+0,0066"],
    ["ST-Adapter menggantikan DINOv3 fine-tuned 12 blok", "0,8516", "+0,0054"],
    ["+ fitur crop kepala", "0,8515", "+0,0053"],
    ["Head LightGBM untuk LeVJEPA + pose", "0,8476", "+0,0014"],
    ["+ TokShift", "0,8476", "+0,0014"],
    ["+ kerangka tubuh (GCN)", "0,8401", "-0,0061"],
    ["+ pembaca token DINOv3", "0,8401", "-0,0061"],
], [3.9, 0.95, 0.95], OUT / "tbl_apx_variants.png", size=9.5, row_h=0.4, bold_rows=(1,), align=["left", "center", "center"], delta_col=2)
print("done")
