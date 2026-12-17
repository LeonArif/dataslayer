# Data Slayer 4.0 · Demo Inferensi

Website demo untuk model deteksi kecurangan ujian (folder `leon/`). Pengguna mengunggah klip 1 detik
(atau memilih sampel), server memotongnya menjadi 30 frame, menjalankan model, lalu menampilkan
verdict normal / cheat, peluang 8 aksi, dan probabilitas cheat per frame.

## Model yang dilayani

Submission kompetisi adalah **blend peringkat** dari belasan anggota (DINOv3 fine-tune, LeVJEPA + pose,
model sequence dengan optical flow RAFT, ambang 0,68, skor publik terbaik 0,9076). Blend itu bergantung
pada fitur cache, 5 versi optical flow, RT-DETR + ViTPose, dan tabel peringkat acuan, jadi tidak cocok
dilayani per permintaan.

Demo ini melayani **model B**: DINOv3 ViT-H+ (`vit_huge_plus_patch16_dinov3.lvd1689m`) dengan 12 blok
teratas di-fine-tune (augmentasi hide + weather + hflip, bobot EMA) dan kepala 8 aksi. Jalur
inferensinya sama dengan `leon/scripts/kaggle_infer_test.py`. Skor klip = rata-rata 30 frame dari jumlah
probabilitas 4 aksi cheat. Ambang demo default 0,5 (`DECISION_THRESHOLD`), bukan 0,68, karena 0,68 adalah
ambang pada *peringkat blend*, bukan pada probabilitas satu model.

## Struktur

```
demo/
├── backend/                  Python (FastAPI)
│   ├── app/
│   │   ├── main.py           create_app(), lifespan (model dimuat sekali), sajikan frontend, /config.js
│   │   ├── config.py         satu-satunya tempat konfigurasi (env / .env)
│   │   ├── schemas.py        bentuk request/response + daftar 8 aksi
│   │   ├── api/routes.py     /api/health /model /samples /predict /predict/sample/{id}
│   │   └── services/
│   │       ├── frames.py     video/gambar -> 30 frame "format test" (640x360, JPEG q90)
│   │       └── inference/    base.py (kontrak), dinov3.py (model asli), mock.py, factory.py
│   ├── tests/                pytest
│   └── requirements*.txt     inti / ml (torch+timm) / dev
├── frontend/                 HTML + CSS + JS modul, tanpa build step
├── models/                   taruh <tag>_weights.pt dan <tag>_head.pt di sini (tidak masuk git)
├── samples/                  folder klip contoh: samples/<nama>/01.jpg … 30.jpg (tidak masuk git)
├── Dockerfile · docker-compose.yml · .env.example
```

Menambah model lain = tulis kelas dengan `info()` dan `frame_log_probs()` di `services/inference/`
lalu daftarkan di `factory.py`. Route dan frontend tidak perlu diubah.

## Menjalankan lokal

Prasyarat: Python 3.11+.

```powershell
cd leon/demo
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt          # cukup untuk mode simulasi
pip install -r backend/requirements-ml.txt       # tambahan untuk model asli (torch + timm)
cd backend
uvicorn app.main:app --reload --port 8000
```

Buka http://localhost:8000. Tanpa bobot, server otomatis memakai **mode simulasi** (hasil acak, ditandai
jelas di UI) supaya tampilan bisa dicoba. Dokumentasi API otomatis di `/api/docs`.

### Memakai model asli

1. Ambil `k12_15fps_aug_full_weights.pt` dan `k12_15fps_aug_full_head.pt` (varian EMA) dari `models.zip` di folder
   Drive tim (isinya `models/finetune/`), atau dari output notebook Kaggle `kaggle_finetune_15fps_aug_full.ipynb`.
   Taruh keduanya di `demo/models/` (±630 MB dan 105 KB). Untuk model K=20, pakai pasangan `k20_15fps_aug_full_*`
   dan set `MODEL_TAG=k20_15fps_aug_full MODEL_K=20`.
2. Bobot dasar DINOv3 ViT-H+ (`timm/vit_huge_plus_patch16_dinov3.lvd1689m`, ±3,4 GB) diunduh otomatis dari Hugging Face
   saat server pertama kali jalan lalu disimpan di cache. Unduhan ini berjalan tanpa token; bila ditolak (401/403),
   setujui lisensinya di Hugging Face lalu `huggingface-cli login` atau set `HF_TOKEN`.
3. Jalankan ulang server. Chip di pojok jendela demo berubah dari "Mode simulasi" menjadi
   "Model asli · cuda". Pakai `MODEL_BACKEND=dinov3` agar server gagal jelas bila bobot tidak ketemu.

Diukur di RTX 5050 Laptop (8 GB): model dimuat ±18 detik, satu klip 30 frame ±1,2 detik, VRAM ±4 GB.
CPU bisa dipakai tetapi jauh lebih lambat.

## Konfigurasi

Semua lewat environment variable atau `demo/.env` (salin dari `.env.example`). Yang paling sering dipakai:

| Variabel | Default | Fungsi |
|---|---|---|
| `PORT` | 8000 | Port server (dihormati platform seperti Render/Railway/Cloud Run) |
| `MODEL_BACKEND` | auto | `auto` / `dinov3` / `mock` |
| `MODEL_DIR`, `MODEL_TAG`, `MODEL_K` | `demo/models`, `k12_15fps_aug_full`, 12 | Lokasi dan jenis bobot |
| `DEVICE` | auto | `auto` / `cuda` / `cpu` |
| `DECISION_THRESHOLD` | 0.5 | Ambang pada probabilitas cheat |
| `MAX_UPLOAD_MB` | 60 | Batas ukuran unggahan |
| `MAX_CONCURRENT_INFERENCE` | 1 | Inferensi paralel (1 untuk satu GPU) |
| `CORS_ORIGINS`, `PUBLIC_API_BASE` | `*`, kosong | Hanya perlu bila frontend dipisah dari API |

## Deploy

**Docker (disarankan)** , satu image untuk API dan frontend:

```powershell
cd leon/demo
copy .env.example .env
docker compose up --build                       # ringan / simulasi
# model asli: taruh bobot di ./models, set WITH_ML=true di .env, lalu
docker compose --profile gpu up --build demo-gpu   # GPU NVIDIA (butuh NVIDIA Container Toolkit)
```

Untuk VPS tanpa GPU: `WITH_ML=true` dan `TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`.

**Tanpa Docker**: jalankan `uvicorn app.main:app --host 0.0.0.0 --port $PORT` dari `backend/`
di balik reverse proxy (nginx/Caddy). Pasang `--proxy-headers` bila di belakang proxy.

**Frontend terpisah** (Netlify/GitHub Pages): upload isi `frontend/`, edit `frontend/config.js`
(`apiBase: "https://api.contoh.com"`), dan set `CORS_ORIGINS` di server API ke domain frontend.

Endpoint kesehatan untuk load balancer / uptime monitor: `GET /api/health`.

## Tes

```powershell
cd leon/demo/backend
pip install -r requirements-dev.txt
pytest                      # API + validasi input (cepat)
pytest -m "not slow"        # lewati uji ViT-H+ berbobot acak (~1 menit di CPU)
```

`tests/test_dinov3_path.py` membuat checkpoint palsu berinisialisasi acak untuk memastikan format
file, pemuatan bobot, dan bentuk tensor benar. Ini **bukan** uji kualitas prediksi.

## Catatan

- `samples/` berisi beberapa `test_seq_*` dari data kompetisi dan sengaja di-gitignore. Periksa aturan
  kompetisi sebelum menyebarkannya ke repo atau server publik; demo tetap jalan tanpa sampel (tab Sampel kosong).
- Video yang diunggah diproses di memori dan tidak disimpan di server.
- Sampel dibaca apa adanya (sudah 640x360 JPEG, tidak dikompres ulang). Uji terhadap keluaran notebook untuk 80
  sekuens test acak: selisih rata-rata peluang cheat 0,0012; keputusan dan aksi teratas sama di semua sekuens.
- Prediksi hanya berlaku untuk klip 1 detik dan bukan bukti kecurangan.
