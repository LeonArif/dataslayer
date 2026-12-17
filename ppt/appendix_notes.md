# Catatan isi Appendix PPT

Daftar hal yang dipindah dari slide utama ke Appendix.
Diperbarui setiap kali ada hal baru yang diputuskan masuk Appendix.

## Preprocessing data

- Alasan lengkap setiap langkah preprocessing (diminta Leon).
- Waktu mulai aksi ditandai untuk 104 video curang kamera front, 95 terbaca, rata-rata detik 7,4 (rentang 4,75 sampai 8,75).
- 18 video curang yang waktu mulainya tidak terbaca dibuang.
- Zona abaikan ±0,5 detik di sekitar waktu mulai aksi.
- Aturan video normal: detik sebelum 4,25 dipakai sebagai menulis, detik setelah 9,75 dipakai sebagai aksi, bagian tengah dibuang.
- Pergeseran kamera side 0,5 detik (di contoh video selisihnya terlihat sekitar 0,5 sampai 1 detik).
- Hasil pelabelan: 6.166 klip, 24,6% curang; tanpa aturan buang, 25,3% detik berisi aksi curang.
- Kualitas JPEG 90 saat menyamakan format dengan data uji, dan cara pengambilan 15 frame per detik.
- Frame menulis dikurangi menjadi 1/3 saat fine-tune.
- Rincian augmentasi: urutan flip horizontal, weather, lalu hide.
- Isi hide: erase, cutout, griddrop, coarse dropout.
- Isi weather: kabut, bayangan, silau, hujan, salju.

## Feature engineering

- Ukuran fitur: DINOv3 2.560 angka per frame (token CLS 1.280 + rata-rata token patch 1.280), LeVJEPA 1.024 angka per frame.
- PCA 128 komponen, dihitung dari 60.000 frame sampel data latih.
- Batas potong nilai ekstrem pose dan optical flow di ±5.
- Tabel 19 sinyal pose (kepala 4, tangan 9, badan 4, kecepatan 2) dan cara menghitungnya dari 17 titik ViTPose relatif terhadap kotak orang RT-DETR.
- LeVJEPA membaca 30 frame sebagai dua bagian selang-seling (frame ganjil dan genap), sehingga satu klip punya 30 vektor frame dan 2 token ringkasan (CLS).
- Input Logistic Regression: rata-rata, sebaran, dan rata-rata selisih antar frame dari fitur LeVJEPA, plus rata-rata 2 token ringkasan, total 4 × 1.024 = 4.096 angka.
- Ringkasan pose untuk Logistic Regression: 19 sinyal × 3 (rata-rata, sebaran, rata-rata selisih) = 57 angka, sehingga total input 4.153 angka.
- Penjelasan kenapa sebaran dan rata-rata selisih dua-duanya dipakai (menoleh pelan vs melirik bolak-balik).
- Tabel 5 versi optical flow (v2 sampai v6) dan bobotnya 0,2 / 0,2 / 0,4 / 0,1 / 0,1.

## Benchmark

- Skor satu versi optical flow di semua slot (F1 validasi): v2 0,8403, v6 0,8401, v3 0,8398, v4 0,8394, v5 0,8369, tanpa flow 0,8367.
- Tabel "Kandidat lain" di slide Benchmark Konfigurasi (diputuskan Leon: 4 baris, kolom F1 validasi dan F1 public):
  + fitur tangan RTMW 0,8531 / 0,9062; Gabungan final 0,8462 / 0,9076; optical flow v2 + v3 + v4 0,8457 / 0,9051; optical flow v1 + Transformer 8 aksi flow v3 0,8426 / 0,8992.
- Varian lain yang hanya punya F1 validasi (boleh ditampilkan di Appendix): + optical flow v8 0,8528; ST-Adapter menggantikan DINOv3 fine-tuned 12 blok 0,8516; + fitur crop kepala 0,8515; head LightGBM untuk LeVJEPA + pose 0,8476; + TokShift 0,8476; + kerangka tubuh GCN 0,8401; + pembaca token DINOv3 0,8401.
  Prediksi tes dan fitur varian ini sudah terhapus, jadi skor public-nya tidak bisa dihitung tanpa ekstraksi ulang.

## Modeling dan gabungan model

- Daftar 18 model dalam gabungan dan bobotnya (2 fine-tuned bobot 2, Logistic Regression bobot 1, 3 model urutan frame × 5 versi flow dengan total bobot 1 per model).
- Cara rank dihitung terhadap klip validasi fold 0.
- Konfigurasi lengkap DINOv3 fine-tuned: head BatchNorm, Dropout 0,2, Linear 2.560 ke 8; AdamW blok 2e-5 dan head 1e-3, weight decay 0,05; warmup lalu cosine; bobot kelas (1/frekuensi)^0,5; label smoothing 0,1; grad clip 1,0; EMA di 20% langkah terakhir; 2 epoch, batch 16; 100% data latih.
- Konfigurasi lengkap BiGRU: Dropout 0,2, Linear 96 + GELU, BiGRU 96, gabungan rata-rata dan maksimum antar frame, Dropout 0,3, output.
- Konfigurasi lengkap Transformer: Linear 64 + posisi frame, encoder 2 lapis (4 head, feed-forward 128, dropout 0,2, pre-norm), gabungan rata-rata dan maksimum, Dropout 0,3, output.
- Pelatihan model urutan frame: 25 epoch, batch 128, AdamW 1e-3 (weight decay 0,05), OneCycle maksimum 2e-3, noise 0,1 pada input, binary cross entropy (2 kelas) atau cross entropy dengan label smoothing 0,1 (8 aksi), 5 fold × 3 seed.
- Logistic Regression: StandardScaler, C = 0,001, max_iter 3000.

## Analisis: uji dengan vs tanpa penanganan (2026-12-13)

- Analisis 1, tanpa optical flow (gabungan final penuh, fold 0, threshold 0,68): F1 0,8362 vs final 0,8462.
  Salah tebak per aksi tanpa flow / final: Using Smartwatch 11,3% / 6,2%; Checking Smartwatch 8,2% / 9,3%; Repeated Peeking 39,4% / 39,4%; Looking Around 12,6% / 9,9%; Looking Under the Desk 11,8% / 9,8%; Reading Hidden Notes 16,2% / 16,2%; Thinking 8,2% / 7,1%; Writing Answers 16,7% / 17,2%; menulis di video curang 4,7% / 4,7%.
  Front 0,8490 / 0,8609; side 0,8239 / 0,8319.
- Analisis 2 dan 3 diuji pada gabungan tanpa fine-tune (Logistic Regression LeVJEPA + pose dan 3 model urutan frame dengan flow v4, bobot sama), semua 5 fold (6.166 klip), dinilai dengan label asli per detik, threshold terbaik masing-masing.
  - Label per detik: F1 0,8126 (front 0,8137, side 0,8115), salah tuduh klip menulis di video curang 3,3%, klip curang terlewat 25,9%.
  - Label dari nama folder: F1 0,6692 (front 0,6914, side 0,6478), salah tuduh klip menulis 16,0%, klip curang terlewat 57,2%.
  - Waktu kamera side tidak digeser: F1 0,8140 (front 0,8195, side 0,8088), salah tuduh 4,9%, terlewat 24,8%. Selisih dengan versi digeser di bawah batas noise.
- F1 per kamera, DINOv3 fine-tuned acuan vs gabungan final (fold 0): front 0,8346 / 0,8609, side 0,7606 / 0,8319, selisih front-side 0,074 / 0,029.

## Diagram arsitektur (keputusan Leon, 2026-12-13)

- Slide utama: diagram alur dari sketsa Leon (`Blank diagram - Dataslayer.png` di Downloads), tanpa angka ukuran.
  FE1 dan FE2 ditampilkan sebagai hexagon tertutup (collapse), lalu dibuka satu per satu di slide Feature Engineering.
  Saat dibuat di PPT: rapikan panah (pose ke FE2 dan ketiga FE1, optical flow ke ketiga FE1 lewat satu garis bus), samakan penamaan (DINOv3, LeVJEPA, ViTPose, RAFT, SEA-RAFT v6, blok, Head 8 aksi), teks akhir "rata-rata berbobot skor curang" dan "skor > 0,68?", judul "Head × 5 versi optical flow", dua Transformer diberi keterangan (LeVJEPA) dan (DINOv3).
- Appendix: versi lengkap diagram dengan ukuran input dan output tiap langkah:
  DINOv3 2.560 angka per frame, PCA 128; LeVJEPA 1.024 per frame + 2 token ringkasan; pose 17 titik menjadi 19 sinyal; optical flow v2 27 angka, v3 sampai v6 72 angka; FE1 concat 174 (v2) atau 219 (v3 sampai v6) angka per frame, deret 30 frame; FE2 4.096 + 57 = 4.153 angka per klip; bobot blend 5 versi flow 0,2 / 0,2 / 0,4 / 0,1 / 0,1; bobot gabungan akhir 2, 2, 1, 1, 1, 1 (total 8).
