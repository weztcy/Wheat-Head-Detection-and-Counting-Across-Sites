# Wheat Head Detection and Counting Across Sites

## 1. Ringkasan hasil

Proyek ini melatih dan mengevaluasi detektor satu kelas (`wheat_head`) berbasis **TorchVision** (`fasterrcnn_resnet50_fpn_v2` dengan bobot pretrained resmi `FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT`) untuk melokalisasi malai gandum serta menghitung jumlah malai per gambar dengan evaluasi lintas lokasi (*cross-site holdout*). Pelatihan utama dan evaluasi validation/holdout dijalankan secara cloud di **Google Colab GPU** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 94,97 GB VRAM, CUDA 13.0), sedangkan audit/persiapan data, verifikasi CLI inferensi, pembuatan visualisasi PNG, dan aplikasi interaktif Streamlit dijalankan secara **lokal** (Windows, Python 3.12.10).

- **Model dan mode terpilih:** `baseline-01` (epoch terbaik ke-8 berdasarkan `val_map_50_95 = 0.4646`, `val_ap_50 = 0.9511`) menggunakan mode inferensi **whole-image** (`1024×1024`, `score_threshold = 0.70`, `nms_iou = 0.50`) yang dipilih pada split validation `inrae_1` (`MAE = 1.2330` malai/gambar, `RMSE = 1.7006`, `bias = +0.3125`, latensi `32.82 ms/gambar`). Sebagai pembanding dengan checkpoint yang sama, mode **tiled** (`640×640` overlap 20%, global `torchvision.ops.nms` IoU `0.40`, `score_threshold = 0.70`) memperoleh `MAE = 5.5511` dan `mAP50-95 = 0.2521` pada `inrae_1`.
- **Hasil utama pada holdout lintas lokasi (`rres_1` + `usask_1`, n = 632 gambar, 25.195 box aktual):**
  - **Whole-Image (terpilih):** `mAP50-95 = 0.5296` (full curve) / `0.4921` (operating point), `AP50 = 0.9306` / `0.8436`, `MAE = 4.4430`, `RMSE = 5.7131`, `bias = -4.1709` malai/gambar, latensi rata-rata `22.55 ms/gambar` di GPU cloud. Hasil ini memangkas error hitungan jauh di bawah baseline konstan median train (`45.0` malai/gambar; `MAE = 11.7579`).
  - **Per lokasi holdout (Whole-Image):** `rres_1` (n = 432) mencatat `mAP50-95 = 0.5717`, `AP50 = 0.9360`, `MAE = 5.0509`, `bias = -4.8889`; `usask_1` (n = 200) mencatat `mAP50-95 = 0.4053`, `AP50 = 0.9059`, `MAE = 3.1300`, `bias = -2.6200`.
  - **Tiled 640 px (pembanding pada holdout gabungan):** `mAP50-95 = 0.3615`, `AP50 = 0.7729`, `MAE = 5.7453`, `RMSE = 7.9499`, `bias = -0.6661`, latensi `70.15 ms/gambar`. Menariknya, pada irisan kepadatan tinggi (`> 55` malai/gambar, n = 88 di `rres_1`), mode tiled (`MAE = 5.6705`) mengungguli whole-image (`MAE = 7.7614`) karena mengurangi malai yang terlewat di kanopi rapat, meski secara keseluruhan kalah akibat pemecahan box di batas tile dan pergeseran skala `640 → 1024`.
- **Keterbatasan:**
  1. Threshold operasi `0.70` yang dioptimalkan pada `inrae_1` (kepadatan rendah, median 21 malai/gambar) menimbulkan *under-counting* sistematis (`bias = -4.1709`) pada lokasi holdout yang lebih rapat dan berbeda pencahayaan (`rres_1` median 45, `usask_1` median 30).
  2. Mode `tiled` diuji tanpa fine-tuning ulang pada patch `640×640`; karena `GeneralizedRCNNTransform` tetap melakukan resize ke `min_size = 1024`, objek di dalam tile membesar `1.6×` dari skala latihan sehingga memicu fragmen berlebih pada kanopi renggang.
  3. Lokasi tanpa label (`nau_1`, `uq_1`, `utokyo_1`, `utokyo_2`) hanya dievaluasi secara kualitatif karena tidak tersedia ground truth lokal.

---

## 2. Data dan kualitas

### Sumber, lisensi, dan unit prediksi

- **Sumber data:** Dataset lokal Global Wheat Head Detection ([publikasi arXiv:2005.02162](https://arxiv.org/abs/2005.02162)) yang tersimpan baca-saja di `dataset/raw/global-wheat-codalab-official/` (7 berkas COCO JSON + 11 subfolder gambar) dan `dataset/raw/GlobalWheat2020_labels/labels/` (3.376 berkas TXT YOLO), disertai manifes hash SHA-256 pada `dataset/manifests/`. Tidak terdapat berkas `LICENSE` terpisah di direktori lokal; ketentuan penggunaan merujuk pada publikasi resmi Global Wheat Head Detection (penelitian/kompetisi Codalab).
- **Sumber bobot pretrained:** `FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT` dari katalog resmi **TorchVision** (dilatih pada COCO `train2017`).
- **Aturan label & sumber ground truth tunggal:** Berkas COCO JSON di `dataset/raw/global-wheat-codalab-official/*.json` ditetapkan sebagai **sumber ground truth tunggal** agar setiap gambar hanya dinilai sekali. Setiap gambar diidentifikasi secara unik sebagai `<site>/<file_name>` dan digabungkan melalui `image_id` di dalam JSON masing-masing. Box dibaca sebagai `[x, y, width, height]` dalam piksel untuk kategori tunggal `wheat_head` (`category_id = 1`). Pemeriksaan silang pada 25 sampel acak per lokasi terhadap YOLO TXT di `GlobalWheat2020_labels/labels/` menghasilkan **0 ketidakcocokan jumlah box** dan selisih koordinat ternormalisasi maksimum `1e-06` di seluruh 7 lokasi berlabel.
- **Catatan format berkas:** Audit PIL mendeteksi bahwa gambar pada `ethz_1` (747 berkas) dan `rres_1` (432 berkas) berekstensi `.png` tetapi berformat internal `JPEG`, sedangkan lokasi lainnya berformat `PNG`. Seluruh 4.698 gambar valid berdimensi `1024×1024` piksel dan lolos dekode tanpa korupsi.

### Cakupan data, sampel negatif, dan kontrol kebocoran

| Split | Lokasi | Gambar Valid | Positif | Negatif Tervalidasi | Total Box Valid | Median (Min–Max) Malai/Gambar |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Train** | `arvalis_1` | 1.055 | 1.055 | 0 | 45.831 | 42,0 (14–101) |
| **Train** | `arvalis_2` | 204 | 204 | 0 | 4.270 | 21,0 (7–37) |
| **Train** | `arvalis_3` | 608 | 562 | 46 | 16.878 | 23,0 (0–89) |
| **Train** | `ethz_1` | 747 | 747 | 0 | 49.603 | 66,0 (35–112) |
| **Subtotal Train** | **4 lokasi** | **2.614** | **2.568** | **46** | **116.582** | **45,0 (0–112)** |
| **Validation** | `inrae_1` | 176 | 176 | 0 | 3.634 | 21,0 (4–37) |
| **Holdout** | `rres_1` | 432 | 432 | 0 | 19.210 | 45,0 (12–71) |
| **Holdout** | `usask_1` | 200 | 200 | 0 | 5.985 | 30,0 (7–52) |
| **Subtotal Holdout** | **2 lokasi** | **632** | **632** | **0** | **25.195** | **39,0 (7–71)** |
| **Unlabeled (Kualitatif)** | `nau_1`, `uq_1`, `utokyo_1`, `utokyo_2` | 1.276 | N/A | N/A | N/A | N/A (20 + 142 + 994 + 120) |
| **Total Berlabel** | **7 lokasi** | **3.422** | **3.376** | **46** | **145.411** | — |

- **Kebijakan sampel negatif (`arvalis_3`):** Terdapat 46 entri di `arvalis_3.json` tanpa bounding box dan tanpa berkas YOLO `.txt`. Inspeksi visual ([arvalis_3_negative_samples.png](outputs/artifacts/data/arvalis_3_negative_samples.png)) mengonfirmasi bahwa gambar-gambar tersebut adalah tanah kosong, jerami kering, dan gulma tanpa malai gandum. Seluruhnya dipertahankan dalam train sebagai `validated_negative` dan dicatat dalam [issues.csv](outputs/artifacts/data/issues.csv).
- **Kebijakan perbaikan/eksklusi:** Dari 145.411 box dan 3.422 gambar berlabel, tidak ditemukan box cacat, kategori asing, koordinat di luar batas (`clipped_boxes = 0`, `dropped_boxes = 0`), maupun gambar korup (`0`).
- **Pemeriksaan kebocoran & determinisme split:** Pemeriksaan hash file `SHA-256` dan perceptual hash (`pHash` jarak Hamming `≤ 6`) di seluruh 4.698 gambar menemukan **0 duplikat persis** dan **0 near-duplicate lintas split** (`cross_split_exclusions = []`). Eksekusi `run.py prepare` dua kali berturut-turut menghasilkan hash `splits.csv` yang identik: `ba2a780f65c10d0d5adbac82e728973f155c9d5902b00d36c6c096dd50c902d3`.
- **Uji khusus proyek:** Seluruh pemeriksaan integritas pada [prepare_summary.json](outputs/artifacts/data/prepared/prepare_summary.json) lulus, termasuk verifikasi isolasi ID lokal `image_id=1` pada JSON hasil konversi per split (`arvalis_1/00ac89bb...`, `inrae_1/004066a1...`, `rres_1/00256898...`), rekonsiliasi 100% ID antara `splits.csv` dan berkas `prepared/*.json`, serta uji round-trip koordinat pada sampel tepi, padat (`n=112`), dan negatif (`n=0`).

### Temuan visualisasi data

1. **[01_site_coverage.png](outputs/visualizations/01_site_coverage.png):** Memperlihatkan ketimpangan kontribusi lokasi — `arvalis_1` (1.055 gambar, 45.831 box) dan `ethz_1` (747 gambar, 49.603 box) menyumbang 81,8% box train, sedangkan validation `inrae_1` (176 gambar, 3.634 box) berukuran relatif kecil dan holdout didominasi `rres_1` (432 gambar) dibanding `usask_1` (200 gambar).
2. **[02_wheat_heads_per_image.png](outputs/visualizations/02_wheat_heads_per_image.png):** Tertil kepadatan dari train menetapkan batas `low ≤ 34.0`, `medium (34.0, 55.0]`, dan `high > 55.0` dengan median train `45.0`. Pergeseran distribusi antar split sangat jelas: `inrae_1` validation berisi 99,4% kategori `low` (median 21), sedangkan holdout `rres_1 + usask_1` bergeser lebih padat (38,0% low, 48,1% medium, 13,9% high; median 39).

---

## 3. Metode dan eksperimen

- **Preprocessing & Augmentasi (`torchvision.transforms.v2`):**
  - *Whole-image & inferensi CLI:* Konversi gambar ke tensor float `[0, 1]` melalui `v2.ToDtype(torch.float32, scale=True)`, diikuti *letterbox resize* sisi terpanjang dan padding kanan-bawah (`pad_value = 0`) ke `1024×1024` (`scale = 1.0`, `pad = 0` untuk gambar asli `1024×1024`). Normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) diterapkan oleh `GeneralizedRCNNTransform` internal detektor. Pada pascaproses, box dipetakan balik ke dimensi piksel asli menggunakan pembagian faktor skala dan clipping ke `[0, orig_w] × [0, orig_h]`.
  - *Augmentasi train (hanya pada split train):* `RandomHorizontalFlip(p=0.5)`, `RandomVerticalFlip(p=0.5)`, `ColorJitter(0.15, 0.15, 0.15, 0.03)`, dan `SanitizeBoundingBoxes(min_size=1.0, labels_getter=None)`.
- **Arsitektur & Pelatihan (`baseline-01`):**
  - Model: `torchvision.models.detection.fasterrcnn_resnet50_fpn_v2` (`num_classes = 2`), `min_size = 1024`, `max_size = 1024`, **`box_detections_per_img = 250`** (dinaikkan dari default 100 karena gambar padat `ethz_1` mencapai 112 malai), `rpn_post_nms_top_n_test = 1000`.
  - Optimizer & Jadwal: `AdamW` (`lr = 1.5e-4`, `weight_decay = 1e-4`), warmup linear 1 epoch + `CosineAnnealingLR` selama 10 epoch (`batch_size = 4`, AMP `fp16`, `grad_clip_norm = 10.0`, seed `42`).
  - Checkpoint terbaik dipilih berdasarkan `val_map_50_95` pada `inrae_1` (terbaik pada **Epoch 8**: `val_map_50_95 = 0.4646`, `val_ap_50 = 0.9511`, `train_loss = 0.64262`).
- **Pembanding Inferensi & Kriteria Pemilihan:**
  - *Whole-Image:* Sweep `score_threshold ∈ [0.25, ..., 0.70]` dengan `box_nms_thresh = 0.50`.
  - *Tiled:* Sliding window `640×640` dengan overlap 20% (`stride = 512`, posisi tile terakhir dikunci ke `W - 640` / `H - 640` sehingga 4 tile `[0, 384] × [0, 384]` mencakup seluruh tepi gambar `1024×1024`), `tile_pre_nms_score_thresh = 0.10`, pembalikan transform + penambahan offset tile, lalu penggabungan global menggunakan `torchvision.ops.nms` dengan sweep `nms_iou ∈ {0.40, 0.45, 0.50}` dan `score_threshold ∈ [0.25, ..., 0.70]`.
  - *Pemilihan pada validation (`inrae_1`):* Kriteria utama `MAE` terendah, dengan pemecah seri `mAP50-95` tertinggi lalu latensi terendah. Mode **whole_image** (`score_threshold = 0.70`) terpilih dan dibekukan bersama parameter mode `tiled` (`nms_iou = 0.40`, `score_threshold = 0.70`) ke dalam [protocol.json](outputs/artifacts/evaluation/protocol.json).
  - *Baseline hitungan konstan:* Median jumlah malai pada train = **`45.0`**.
- **Perangkat & Bukti Eksekusi:**
  - *Cloud GPU (Colab):* `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GB` VRAM, CUDA `13.0`, PyTorch `2.14.1+cu130`, TorchVision `0.29.1+cu130`, Python `3.13.16`). Smoke test (`smoke-01`) lulus dengan verifikasi reload checkpoint dari proses terpisah (`reloaded_epoch = 1`, `orig_size = [1024, 1024]`, `overlay_size = [1024, 1024]`) di [smoke-01/train_summary.json](outputs/artifacts/runs/smoke-01/train_summary.json).
  - *Lokal (Windows):* Python `3.12.10`, PyTorch `2.15.0`, TorchVision `0.29.2`, CPU + GPU lokal `RTX 2070 (8 GB)` untuk audit, prepare, CLI inferensi, visualisasi, dan Streamlit.

---

## 4. Hasil dan analisis kesalahan

### Tabel ringkasan Validation & Holdout

Rumus agregasi lintas lokasi memakai *pooled image-level aggregation* di seluruh N gambar gabungan (`MAE = (1/N)∑|pred - gt|`, `RMSE = √((1/N)∑(pred - gt)²)` , `Bias = (1/N)∑(pred - gt)`). Batas deteksi evaluator ditetapkan ke `maxDets = [1, 10, 250]` pada `pycocotools.COCOeval`.

| Fase & Split | Mode / Pembanding | Dukungan (Gambar / Box) | mAP50-95 (Full / Op.) | AP50 (Full / Op.) | MAE | RMSE | Bias (`Pred - GT`) | MAE Median Train (`45.0`) | Latensi (ms/gbr) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Val: `inrae_1`** | Whole-Image (`thr=0.70`) | 176 / 3.634 | **0.4646** / — | **0.9511** / — | **1.2330** | **1.7006** | **+0.3125** | 24.3523 | **32.82** |
| **Val: `inrae_1`** | Tiled 640px (`iou=0.40, thr=0.70`) | 176 / 3.634 | 0.2521 / — | 0.6699 / — | 5.5511 | 6.8594 | +2.8807 | 24.3523 | 78.16 |
| **Holdout: `rres_1`** | Whole-Image (`thr=0.70`) | 432 / 19.210 | **0.5717** / 0.5320 | **0.9360** / 0.8462 | **5.0509** | **6.3574** | -4.8889 | 10.0139 | **19.67** |
| **Holdout: `rres_1`** | Tiled 640px (`iou=0.40, thr=0.70`) | 432 / 19.210 | 0.3997 / 0.3777 | 0.7994 / 0.7393 | 6.5648 | 9.0075 | **-2.2824** | 10.0139 | 66.23 |
| **Holdout: `usask_1`** | Whole-Image (`thr=0.70`) | 200 / 5.985 | **0.4053** / 0.3734 | **0.9059** / 0.8246 | **3.1300** | **3.9799** | **-2.6200** | 15.5250 | **30.39** |
| **Holdout: `usask_1`** | Tiled 640px (`iou=0.40, thr=0.70`) | 200 / 5.985 | 0.2498 / 0.2393 | 0.6836 / 0.6476 | 3.9750 | 4.9462 | +2.8250 | 15.5250 | 78.00 |
| **Holdout: Combined** | Whole-Image (`thr=0.70`) | 632 / 25.195 | **0.5296** / 0.4921 | **0.9306** / 0.8436 | **4.4430** | **5.7131** | -4.1709 | 11.7579 | **22.55** |
| **Holdout: Combined** | Tiled 640px (`iou=0.40, thr=0.70`) | 632 / 25.195 | 0.3615 / 0.3410 | 0.7729 / 0.7170 | 5.7453 | 7.9499 | **-0.6661** | 11.7579 | 70.15 |

*(Catatan: Untuk `inrae_1`, `COCOeval` pada titik operasi terpisah tidak diekspor ke `metrics.json` karena metrik pemilihan memakai `full_curve` AP dan count MAE pada titik operasi terpilih; seluruh berkas per-epoch & validation tersedia di `outputs/artifacts/evaluation/validation/inrae_1/`).*

### Error berdasarkan kelompok kepadatan (Holdout Combined)

| Kelompok Kepadatan (Batas Train) | Dukungan Gambar (`rres_1` + `usask_1`) | Whole-Image MAE / Bias | Tiled 640px MAE / Bias | Median Train MAE |
| --- | ---: | ---: | ---: | ---: |
| **Low (`≤ 34.0`)** | 240 (105 + 135) | **2.3458** / -1.7792 | 5.1875 / +1.3208 | 18.6208 |
| **Medium (`(34.0, 55.0]`)** | 304 (239 + 65) | **5.1382** / -5.0197 | 6.2072 / -1.6020 | 5.2204 |
| **High (`> 55.0`)** | 88 (88 + 0) | 7.7614 / -7.7614 | **5.6705** / -2.8523 | 15.6250 |

- **Metrik `N/A`:** Pada irisan kepadatan `usask_1` kelompok `high` (`> 55` malai), seluruh nilai metrik bernilai **`N/A`** karena dukungan gambar = `0` (jumlah malai maksimum di `usask_1` adalah `52`). Metrik AP per kelompok kepadatan atau per irisan di dalam `per_slice_metrics.csv` juga ditandai **`N/A`** karena evaluasi COCO AP dihitung pada tingkat split (`inrae_1`, `rres_1`, `usask_1`, `combined`) dan bukan per sub-irisan kepadatan. Untuk contoh negatif di split evaluasi (`validation` & `holdout`), dukungan gambar negatif = `0` (`N/A` pada evaluasi split); sebagai kompensasi, gambar negatif tervalidasi `arvalis_3/acd5b676-7004-48cd-ac12-2390ca942afc.png` diuji melalui CLI inferensi dan menghasilkan **`count = 0`** (0 false positive).

### Analisis kesalahan & temuan visualisasi

1. **[03_training_and_precision_recall.png](outputs/visualizations/03_training_and_precision_recall.png):** Training loss turun stabil dari `0.83368` (Epoch 1) ke `0.61267` (Epoch 10), dengan puncak generalisasi di Epoch 8 (`val_mAP50-95 = 0.4646`). Kurva Precision–Recall pada IoU `0.50` menunjukkan mode Whole-Image mempertahankan presisi `> 0.90` hingga recall `~0.92` baik di `inrae_1` (`AP50 = 0.951`) maupun holdout gabungan (`AP50 = 0.931`), jauh di atas Tiled (`0.670` dan `0.773`).
2. **[04_actual_vs_predicted_count.png](outputs/visualizations/04_actual_vs_predicted_count.png):** Pada Whole-Image, titik sebaran `rres_1` dan `usask_1` mengikuti garis ideal `y = x` secara rapat dengan varians rendah (`RMSE = 5.71`), namun berada sedikit di bawah diagonal saat jumlah aktual melampaui ~40 malai. Sebaliknya, Tiled memiliki sebaran error jauh lebih lebar (`RMSE = 7.95`) dengan kecenderungan *over-counting* pada `usask_1` (`bias = +2.83`).
3. **[05_count_error_by_site.png](outputs/visualizations/05_count_error_by_site.png):** Menunjukkan kedua mode jauh mengalahkan baseline median train di keempat evaluasi, namun memperlihatkan trade-off bias: Whole-Image konsisten *under-count* di holdout (`-4.89` di `rres_1`, `-2.62` di `usask_1`), sedangkan Tiled berfluktuasi antara *over-count* (`+2.88` `inrae_1`, `+2.83` `usask_1`) dan *under-count* (`-2.28` `rres_1`).
4. **[06_field_examples.png](outputs/visualizations/06_field_examples.png)** (metadata lengkap di [field_examples_manifest.json](outputs/visualizations/field_examples_manifest.json)):
   - *Sukses kanopi padat (`rres_1/1370b7d2-0f0c-4009-b00b-cb4f296db052.png`, GT = 45):* Whole-Image memprediksi `41` (`err = -4`), Tiled memprediksi `45` (`err = 0`), menunjukkan manfaat resolusi tile saat malai rapat namun tetap terjaga orientasinya.
   - *Lintas lokasi `usask_1` (`usask_1/13dab944-fe23-4101-8bee-e4278a7e9f81.png`, GT = 20):* Whole-Image tepat `20` (`err = 0`), sedangkan Tiled memprediksi `25` (`err = +5`) karena memecah malai panjang di perbatasan tile.
   - *Kegagalan hitung ganda Tiled (`usask_1/2bd09033-5360-45bf-958c-fc33f08e6980.png`, GT = 28):* Whole-Image cukup dekat (`31`, `err = +3`), tetapi Tiled melonjak ke `46` (`err = +18`) akibat fragmen ganda pada malai miring berukuran besar di area overlap.
   - *Kegagalan oklusi/buram (`rres_1/2888c041-47a0-431b-8e25-fc2ffeb522b8.png`, GT = 53):* Gambar gelap dan kurang fokus menyebabkan skor deteksi turun di bawah threshold `0.70`, menghasilkan *under-counting* berat pada Whole-Image (`34`, `err = -19`) maupun Tiled (`14`, `err = -39`).
5. **Inferensi kualitatif tanpa label:** Sampel 16 gambar di [qualitative_predictions.json](outputs/artifacts/evaluation/qualitative_unlabeled/qualitative_predictions.json) dari `nau_1` (11–58 malai), `uq_1` (1–72 malai), `utokyo_1` (27–37 malai), dan `utokyo_2` (9–29 malai) seluruhnya ditandai `qualitative_only: true`.

---

## 5. Reproduksi dan artefak

### Perintah aktual eksekusi

**1. Setup lingkungan lokal (Windows PowerShell, Python 3.12.10):**

```powershell
C:\Users\Dimas\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Audit & persiapan data (lokal):**

```powershell
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
```

**3. Pelatihan & evaluasi GPU (cloud di Google Colab via [colab_cv_pipeline.ipynb](notebooks/colab_cv_pipeline.ipynb)):**

```bash
python run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
python run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
python run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01
python run.py evaluate --config configs/project.yaml --phase holdout --protocol outputs/artifacts/evaluation/protocol.json
```

**4. Verifikasi CLI inferensi & pembuatan grafik PNG (lokal):**

```powershell
$gambarUji = 'dataset/raw/global-wheat-codalab-official/arvalis_1/00ac89bb-a4e6-444a-92e5-4ec5243de209.png'
.\.venv\Scripts\python.exe run.py predict --protocol outputs/artifacts/evaluation/protocol.json --input $gambarUji --output outputs/artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol outputs/artifacts/evaluation/protocol.json
```

Catatan uji CLI pada [verification.csv](outputs/artifacts/predictions/verification.csv): mencakup gambar tunggal (`count=48`), folder campuran valid + duplikat nama file + rusak/format tak didukung (`ok=2, error=2`), path tidak ditemukan (`exit_code=2`), file tunggal rusak (`exit_code=1`), gambar negatif tervalidasi `arvalis_3` (`count=0, boxes=0`), threshold tinggi khusus uji `empty_test_protocol.json` (`count=0, boxes_xyxy=[]`), dan gambar tanpa label `uq_1` (`qualitative_only=True`).

**5. Menjalankan aplikasi Streamlit (lokal, dark mode via [.streamlit/config.toml](.streamlit/config.toml)):**

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.port 8501
```

### Tautan artefak proyek

- **Konfigurasi & Kode:** [project.yaml](configs/project.yaml), [requirements.txt](requirements.txt), [run.py](run.py), [colab_cv_pipeline.ipynb](notebooks/colab_cv_pipeline.ipynb), [streamlit_app.py](app/streamlit_app.py)
- **Audit & Split Data:** [audit.json](outputs/artifacts/data/audit.json), [issues.csv](outputs/artifacts/data/issues.csv), [splits.csv](outputs/artifacts/data/splits.csv), [prepare_summary.json](outputs/artifacts/data/prepared/prepare_summary.json), [arvalis_3_negative_samples.png](outputs/artifacts/data/arvalis_3_negative_samples.png), [audit_diagnostic_overlays.png](outputs/artifacts/data/audit_diagnostic_overlays.png)
- **Pelatihan & Checkpoint:** [smoke-01/train_summary.json](outputs/artifacts/runs/smoke-01/train_summary.json), [baseline-01/run_config.json](outputs/artifacts/runs/baseline-01/run_config.json), [baseline-01/metrics_per_epoch.csv](outputs/artifacts/runs/baseline-01/metrics_per_epoch.csv), [baseline-01/train_summary.json](outputs/artifacts/runs/baseline-01/train_summary.json), [best_checkpoint.pt](outputs/artifacts/runs/baseline-01/best_checkpoint.pt), [last_checkpoint.pt](outputs/artifacts/runs/baseline-01/last_checkpoint.pt)
- **Evaluasi & Protokol:** [protocol.json](outputs/artifacts/evaluation/protocol.json), [comparison_summary.json](outputs/artifacts/evaluation/validation/inrae_1/comparison_summary.json), [holdout_summary.json](outputs/artifacts/evaluation/holdout/holdout_summary.json), [combined whole_image metrics](outputs/artifacts/evaluation/holdout/combined/whole_image/metrics.json), [combined tiled metrics](outputs/artifacts/evaluation/holdout/combined/tiled/metrics.json), [qualitative_predictions.json](outputs/artifacts/evaluation/qualitative_unlabeled/qualitative_predictions.json)
- **Inferensi CLI:** [verification.csv](outputs/artifacts/predictions/verification.csv), [sample manifest](outputs/artifacts/predictions/sample/prediction_manifest.json), [mixed folder summary](outputs/artifacts/predictions/mixed_folder/summary.csv)
- **Visualisasi PNG Wajib:**
  - [01_site_coverage.png](outputs/visualizations/01_site_coverage.png)
  - [02_wheat_heads_per_image.png](outputs/visualizations/02_wheat_heads_per_image.png)
  - [03_training_and_precision_recall.png](outputs/visualizations/03_training_and_precision_recall.png)
  - [04_actual_vs_predicted_count.png](outputs/visualizations/04_actual_vs_predicted_count.png)
  - [05_count_error_by_site.png](outputs/visualizations/05_count_error_by_site.png)
  - [06_field_examples.png](outputs/visualizations/06_field_examples.png)
- **Screenshot Halaman Aplikasi Streamlit (Full-Page Dark Mode):**
  - Halaman 1 — *Deteksi & Hitung*: [outputs/screenshots/full page/screenshot 01.png](outputs/screenshots/full%20page/screenshot%2001.png)
  - Halaman 2 — *Evaluasi Lintas Lokasi*: [outputs/screenshots/full page/screenshot 02.png](outputs/screenshots/full%20page/screenshot%2002.png)
  - Halaman 3 — *Audit Data & Contoh Lapang*: [outputs/screenshots/full page/screenshot 03.png](outputs/screenshots/full%20page/screenshot%2003.png)
