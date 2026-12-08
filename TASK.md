# Wheat Head Detection and Counting Across Sites

Latih detektor satu kelas untuk melokalisasi malai gandum (`wheat_head`) dan menghitung malai yang terlihat per gambar. Ukur ketepatan lokasi dan hitungan pada lokasi pengambilan gambar yang disisihkan dari training. [Publikasi Global Wheat Head Detection](https://arxiv.org/abs/2005.02162)

## 1. Persiapan dan keluaran

Jadikan folder tempat `TASK.md` berada sebagai root proyek. Kerjakan tahap 1–10 dan jalankan pipeline pada dataset lokal. Simpan `dataset/raw/` dan `dataset/manifests/` sebagai sumber baca-saja. Tulis data turunan, prediksi, dan catatan eksekusi pada jalur keluaran di bawah. Pakai path relatif, termasuk pada perintah, konfigurasi, dan laporan.

1. Inventarisasi versi Python, perangkat CPU/GPU, RAM/VRAM, dan ruang kosong. Gunakan **TorchVision** (`torchvision` beserta `torch`) sebagai tech stack utama proyek ini (`torchvision.models.detection`, `torchvision.transforms.v2`, dan `torchvision.ops`), pilih lingkungan Python yang kompatibel dengan paket CPU/GPU yang dipakai, dan buat virtual environment. Simpan versi dependensi yang benar-benar dipakai di `requirements.txt`. Catat perangkat, versi framework, sumber bobot awal, dan seed. Gunakan seed 42 sebagai titik awal yang dapat diganti lewat konfigurasi.
2. Catat lisensi atau ketentuan sumber yang tersedia dan asal bobot pretrained di laporan. Kerjakan eksperimen lokal dan gunakan gambar lokal untuk uji serta visualisasi.

### Urutan eksekusi

Dari root proyek, pilih interpreter Python yang kompatibel dengan paket CPU atau GPU yang dipakai. Buat lingkungan virtual, pasang dependensi, lalu jalankan perintah berikut satu per satu. Lanjutkan setelah artefak tahap sebelumnya memenuhi pemeriksaan pada bagian terkait. Jadikan `run.py` dan `configs/project.yaml` jalur standar. Simpan path input, seed, parameter eksperimen, dan aturan evaluasi di konfigurasi agar dapat diperiksa ulang.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol artifacts/evaluation/protocol.json
$gambarUji = 'dataset/raw/global-wheat-codalab-official/arvalis_1/00ac89bb-a4e6-444a-92e5-4ec5243de209.png'
.\.venv\Scripts\python.exe run.py predict --protocol artifacts/evaluation/protocol.json --input $gambarUji --output artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol artifacts/evaluation/protocol.json
```

Perintah `evaluate --phase validation` menjalankan pembandingan di validation dan menghasilkan artefak pemilihan. Periksa hasilnya dan bekukan `protocol.json` sebelum menjalankan tahap holdout. Perintah holdout menggunakan checkpoint dan konfigurasi evaluasi dari protokol tersebut. Simpan perintah yang benar-benar dijalankan, termasuk versi interpreter dan perubahan perangkat atau parameter dari contoh di atas.

### Artefak per tahap

| Tahap | Artefak minimum dan isi |
| --- | --- |
| Persiapan | `run.py`, `configs/project.yaml`, dan `requirements.txt`. Konfigurasi mencakup path relatif, seed, split, preprocessing, eksperimen, evaluator, dan kriteria pemilihan. |
| Audit | `artifacts/data/audit.json` berisi jumlah sumber dan hasil validasi. `artifacts/data/issues.csv` memuat ID sampel, sumber, jenis masalah, keputusan, dan alasan. Simpan juga kasus yang diperbaiki dan kandidat duplikat yang ditinjau. |
| Persiapan data | `artifacts/data/splits.csv` berisi ID unik, path gambar dan anotasi, split, ID kelompok, metadata proyek yang tersedia, dan jumlah unit label valid. Simpan indeks atau anotasi hasil konversi di `artifacts/data/prepared/`. |
| Pelatihan | Dalam `artifacts/runs/<run_id>/`, simpan konfigurasi efektif, log, tabel metrik per epoch, checkpoint terbaik, dan checkpoint terakhir yang dapat dipakai untuk melanjutkan training. Simpan bukti smoke test pada run tersendiri. |
| Evaluasi | Simpan `artifacts/evaluation/protocol.json` dan keluaran di `artifacts/evaluation/<phase>/<split>/<experiment>/`. Setiap hasil mencantumkan ID run, identitas checkpoint, metrik ringkas pada `metrics.json`, tabel metrik per kelas atau irisan, dan prediksi yang bisa dirujuk melalui ID gambar. |
| Inferensi dan visualisasi | Simpan keluaran inferensi dan catatan pengujiannya di `artifacts/predictions/`. Simpan semua PNG yang disebut di bagian 8 di `visualizations/`. |
| Penyerahan | Simpan laporan hasil aktual di `final_report.md`. Sertakan kode sumber aplikasi Streamlit di `app/` dan satu PNG full-page untuk setiap halaman di `screenshots/`. |

## 2. Sumber data dan audit anotasi

- Gunakan PNG dan tujuh JSON bergaya COCO di `dataset/raw/global-wheat-codalab-official/`. Sebanyak 3.422 gambar berpasangan dengan entri JSON, dengan 145.411 bounding box. Gabungkan `images` dan `annotations` lewat `image_id` di JSON yang sama. Identifikasi gambar dengan gabungan nama subfolder dan `file_name`, karena `image_id` berlaku di dalam berkasnya.
- Baca box sebagai `[x, y, width, height]` dalam piksel dan validasi kategori `wheat_head`, luas, ukuran gambar, serta koordinat. Gunakan label di `dataset/raw/GlobalWheat2020_labels/labels/` untuk pemeriksaan silang jumlah dan koordinat pada sampel. Dokumentasikan sumber ground truth yang dipilih agar satu gambar hanya dinilai sekali.
- `arvalis_3` memiliki 46 entri gambar dalam JSON tanpa box dan tanpa TXT YOLO. Periksa sampel visual dan simpan status gambar negatif di indeks turunan jika pelabelannya tervalidasi. Empat domain `nau_1`, `uq_1`, `utokyo_1`, dan `utokyo_2` memiliki total 1.276 gambar tanpa label lokal untuk inferensi kualitatif.
- Hitung jumlah gambar, box, jenis file, distribusi hitungan per gambar, dan distribusi ukuran box per lokasi. Periksa overlay pada gambar rapat, malai terpotong, gambar negatif, dan pencahayaan bervariasi.

## 3. Pembagian data

1. Gunakan `arvalis_1`, `arvalis_2`, `arvalis_3`, dan `ethz_1` sebagai train (2.614 entri awal). Gunakan `inrae_1` sebagai validation (176). Gunakan `rres_1` dan `usask_1` sebagai holdout lintas lokasi (432 dan 200).
2. Kunci dua lokasi holdout. Cek duplikasi, grup plot, atau rangkaian pengambilan jika metadata memungkinkan. Catat cakupan data setelah audit. Sepakati kebijakan gambar tanpa box dan tanpa label, lalu terapkan secara konsisten.
3. Gunakan `inrae_1` untuk memilih checkpoint dan konfigurasi inferensi. Laporkan nilai akhir per lokasi holdout dan gabungannya. Jalankan inferensi kualitatif pada beberapa gambar tanpa label lokal.

## 4. Pemeriksaan pipeline sebelum pelatihan

1. Gunakan aturan validasi yang sama untuk audit dan konversi. Pertahankan ID gambar yang stabil dan tautkan setiap koreksi atau eksklusi ke sumbernya. Periksa hash file lintas split dan nilai kemiripan kandidat dari metadata, urutan pengambilan, atau gambar. Masukkan gambar berkaitan ke kelompok yang sama saat membuat split internal. Jika kelompok menyentuh holdout yang keanggotaannya dikunci, pertahankan keanggotaan holdout dan keluarkan anggota terkait dari train dan validation.
2. Terapkan augmentasi hanya pada train. Gunakan transformasi deterministik pada validation dan holdout. Gunakan kembali preprocessing model pada CLI inferensi dan dokumentasikan resize, padding, normalisasi, dan pemetaan balik ke dimensi asli.

### Syarat sebelum pelatihan utama

1. Cocokkan ID pada indeks, label hasil konversi, dan `splits.csv`. Setiap gambar valid yang digunakan mempunyai satu ID dan satu split. Hitung ulang jumlah gambar, anotasi valid, negatif valid, dan sampel yang dikeluarkan. Jelaskan selisih terhadap inventaris awal dari daftar masalah.
2. Simpan kriteria pengelompokan, seed, dan hasil pemeriksaan duplikat lintas split. Ulangi `prepare` dengan konfigurasi yang sama dan periksa bahwa keanggotaan serta ID kelompok identik. Simpan SHA-256 `splits.csv` bersama konfigurasi run.
3. Jalankan smoke test pada sampel dari train dan validation. Lakukan minimal satu update optimizer, satu forward validation, pemuatan checkpoint dari proses baru, serta pembuatan satu keluaran inferensi. Periksa nilai loss, ID label, bentuk tensor, dan overlay pada ukuran asli. Lanjutkan pelatihan utama setelah pengecekan lulus.

### Uji khusus proyek

- Verifikasi join COCO dengan contoh `image_id` yang berulang di file lokasi berbeda. Pastikan setiap baris tetap merujuk ke gambar yang tepat. Uji round-trip koordinat pada contoh box di tepi, satu gambar padat, dan satu gambar tanpa box yang telah ditinjau. Simpan status label secara eksplisit untuk gambar valid dengan box, negatif yang tervalidasi, serta gambar tanpa ground truth.

## 5. Training dan perbandingan model

1. Fine-tune detektor ringan pretrained dari **TorchVision** (`torchvision.models.detection`, misalnya Faster R-CNN, RetinaNet, atau FCOS dengan bobot pretrained resmi TorchVision) untuk satu kelas. Gunakan inferensi gambar utuh dan `torchvision.transforms.v2` sebagai baseline. Simpan metode resize dan padding, lalu pilih checkpoint berdasarkan mAP50–95 validation.
2. Uji inferensi berubin dengan checkpoint yang sama. Sebagai awal, gunakan tile 640 piksel dengan overlap sekitar 20% pada gambar asli 1.024 piksel bila dimensi tersebut terverifikasi. Cakup tepi gambar, balikkan resize dan padding tile, tambah offset, lalu gabungkan box tumpang tindih secara global memakai `torchvision.ops.nms` sebelum menghitung.
3. Pilih mode dan threshold berdasarkan MAE hitungan validation dengan AP serta waktu inferensi sebagai informasi pendamping. Gunakan nilai tetap saat mengevaluasi dua lokasi holdout. Hitung median jumlah malai per gambar pada train sebagai baseline hitungan konstan.

### Pelaksanaan dan pencatatan

- Rekam arsitektur, bobot awal, ukuran input, optimizer, learning rate, batch size, jumlah epoch atau update, aturan penghentian, augmentasi, seed, dan cara pemilihan checkpoint. Simpan checkpoint terbaik berdasarkan validation dan checkpoint terakhir yang dapat dilanjutkan, beserta log train dan validation per epoch.
- Jika perangkat kehabisan memori atau training terputus, lanjutkan dari checkpoint yang cocok atau sesuaikan batch size dan kapasitas model. Bila subset train diperlukan, pilih subset ber-seed yang mewakili irisan utama, rekam cakupannya, lalu jalankan ulang pembanding pada subset yang sama. Catat batasan perangkat dan eksperimen yang benar-benar selesai.

### Penguncian konfigurasi evaluasi

- Simpan anggaran eksperimen dan aturan pemilihan di konfigurasi sebelum pelatihan. Bandingkan eksperimen dengan split, evaluator, dan dukungan kelas yang sama. Untuk varian yang hanya mengubah inferensi, gunakan checkpoint yang sama dengan baseline.
- Gunakan validation untuk menyimpan tabel kandidat model atau pascaproses, metrik pemilihan, aturan jika skor seri, serta konfigurasi terpilih. Isi `artifacts/evaluation/protocol.json` dengan hash split, ID run, jalur dan SHA-256 checkpoint, split evaluasi, versi atau konfigurasi evaluator, parameter preprocessing dan pascaproses, serta konfigurasi untuk setiap pembanding akhir.
- Simpan satu hasil evaluasi per kombinasi fase, split, dan eksperimen. Jalankan ulang dengan protokol yang sama untuk memverifikasi hasil jika diperlukan. Catat kegagalan dan pemulihan pada log. Saat melanjutkan training, gunakan checkpoint terakhir yang cocok dengan konfigurasi dan split. Beri ID baru pada run dengan konfigurasi berbeda dan catat hubungan antar-run.

### Pemilihan model dan pascaproses

- Gunakan checkpoint yang sama untuk gambar utuh dan tiling. Uji threshold dan konfigurasi penggabungan pada `inrae_1`. Pilih operating point tiap mode dan mode rekomendasi berdasarkan MAE, lalu utamakan AP lebih tinggi dan latensi lebih rendah jika seri. Hitung satu median dari hitungan ground truth valid di train dan gunakan nilai yang sama sebagai pembanding di seluruh hasil validation dan holdout.

## 6. Evaluasi kedua lokasi dan analisis kesalahan

1. Untuk kedua mode inferensi, hitung mAP50–95, AP50, MAE, RMSE, dan bias `jumlah prediksi − jumlah aktual`. Sajikan hasil pada `rres_1`, `usask_1`, serta keseluruhan gambar test. Bandingkan MAE dengan baseline median train. Laporkan dukungan, batas deteksi, dan rumus agregasi antar-lokasi.
2. Definisikan tingkat kepadatan dari data train dan hitung error per tingkat pada holdout. Tinjau oklusi, pencahayaan, malai di tepi, dan malai berhimpitan. Bandingkan contoh hitung ganda akibat tile dan objek yang terlewat pada gambar utuh. Sertakan data yang mendukung tiap contoh.
3. Simpan tabel per gambar yang memuat lokasi, jumlah aktual, jumlah prediksi, dan error. Simpan box hasil kedua mode. Tinjau beberapa gambar negatif yang tervalidasi secara terpisah bila protokol yang dipakai mempunyai contoh negatif di split evaluasi.

### Rincian metrik dan pemeriksaan

- Hitung MAE sebagai rerata nilai mutlak error, RMSE sebagai akar rerata kuadrat error, dan bias sebagai rerata error bertanda. Untuk hasil gabungan, hitung ulang metrik dengan menggabungkan prediksi dan ground truth seluruh gambar dari kedua lokasi. Sajikan metrik per lokasi untuk menilai variasi antarlokasi. Gunakan konfigurasi evaluator yang sama untuk AP. Hitung jumlah malai setelah threshold dan penggabungan sesuai operating point.

## 7. Inferensi dan verifikasi keluaran

Jalankan CLI dari proses baru dengan protokol yang memuat checkpoint dan konfigurasi terpilih. Uji satu gambar valid, satu folder, path yang tidak ditemukan, dan file rusak atau format yang tidak didukung. Pada folder dengan campuran input valid dan rusak, simpan hasil input valid serta status per file. Jaga file sumber dan beri nama keluaran yang unik untuk input yang berpotensi memiliki nama sama.

Catat tiap pengujian di `artifacts/predictions/verification.csv` dengan perintah, status, pesan kesalahan bila ada, dan jalur keluaran. Uji prediksi kosong dengan input yang sesuai atau threshold dari salinan protokol khusus pengujian. Gunakan protokol terpilih untuk menghasilkan contoh final. Hasil yang diharapkan untuk prediksi tanpa deteksi adalah daftar box kosong dan hitungan nol bila proyek menghasilkan hitungan.

Ekspor overlay dari model, JSON dengan box, confidence, lokasi jika diketahui, dan hitungan per gambar, serta CSV ringkasan untuk input folder. Verifikasi hitungan akhir terhadap jumlah box yang lolos pascaproses. Simpan contoh gambar tanpa label dengan penanda bahwa hasilnya kualitatif.

## 8. Visualisasi PNG wajib

Simpan semua file berikut di `visualizations/`.

| File PNG | Isi |
| --- | --- |
| `01_site_coverage.png` | Jumlah gambar dan box per lokasi dan split, serta lokasi inferensi kualitatif. |
| `02_wheat_heads_per_image.png` | Distribusi jumlah malai per gambar dan kelompok kepadatan. |
| `03_training_and_precision_recall.png` | Kurva training dan precision–recall pada split yang diberi label jelas. |
| `04_actual_vs_predicted_count.png` | Scatter aktual dan prediksi dengan garis diagonal dan penanda lokasi. |
| `05_count_error_by_site.png` | MAE dan bias per lokasi, pembanding median train, serta jumlah gambar. |
| `06_field_examples.png` | Ground truth, prediksi, dan hitungan pada kondisi padat, terhalang, atau dekat batas gambar. |

Buat ulang visualisasi lewat CLI dari metrik dan prediksi yang tersimpan. Ekspor PNG dengan judul, label sumbu, satuan, legenda, dan nama split yang jelas. Gunakan warna dan skala yang konsisten. Sertakan contoh berhasil dan gagal beserta ID gambar dan alasan pemilihannya. Buka semua PNG setelah ekspor dan cocokkan angka, dukungan sampel, dan judul panel dengan data pendukung. Catat temuan tiap PNG di `final_report.md`.

## 9. Aplikasi Streamlit wajib

Buat aplikasi Streamlit agar pengguna dapat mengunggah foto petak dan memeriksa box serta hitungan secara interaktif. Tampilkan gambar asli, overlay, jumlah malai, dan opsi unduh hasil. Ikuti langkah berikut.

1. Simpan sumber aplikasi di `app/`, atur dark mode pada semua halaman, dan gunakan checkpoint serta preprocessing CLI yang sudah lolos verifikasi.
2. Uji navigasi dan fitur utama dengan input valid, input tidak valid, hasil kosong, serta perubahan kontrol yang tersedia. Pastikan model dan hasil contoh dapat dimuat saat aplikasi dijalankan dari petunjuk dalam laporan.
3. Buat inventaris halaman. Buka setiap halaman secara bergantian, tampilkan data atau hasil yang representatif, lalu tunggu font, gambar, grafik, dan prediksi selesai dimuat. Ambil satu **screenshot PNG full-page untuk setiap halaman**, dari bagian paling atas sampai bagian paling bawah. Jika ada panel dengan scroll internal, perluas tampilan yang relevan supaya kontennya ikut tertangkap. Simpan dengan nama halaman yang jelas di `screenshots/`.
4. Buka setiap PNG dan cocokkan dengan inventaris halaman. Pastikan dark mode terlihat, seluruh bagian tercakup, serta teks, gambar, dan grafik utuh dan rapi. Ulangi tangkapan yang terpotong, menampilkan area kosong saat loading, atau berisi elemen tumpang tindih. Tautkan seluruh screenshot dan perintah untuk menjalankan aplikasi di laporan.

## 10. Laporan akhir dan verifikasi

Tulis `final_report.md` di folder ini dalam Bahasa Indonesia dengan H1 yang sama dengan judul proyek di atas. Susun isinya dalam urutan berikut.

1. **Ringkasan hasil.** Nyatakan tujuan, model terpilih, hasil utama pada split akhir, dan keterbatasan yang memengaruhi interpretasi.
2. **Data dan kualitas.** Jelaskan format, sumber, aturan label, unit prediksi, jumlah gambar dan anotasi per split, kebijakan eksklusi atau perbaikan, serta hasil pemeriksaan kebocoran.
3. **Metode dan eksperimen.** Jelaskan baseline, perubahan yang diuji, konfigurasi penting, kriteria pemilihan pada validation, perangkat, dan bukti eksekusi.
4. **Hasil dan analisis kesalahan.** Sajikan tabel validation dan test yang berlabel jelas, metrik per kelas atau irisan yang relevan beserta dukungannya, contoh kegagalan, dan batas generalisasi. Tandai metrik tak terdefinisi sebagai `N/A` dengan alasan.
5. **Reproduksi dan artefak.** Sertakan perintah aktual untuk instalasi, audit, persiapan data, train, evaluasi, inferensi, dan ekspor grafik. Tautkan file konfigurasi, manifest split, checkpoint, metrik, prediksi, dan PNG menggunakan jalur relatif. Sertakan petunjuk menjalankan aplikasi Streamlit dan tautan ke screenshot setiap halaman.

Sebelum menyatakan pekerjaan selesai, periksa setiap butir berikut menggunakan artefak yang disebutkan.

- [ ] Dependensi tercatat, konfigurasi dapat dibaca, dan perintah dari root proyek telah dijalankan dengan input yang didokumentasikan.
- [ ] Audit merekonsiliasi jumlah gambar dan anotasi. Manifest split dapat dibuat ulang, pemeriksaan kebocoran tercatat, dan hash split sama dengan yang dipakai run serta evaluator.
- [ ] Smoke test lulus. Baseline dan pembanding sesuai rancangan proyek telah dijalankan. Log, metrik per epoch, checkpoint terbaik, serta checkpoint terakhir tersedia untuk setiap model yang dilatih.
- [ ] Protokol berdasarkan validation tersedia. Checkpoint dan pengaturan yang tercatat dapat dimuat ulang. Semua holdout dan irisan wajib memiliki metrik, jumlah sampel, serta prediksi pada ruang koordinat asli.
- [ ] Uji CLI mencakup input tunggal, folder, kesalahan input, dan keluaran kosong yang dapat diuji. Hasil tertulis cocok dengan overlay atau mask.
- [ ] Semua PNG wajib dibuat ulang dari artefak tersimpan, telah dibuka, dan cocok dengan tabel, split, serta contoh yang dirujuk.
- [ ] Aplikasi Streamlit dapat dijalankan, dark mode berfungsi, dan setiap halaman memiliki PNG full-page yang sudah diperiksa.
- [ ] `final_report.md` melaporkan hasil aktual, batasan, log kegagalan yang berpengaruh, perintah reproduksi, dan tautan relatif yang telah diuji.

Jika suatu tahap gagal, simpan log, perbaiki penyebabnya, dan lanjutkan dari artefak terakhir yang valid. Untuk kendala yang masih menghalangi hasil wajib, tulis tahap, penyebab, upaya pemulihan, dan bukti yang sudah tersedia. Tandai butir yang terdampak sebagai belum selesai.
