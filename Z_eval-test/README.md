# Dokumentasi Eksperimen & Pembaharuan Pipeline (Z_eval-test)

Folder `Z_eval-test/` berisi implementasi **pembaharuan eksperimen mandiri** (*solo-test/evaluation*) yang diturunkan dari modul bawaan repositori utama (`src/` dan `results/`). 

Dokumen ini merangkum seluruh perubahan teknis, perbedaan implementasi kode, serta perbandingan hasil evaluasi antara **modul bawaan (`src/` & `results/`)** dan **modul pembaharuan (`Z_eval-test/`)**.

---

## 1. Matriks Perbandingan Ringkas

| Aspek / Modul | Modul Bawaan (`src/` & `results/`) | Modul Pembaharuan (`Z_eval-test/`) | Tujuan Pembaharuan |
| :--- | :--- | :--- | :--- |
| **Path Tesseract** | Memerlukan Tesseract terdaftar di sistem PATH global | Auto-detect otomatis path Tesseract di Windows (`Program Files`, `Local AppData`, dll) | Mencegah error path pada environment Windows lokal |
| **Pembersihan Token OCR** | Standar teks langsung dari Tesseract | Filter token via `image_to_data` (membuang kata confidence rendah & non-alfanumerik) | Menekan *insertion error* akibat salah baca garis/bayangan |
| **Border Citra OCR** | Tanpa penambahan border | Penambahan border putih (*constant padding*) sebelum OCR | Mencegah teks di tepi citra terpotong oleh Tesseract |
| **Resolusi Citra (`MAX_DIM`)** | Dibatasi dinamis atau maksimum 2000 px | Ditingkatkan menjadi 2500 px | Menjaga ukuran huruf tidak terlalu kecil saat dibaca OCR |
| **Kekuatan Sharpening** | Bobot default relatif rendah (~0.15) | Ditingkatkan menjadi 0.5 (sigma 1.0) | Memperjelas kontur huruf pada kondisi foto `blur_ringan` |
| **Adaptive Thresholding ($C$)** | Konstanta $C = 22$ | Diturunkan menjadi $C = 12$ | Mencegah putusnya goresan huruf tipis atau tulisan pensil |
| **Pembersihan Garis Buku** | Melalui mode grayscale kanal Max | Ditambahkan opsi morfologi penghapusan garis horizontal (*ruled lines removal*) | Menghilangkan garis buku yang sering terbaca sebagai karakter sampah |
| **Sensitivitas Deskewing** | Toleransi sudut $\ge 2.0^\circ$ | Toleransi sudut diturunkan $\ge 1.0^\circ$ | Koreksi kemiringan dokumen menjadi lebih sensitif & presisi |
| **Metode Tuning** | Grid search 2 tahap (Stage A & B) | *Coordinate Descent* terintegrasi | Tuning parameter OCR dan preprocessing lebih cepat dan adaptif |
| **Lingkup Hasil Evaluasi** | Evaluasi skala penuh (800 sampel, analisis Wilcoxon, dsb) | Evaluasi pengujian mandiri (*ablation test subset*) | Verifikasi langsung efektivitas parameter baru per kondisi |

---

## 2. Rincian Perubahan Kode Sumber (`src/`)

### A. `src/ocr.py`
1. **Auto-Detection Path Windows**:
   Mendeteksi otomatis instalasi Tesseract di Windows pada direktori umum:
   - `D:\Program Files\Tesseract-OCR\tesseract.exe`
   - `C:\Program Files\Tesseract-OCR\tesseract.exe`
   - `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`
2. **Filtering Berbasis Confidence & Token Alfanumerik**:
   Menggunakan `pytesseract.image_to_data` untuk membaca metadata kata. Kata dengan tingkat keyakinan (*confidence*) di bawah ambang batas (`min_conf`, default 40) atau token yang tidak memiliki karakter alfanumerik akan dibuang. Hal ini secara signifikan memangkas nilai CER (*Character Error Rate*) yang membengkak karena salah mendeteksi artefak citra.
3. **Border Padding**:
   Menambahkan `cv2.copyMakeBorder` dengan warna putih di sekeliling citra sebelum dikirim ke Tesseract agar karakter di tepi halaman tidak terpotong.
4. **Parameter Fleksibel**:
   Mendukung parameterisasi langsung untuk Page Segmentation Mode (`psm=6` default satu blok teks seragam) dan `min_conf`.

### B. `src/preprocessing.py`
1. **Peningkatan Batas Dimensi (`MAX_DIM = 2500`)**:
   Menghindari *downscaling* berlebih pada citra kamera beresolusi tinggi sehingga bentuk glif huruf catatan tangan tetap utuh.
2. **Sharpening Lebih Tegas**:
   Fungsi `denoise_and_sharpen` menggunakan *unsharp masking* dengan kekuatan `amount = 0.5` untuk memulihkan ketajaman tepi huruf pada foto yang sedikit kabur.
3. **Penyempurnaan Adaptive Threshold**:
   Konstanta pengurangan $C$ diatur ke $12$ (pada bawaan sebesar $22$). Nilai $C$ yang terlalu tinggi pada versi bawaan berisiko menghilangkan tulisan bertekanan rendah (pensil/pulpen tipis).
4. **Modul Penghapusan Garis Buku (*Ruled Line Removal*)**:
   Implementasi kernel morfologi horizontal pada fungsi `apply_morphology(..., remove_lines=True)` untuk mengikis garis horizontal berulang khas buku catatan tanpa merusak struktur vertikal huruf.
5. **Sensitivitas Koreksi Kemiringan**:
   Fungsi koreksi orientasi (*deskew*) kini mengoreksi kemiringan mulai dari batas $1.0^\circ$ (versi bawaan mengabaikan kemiringan di bawah $2.0^\circ$).

### C. `src/tune.py`
* **Metode Pencarian Parameter**:
  Menggunakan pendekatan *Coordinate Descent* terpadu (tuning OCR terlebih dahulu: `psm` dan `min_conf`, dilanjutkan parameter binarisasi dan morfologi).
* **Output Ringkas**:
  Menyimpan konfigurasi terbaik ke `results/best_config.json` dan rekam jejak tuning ke `results/tuning_log.csv`.

### D. `src/evaluate.py`
* Disederhanakan untuk menjalankan pengujian ablasi secara cepat (*fast ablation run*).
* Menyediakan visualisasi progress dan kalkulasi metrik langsung per kondisi foto (`normal`, `miring`, `pencahayaan_buruk`, `blur_ringan`, `berbayang`).

---

## 3. Rincian Perbedaan Hasil Evaluasi (`results/`)

Folder `results/` pada `Z_eval-test` memuat data evaluasi eksperimen parameter baru:

* **`ablation_results.csv`**:
  Membandingkan 6 skenario pengujian utama:
  1. `Baseline (grayscale + Otsu)`
  2. `Pipeline lengkap`
  3. `Tanpa perspektif`
  4. `Tanpa sharpening`
  5. `Adaptive diganti Otsu`
  6. `Tanpa morfologi`
* **`detail_per_foto.csv`**:
  Rincian hasil OCR teks, CER, dan WER untuk setiap sampel citra di setiap skenario.
* **`per_kondisi_cer.csv` & `per_kondisi_wer.csv`**:
  Tabel perbandingan performa error rate per kondisi tantangan fisik foto.
* **`per_split.csv`**:
  Rangkuman performa rata-rata pada split pengujian (*development*).

---

## 4. Cara Menjalankan Modul Pembaharuan Ini

Jalankan perintah berikut dari folder root `PCD-Uhuy/`:

```powershell
# 1. Jalankan evaluasi ablasi pembaharuan
python -m Z_eval-test.src.evaluate

# 2. Jalankan tuning parameter mandiri
python -m Z_eval-test.src.tune --lang ind --per-kondisi 4
```
