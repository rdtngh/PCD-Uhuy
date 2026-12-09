# Tugas Besar Pengolahan Citra Digital (IF25-40410)

## Perbaikan Kualitas Citra Foto Catatan Kuliah untuk Peningkatan Akurasi Optical Character Recognition Berbasis Koreksi Perspektif dan Adaptive Thresholding

Kelompok RGB | Kelas RA | Topik 6

## Ringkasan

Repository ini digunakan untuk melihat bagaimana foto catatan kuliah diproses sebelum dibaca dengan Tesseract OCR, membandingkan hasilnya dengan baseline, dan mencoba demo Streamlit. Dataset mencakup lima kondisi foto: normal, miring, kurang cahaya, bayangan sebagian, dan blur ringan. Sepanjang README ini, S0 merujuk pada baseline grayscale + Otsu, sedangkan S1 merujuk pada metode usulan.

Untuk mengikuti urutan kerja S1, buka `src/pipeline.py`. Pipeline menjalankan tahap-tahap berikut:

1. Koreksi perspektif dengan deteksi kertas berbasis GrabCut dan validasi skor kelurusan baris sebelum warp diterima.
2. Konversi grayscale, Gaussian blur 3x3, lalu unsharp masking.
3. Adaptive thresholding dengan metode `background`.
4. Morfologi opening dan closing.

Jika Anda ingin melihat cara kerja tiap tahap, periksa `src/preprocessing.py`. Nilai parameter yang dipakai pipeline tersimpan di `src/config.py`.

## Anggota Kelompok

| Nama | NIM | Peran |
| --- | --- | --- |
| Raditya Alrasyid Nugroho | 123140125 | Project Lead |
| Bening Apni Prameswari | 123140089 | Data Engineer & Annotator |
| Ahmad Aufamahdi Salam | 123140092 | Computer Vision Engineer |
| Muhammad Fadhel | 123140106 | Evaluation & QA Analyst |
| Rian Rafael Sangap Tamba | 123140190 | Application Engineer |

## Struktur Repo

```text
PCD-Uhuy/
|-- data/
|   |-- images/                    # 100 foto
|   |-- ground truth 100 citra/    # 20 transkripsi, satu per halaman
|   |-- metadata 100 citra.csv
|-- src/
|   |-- config.py                  # konfigurasi OCR dan parameter S1
|   |-- preprocessing.py           # fungsi preprocessing
|   |-- baseline.py                # S0, S0b, S0r
|   |-- pipeline.py                # S1 dan saklar ablasi
|   |-- ocr.py                     # pemanggilan Tesseract dan confidence
|   |-- metrics.py                 # CER/WER
|   |-- tune.py                    # tuning pada development
|   |-- evaluate.py                # evaluasi skenario dan statistik
|   |-- plots.py                   # pembuatan grafik
|-- tests/test_metrics.py
|-- results/                       # hasil evaluasi utama dan grafik
|-- Z_eval-test/                    # eksperimen subset terpisah
|-- app/                            # demo Streamlit
```

## Instalasi

Versi paket dikunci di `requirements.txt` berdasarkan lingkungan yang diuji dengan Python 3.13; Python 3.11 atau lebih baru diperlukan karena `numpy` 2.x tidak mendukung versi lebih lama.

Sebelum menjalankan program, pasang dependensi Python dari root repo:

```bash
pip install -r requirements.txt
```

Selain paket Python, siapkan Tesseract OCR dan data bahasa Indonesia (`ind`). Jika Anda memakai Windows dan executable tidak ditemukan di `PATH`, `src/ocr.py` akan mencoba mencari Tesseract di lokasi default Program Files. Untuk lokasi lain, atur environment variable `TESSERACT_CMD`.

Periksa `src/config.py` untuk konfigurasi yang dipakai kode: bahasa `ind` dan argumen `--oem 1 --psm 6`. Perlu diingat, repo tidak mencatat versi executable Tesseract yang menghasilkan CSV di `results/`, jadi nomor versi tersebut tidak dapat dipastikan dari artefak yang tersedia.

## Dataset

Untuk memahami pasangan foto dan transkripsinya, lihat `data/metadata 100 citra.csv`. File ini memiliki 100 baris dan kolom `filename`, `page_id`, `condition`, `ground_truth`, serta `split`. Dataset terdiri dari 20 halaman dengan lima kondisi per halaman. Nama foto memakai pola `foto <halaman>.<kode kondisi>.jpg`; kode 1-5 berturut-turut berarti normal, miring, kurang cahaya, bayangan sebagian, dan blur ringan. Setiap halaman memiliki satu transkripsi bernama `<page_id>.txt` di `data/ground truth 100 citra/`.

Saat membaca hasil, gunakan pembagian per halaman berikut agar development dan test tidak tercampur:

- Development: halaman 1-12, 60 foto.
- Test: halaman 13-20, 40 foto.

Angka di atas adalah hitungan dari metadata dan file yang tersedia pada checkout ini.

## Skenario Evaluasi

Gunakan tabel berikut untuk membedakan skenario. Definisi ini mengikuti `src/evaluate.py` dan `src/pipeline.py`:

| Skenario | Perlakuan |
| --- | --- |
| S0 | Baseline grayscale + Otsu global. |
| S1 | Pipeline usulan lengkap. |
| A1 | S1 tanpa koreksi perspektif. |
| A2 | S1 tanpa denoise/sharpening. |
| A3 | Adaptive thresholding diganti Otsu. |
| A4 | S1 tanpa morfologi. |
| S0b | Grayscale langsung ke OCR. |
| S0r | Citra berwarna asli langsung ke OCR. |

Agar perbandingan antarskenario adil, evaluasi memakai konfigurasi OCR yang sama. Kode menghitung koreksi perspektif sekali, lalu memakai hasilnya pada S1 dan ablasi yang memerlukannya. A1 berjalan dari foto asli tanpa koreksi perspektif.

## Aturan Pengukuran

Untuk mengetahui bagaimana skor dihitung, lihat `src/metrics.py`. Aturannya adalah:

- Sebelum dibandingkan, teks diubah menjadi huruf kecil dan rangkaian whitespace diringkas menjadi satu spasi.
- CER menghitung jarak edit karakter, lalu membaginya dengan jumlah karakter pada reference yang sudah dinormalisasi.
- WER memisahkan kata berdasarkan spasi dan membuang tanda baca di tepi kata. Jarak edit antarkata dibagi jumlah kata reference.
- Jika OCR tidak menghasilkan teks, skornya CER = WER = 1. Jika reference kosong, fungsi metrik mengeluarkan `ValueError`.
- Untuk ringkasan utama, baca rata-rata per foto (macro). CSV juga menyediakan median, simpangan baku, dan metrik corpus-level.
- Untuk uji statistik test, unit analisisnya halaman (8 halaman), bukan setiap foto secara terpisah. Kode menghitung CI 95% dengan cluster bootstrap, menjalankan Wilcoxon berpasangan, lalu menerapkan koreksi Holm.

## Tuning

Bagian tuning ini membantu Anda menelusuri asal parameter di `src/config.py`. Tuning memakai split development. Ringkasan Stage A ada di `results/tuning_dev_stageA_top10.txt`. Catatan di file tersebut menjelaskan bahwa tabel disalin dari log setelah proses dihentikan saat Stage B. Sepuluh konfigurasi teratas memiliki CER mean 0.7801-0.7871; konfigurasi `background frac=0.01 sharp=1.0 gray=max` tercatat memiliki CER 0.7836. Karena CSV per foto Stage A tidak tersedia di `results/`, Anda tidak dapat menghitung ulang angka Stage A dari artefak tersebut.

Untuk Stage B, buka `results/tuning_dev_stageB_summary.csv`. Baris terbaik memakai kernel morfologi 3x3 tanpa penghapusan garis, dengan CER mean 0.7615, median 0.7476, WER mean 1.3627, dan n=60. Untuk hasil evaluasi S1 pada split development, `results/ablation_results.csv` mencatat CER mean 0.747 dan WER mean 1.289. Angka tuning Stage B dan evaluasi S1 development berasal dari keluaran berbeda; saat mengutip hasil, sebutkan file sumbernya.

Repo tidak menyimpan catatan waktu eksekusi tuning atau evaluasi yang bisa dipakai untuk memverifikasi durasinya.

## Hasil Evaluasi Utama

Gunakan tabel berikut untuk membandingkan CER dan WER pada masing-masing split. Angka berasal dari `results/ablation_results.csv` dan ditampilkan hingga tiga angka desimal; buka CSV tersebut jika Anda memerlukan presisi penuhnya.

### Development (60 foto per skenario)

| Skenario | CER mean | CER median | WER mean |
| --- | ---: | ---: | ---: |
| S0 Baseline (grayscale + Otsu) | 0.786 | 0.750 | 1.385 |
| S1 Metode usulan | 0.747 | 0.748 | 1.289 |
| A1 Tanpa perspektif | 0.766 | 0.742 | 1.351 |
| A2 Tanpa sharpening | 0.744 | 0.744 | 1.277 |
| A3 Adaptive diganti Otsu | 0.762 | 0.748 | 1.301 |
| A4 Tanpa morfologi | 0.761 | 0.750 | 1.260 |
| S0b Grayscale langsung OCR | 0.784 | 0.751 | 1.417 |
| S0r Citra asli langsung OCR | 0.784 | 0.739 | 1.454 |

### Test (40 foto per skenario)

| Skenario | CER mean | CER median | WER mean |
| --- | ---: | ---: | ---: |
| S0 Baseline (grayscale + Otsu) | 0.813 | 0.751 | 1.521 |
| S1 Metode usulan | 0.755 | 0.755 | 1.287 |
| A1 Tanpa perspektif | 0.747 | 0.741 | 1.316 |
| A2 Tanpa sharpening | 0.754 | 0.772 | 1.289 |
| A3 Adaptive diganti Otsu | 0.765 | 0.767 | 1.322 |
| A4 Tanpa morfologi | 0.748 | 0.751 | 1.255 |
| S0b Grayscale langsung OCR | 0.811 | 0.746 | 1.582 |
| S0r Citra asli langsung OCR | 0.840 | 0.751 | 1.678 |

### Test menurut kondisi

Untuk melihat pengaruh kondisi foto, bandingkan CER mean dari `results/per_kondisi_cer.csv` dan WER mean dari `results/per_kondisi_wer.csv` pada tabel berikut:

| Kondisi | S0 CER | S1 CER | S0 WER | S1 WER |
| --- | ---: | ---: | ---: | ---: |
| normal | 0.774 | 0.777 | 1.383 | 1.307 |
| miring | 0.861 | 0.717 | 1.788 | 1.233 |
| kurang_cahaya | 0.862 | 0.849 | 1.601 | 1.425 |
| bayangan_sebagian | 0.768 | 0.710 | 1.302 | 1.197 |
| blur_ringan | 0.801 | 0.719 | 1.533 | 1.272 |

CER S1 lebih rendah dari S0 pada kondisi kurang cahaya (0.849 vs 0.862), tetapi selisihnya kecil. Pada kondisi normal, CER S1 sedikit lebih tinggi dari S0 (0.777 vs 0.774). Angka per kondisi ini bersifat deskriptif; tabel tersebut tidak menguji signifikansi untuk setiap kondisi.

### Statistik dan target proposal

Untuk menilai perbedaan S1 dan S0 pada split test, gunakan statistik pada `results/stats_test.csv`:

| Metrik | Penurunan relatif | CI 95% selisih mean | Win rate S1 | Wilcoxon per halaman | Holm |
| --- | ---: | ---: | ---: | ---: | ---: |
| CER | 7.2234% | 0.0154–0.1160 | 72.5% | p=0.0391 | p=0.1953 |
| WER | 15.4160% | 0.0754–0.4793 | 75.0% | p=0.0078 | p=0.0391 |

Gunakan `results/targets.csv` untuk memeriksa target proposal. Target penurunan CER >=30% **tidak tercapai** (7.2%), begitu juga target penurunan WER >=25% **tidak tercapai** (15.4%). Target jumlah data >=60 foto dan >=4 kondisi tercapai (100 foto, 5 kondisi). Target minimal empat skenario ablasi juga tercapai melalui A1-A4.

Untuk mengetahui seberapa sering hasil koreksi perspektif diterima, lihat `results/perspective_success.csv`: miring 95.0%, normal 10.0%, kurang cahaya 70.0%, bayangan sebagian 75.0%, dan blur ringan 60.0%. Persentase ini menunjukkan status warp, bukan akurasi OCR.

Jika Anda memerlukan hasil setiap foto, buka `results/detail_per_foto.csv`. Ringkasan kondisi dan statistik tersedia di CSV yang disebut di atas, sedangkan grafik ada di `results/figures/`.

## Artefak Sebelum/Sesudah dan Eksperimen Subset

Anda juga akan menemukan `results/perbandingan_sebelum_sesudah.csv`, yang berisi ringkasan berlabel sebelum/sesudah dengan n=20 pada setiap baris. Perlakukan file ini sebagai artefak terpisah: CSV tidak menjelaskan cukup detail untuk menyamakannya dengan split test utama yang berisi 40 foto. Rincian versi "sebelum" ada di `results/sebelum/detail_per_foto_cleaning.csv`.

Folder `Z_eval-test/` menyimpan eksperimen subset dengan kode dan hasil berbeda dari pipeline utama. CSV di folder itu memuat lima foto dari halaman 1 (development) untuk enam skenario. Jadi, jangan gabungkan hasilnya dengan evaluasi utama yang mencakup 100 foto atau dengan hasil test yang mencakup 40 foto; hasil subset tersebut juga tidak menjadi dasar statistik test di atas.

## Keterbatasan

Saat membahas keterbatasan, Anda dapat merujuk pada CER mean S1 sebesar 0.755 dan WER mean 1.287 pada test. Skor tersebut menunjukkan masih ada banyak perbedaan antara hasil OCR dan transkripsi reference. CER juga berbeda menurut kondisi: S1 sedikit lebih rendah dari S0 pada kondisi kurang cahaya, tetapi sedikit lebih tinggi pada kondisi normal. Namun, eksperimen di repo ini tidak mengisolasi penyebab kesalahan OCR dan tidak membandingkan Tesseract dengan mesin OCR tulisan tangan lain. Jadi, hindari menyimpulkan penyebab spesifik yang belum diuji.

## Menjalankan

Jalankan perintah berikut dari root repo. Pilih perintah sesuai pekerjaan yang ingin Anda lakukan:

```bash
python -m tests.test_metrics
python -m src.tune --workers 2
python -m src.evaluate --workers 2
python -m src.evaluate --from-csv
python -m src.plots
streamlit run app/app.py
```

Saat menjalankan `src.evaluate`, Anda dapat memilih `--split all|development|test`, membatasi jumlah foto dengan `--limit N`, menentukan bahasa melalui `--lang ind`, dan mengatur proses paralel dengan `--workers N`. Tambahkan `--from-csv` jika Anda hanya ingin menghitung ulang ringkasan dari `results/detail_per_foto.csv` tanpa menjalankan OCR lagi.

## Demo Streamlit

- Di sidebar, pilih **Unggah foto** untuk memakai JPG/PNG sendiri atau **Contoh dari dataset** untuk memilih foto yang tersedia. Jika memakai contoh dataset, aplikasi akan memuat ground truth halaman tersebut secara otomatis.
- Contoh dataset diberi label `dev` (halaman 1-12, tempat parameter ditala) atau `test` (halaman 13-20). Demo dibuka pada `foto 19.2.jpg` (miring, data uji). Metode S1 lebih baik pada 29 dari 40 foto uji (72.5%), bukan semuanya.
- Jika Anda memakai Windows dan Tesseract tidak terdaftar di `PATH`, aplikasi mencoba pencarian lokasi default melalui `src/ocr.py`. Atur `TESSERACT_CMD` bila executable berada di lokasi lain.
- Jika Tesseract atau data bahasa Indonesia belum tersedia, Anda tetap dapat melihat tahapan preprocessing dan mengunduh hasil S1 sebagai PNG. Fitur OCR akan menampilkan panduan instalasi.
- Masukkan teks ground truth untuk meminta demo menghitung CER dan WER. Perhitungannya mengikuti aturan di `src/metrics.py`.
