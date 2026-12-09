# Tugas Besar Pengolahan Citra Digital (IF25-40410)

## Judul
Perbaikan Kualitas Citra Foto Catatan Kuliah untuk Peningkatan Akurasi Optical Character Recognition Berbasis Koreksi Perspektif dan Adaptive Thresholding

Kelompok RGB · Kelas RA · Topik 6

## Ringkasan
Pipeline pengolahan citra untuk memperbaiki foto catatan kuliah tulisan tangan hasil kamera ponsel (normal, miring, kurang cahaya, bayangan sebagian, blur ringan) sebelum dikenali Tesseract OCR, dibandingkan dengan baseline klasik grayscale + Otsu.

Tahap pipeline usulan (S1):

1. **Koreksi perspektif**: deteksi kertas dengan segmentasi GrabCut, lalu transformasi perspektif. Warp hanya diterima bila baris tulisan menjadi lebih horizontal (validasi *projection profile*), sehingga foto yang sudah terpotong rapat tidak dirusak.
2. **Denoise + sharpening**: Gaussian 3×3 lalu unsharp masking.
3. **Adaptive thresholding berbasis estimasi latar lokal**: latar kertas B(x) diestimasi dengan closing + Gaussian, ambang lokal T(x) = r·B(x) dengan rasio r dipilih otomatis oleh Otsu pada citra ternormalisasi.
4. **Morfologi**: opening + closing 3×3 untuk membersihkan bintik dan menyambung goresan.

## Anggota Kelompok

| Nama | NIM | Peran |
| --- | --- | --- |
| Raditya Alrasyid Nugroho | 123140125 | Project Lead |
| Bening Apni Prameswari | 123140089 | Data Engineer & Annotator |
| Ahmad Aufamahdi Salam | 123140092 | Computer Vision Engineer |
| Muhammad Fadhel | 123140106 | Evaluation & QA Analyst |
| Rian Rafael Sangap Tamba | 123140190 | Application Engineer |

## Struktur Repo

```
PCD-Uhuy/
├── data/
│   ├── images/                    # 100 foto (data primer): foto <halaman>.<kondisi>.jpg
│   ├── ground truth 100 citra/    # 20 transkripsi (.txt), satu per halaman
│   └── metadata 100 citra.csv     # filename, page_id, condition, ground_truth, split
├── src/
│   ├── config.py        # konfigurasi OCR + parameter S1 yang DIBEKUKAN
│   ├── preprocessing.py # perspektif, sharpening, threshold, morfologi
│   ├── baseline.py      # S0 (Otsu), S0b (grayscale), S0r (citra asli)
│   ├── pipeline.py      # pipeline usulan, tiap tahap bisa dimatikan (ablasi)
│   ├── ocr.py           # pemanggilan Tesseract + confidence
│   ├── metrics.py       # CER/WER (Levenshtein, tanpa dependensi luar)
│   ├── tune.py          # tuning parameter di split development
│   ├── evaluate.py      # semua skenario + statistik
│   └── plots.py         # grafik untuk laporan/slide
├── tests/test_metrics.py  # uji mandiri metrik
├── results/               # CSV hasil + results/figures/*.png
└── app/
    ├── app.py           # demo Streamlit
    └── core.py          # logika demo (tanpa Streamlit)
```

## Instalasi

```bash
pip install -r requirements.txt
```

Tesseract 5 dan data bahasa Indonesia diinstal terpisah:

- **Ubuntu/Colab:** `sudo apt install tesseract-ocr tesseract-ocr-ind`
- **Arch:** `sudo pacman -S tesseract tesseract-data-ind`
- **Windows:** installer dari https://github.com/UB-Mannheim/tesseract/wiki (centang bahasa Indonesian)
- **macOS:** `brew install tesseract tesseract-lang`

Hasil di `results/` dibuat dengan Tesseract 5.0.0, bahasa `ind`, konfigurasi `--oem 1 --psm 6`.

## Dataset

Data primer: 20 halaman catatan × 5 kondisi = 100 foto. Label kondisi di metadata: `normal`, `miring`, `kurang_cahaya` (= "pencahayaan redup" di proposal), `bayangan_sebagian`, `blur_ringan`.

Pembagian per halaman: **development** = halaman 1–12 (60 foto), **test** = halaman 13–20 (40 foto).

## Menjalankan

Semua perintah dijalankan dari root repo.

```bash
python -m tests.test_metrics            # uji mandiri CER/WER
python -m src.tune --workers 2          # tuning (hanya split development), ±1 jam
python -m src.evaluate --workers 2      # semua skenario di 100 foto, ±25 menit
python -m src.evaluate --from-csv       # hitung ulang ringkasan tanpa OCR ulang
python -m src.plots                     # grafik ke results/figures/
streamlit run app/app.py                # demo
```

Opsi `evaluate`: `--split all|development|test`, `--limit N`, `--lang ind`, `--workers N`.

### Menjalankan Demo Streamlit

```bash
streamlit run app/app.py
```

- Pilih **Unggah foto** (JPG/PNG) atau **Contoh dari dataset** di sidebar (ground truth dimuat otomatis untuk contoh dataset).
- Di Windows, jika `tesseract` belum ada di `PATH`, aplikasi otomatis mencari `C:\Program Files\Tesseract-OCR\tesseract.exe` atau membaca environment variable `TESSERACT_CMD`.
- Jika Tesseract atau data bahasa `ind` belum tersedia, tahapan pengolahan citra dan unduh hasil S1 (PNG) tetap berjalan, sedangkan bagian OCR menampilkan panduan instalasi.

## Aturan Pengukuran

- Normalisasi teks yang sama untuk semua skenario: huruf kecil, spasi/baris baru diringkas.
- Kata = token di antara spasi, tanda baca di tepi kata dibuang.
- OCR kosong → CER = WER = 1.
- Agregasi utama: rata-rata per citra (macro). Corpus-level, median, dan simpangan baku ada di `results/ablation_results.csv`.
- Unit analisis statistik = halaman (8 halaman test): CI 95% dengan cluster bootstrap, uji Wilcoxon berpasangan, koreksi Holm.

## Tuning (split development)

Parameter dipilih hanya dari split development, lalu dibekukan di `src/config.py` sebelum split test dijalankan.

- **Tahap A** (24 konfigurasi; 10 teratas di `results/tuning_dev_stageA_top10.txt`): semua konfigurasi "background" teratas berselisih ≤ 0,007 CER (0,780–0,787), sehingga praktis setara. Yang dipilih adalah `block_frac=0.01, sharpening 1.0, gray=max` (CER 0,7836, selisih 0,0035 dari yang terbaik). Alasannya, semua tahap proposal tetap aktif dan prosesnya sekitar 7× lebih cepat dibanding `block_frac=0.04` (0,7 vs 5,6 detik per foto), yang penting untuk demo. Metode Gaussian adaptive dan Sauvola kalah.
- **Tahap B** (`results/tuning_dev_stageB_summary.csv`): morfologi 3×3 tanpa penghapusan garis buku terbaik (CER 0,7615). Penghapusan garis buku justru memperburuk hasil karena huruf tulisan tangan duduk tepat di atas garis.

## Hasil (split test, 40 foto)

| Skenario | CER mean | CER median | WER mean |
| --- | --- | --- | --- |
| S0 Baseline (grayscale + Otsu) | 1,002 | 0,806 | 1,874 |
| **S1 Metode usulan** | **0,933** | 0,824 | **1,531** |
| A1 Tanpa perspektif | 0,885 | 0,774 | 1,550 |
| A2 Tanpa sharpening | 0,937 | 0,841 | 1,526 |
| A3 Adaptive → Otsu | 0,925 | 0,811 | 1,534 |
| A4 Tanpa morfologi | 0,891 | 0,829 | 1,472 |
| S0b Grayscale langsung OCR | 1,006 | 0,800 | 1,965 |
| S0r Citra asli langsung OCR | 1,059 | 0,858 | 2,188 |

S1 vs S0: CER turun **6,9%** relatif (CI 95% selisih 0,015–0,154; win rate 70%; Wilcoxon per halaman p = 0,023, Holm p = 0,117). WER turun **18,3%** relatif (Holm p = 0,039). Target proposal (CER −30%, WER −25%) **tidak tercapai**. Selisih antara S1 dan ablasi A1–A4 di split test tidak signifikan (semua Holm p = 1,0).

Rincian: `results/stats_test.csv`, `results/targets.csv`, `results/per_kondisi_*.csv`, `results/perspective_success.csv` (warp diterima pada 95% foto miring, 10% foto normal).

**Keterbatasan utama.** Tesseract dilatih untuk teks cetak. Pada tulisan tangan, CER absolut tetap sekitar 0,8–1,0 di semua skenario walaupun hasil binarisasi sudah bersih secara visual (lihat `results/figures/tahapan_*.png`). Efek tiap tahap pengolahan citra jadi tertutup oleh batas kemampuan mesin OCR.
