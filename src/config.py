"""
Konfigurasi yang DIBEKUKAN dan dipakai semua skenario.

- OCR_CONFIG sama untuk semua skenario (proposal 5.4.5).
- PARAMS adalah parameter pipeline usulan (S1) hasil tuning pada split
  development (src/tune.py -> results/tuning_dev.csv). Skenario ablasi
  A1-A4 memakai parameter yang sama, hanya satu tahap dimatikan/diganti.
  Jangan mengubah nilai ini berdasarkan hasil split test.
"""

OCR_LANG = "ind"
OCR_CONFIG = "--oem 1 --psm 6"

PARAMS = {
    # tahap 1 - koreksi perspektif
    "min_gain": 0.9,
    # konversi grayscale: "luma" atau "max" (memudarkan garis buku biru)
    "gray_mode": "max",
    # tahap 2 - unsharp masking
    "sharpen_amount": 1.0,
    "sharpen_sigma": 2.0,
    # tahap 3 - adaptive threshold
    "thresh_method": "background",
    "block_frac": 0.01,
    "c": 15,
    "sauvola_k": 0.2,
    # tahap 4 - morfologi
    "remove_lines": False,
    "line_frac": 0.08,
    "morph_kernel": 3,
}
