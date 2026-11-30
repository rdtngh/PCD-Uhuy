"""
Wrapper pemanggilan Tesseract OCR.

Perubahan dari versi awal:
- Memakai image_to_data, sehingga kata dengan confidence rendah dan token non-alfanumerik
  (hasil salah baca garis buku, bayangan, noda) dibuang. Ini menekan "insertion" yang
  membuat CER bisa melebihi 1.0 pada foto yang jelek dan menaikkan rata-rata.
- Mode segmentasi (psm) dan ambang confidence dijadikan parameter (bisa dituning
  lewat tune.py). Default psm 6 (satu blok teks) umumnya lebih stabil untuk
  halaman catatan daripada psm 3 yang sering "kehilangan" baris pada foto miring/bergaris.
- Menambah border putih agar teks di tepi citra tidak terpotong oleh Tesseract.
"""
import os
import shutil

import cv2
import numpy as np
import pytesseract

# Auto-detect Tesseract path di Windows jika belum ada di PATH
if os.name == "nt" and shutil.which("tesseract") is None:
    for default_path in [
        r"D:\Program Files\tesseract.exe",
        r"D:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]:
        if os.path.exists(default_path):
            pytesseract.pytesseract.tesseract_cmd = default_path
            break

# Auto-detect folder tessdata lokal jika ada
local_tessdata = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tessdata"))
if os.path.exists(local_tessdata) and "TESSDATA_PREFIX" not in os.environ:
    os.environ["TESSDATA_PREFIX"] = local_tessdata

# Parameter default (nilai terbaik hasil tune.py boleh dimasukkan di sini)
OCR_PSM = 6          # 3 = otomatis penuh, 4 = kolom, 6 = satu blok, 11 = teks tersebar
OCR_MIN_CONF = 40    # kata dengan confidence < nilai ini dibuang (0 = tidak difilter)
BORDER_PX = 30


def _pad(image: np.ndarray) -> np.ndarray:
    value = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(image, BORDER_PX, BORDER_PX, BORDER_PX, BORDER_PX,
                              cv2.BORDER_CONSTANT, value=value)


def run_ocr(image: np.ndarray, lang: str = "ind", psm: int = None, min_conf: float = None) -> str:
    """
    Menjalankan Tesseract OCR pada citra yang sudah diproses, lalu membuang
    kata ber-confidence rendah dan token tanpa huruf/angka.
    Jika semua kata tersaring, dipakai hasil mentah supaya tidak kosong.
    """
    psm = OCR_PSM if psm is None else psm
    min_conf = OCR_MIN_CONF if min_conf is None else min_conf
    config = f"--psm {psm}"
    img = _pad(image)

    data = pytesseract.image_to_data(
        img, lang=lang, config=config, output_type=pytesseract.Output.DICT
    )

    baris = {}
    for i, tok in enumerate(data["text"]):
        tok = tok.strip()
        if not tok:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < min_conf:
            continue
        if not any(ch.isalnum() for ch in tok):
            continue
        kunci = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        baris.setdefault(kunci, []).append(tok)

    teks = "\n".join(" ".join(v) for v in baris.values()).strip()
    if not teks:
        teks = pytesseract.image_to_string(img, lang=lang, config=config).strip()
    return teks