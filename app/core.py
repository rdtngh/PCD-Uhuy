"""
Logika demo yang tidak bergantung Streamlit (agar bisa diuji terpisah).
"""
from __future__ import annotations

import os
import re
import time

import numpy as np
import pytesseract

from src.baseline import baseline_pipeline
from src.config import OCR_LANG
from src.ocr import run_ocr_with_confidence
from src.pipeline import proposed_pipeline

NAMA_TAHAP = {
    "asli": "0. Foto asli",
    "perspektif": "1. Koreksi perspektif",
    "grayscale": "2. Grayscale",
    "sharpening": "3. Denoise + sharpening",
    "threshold": "4. Adaptive threshold",
    "morfologi": "5. Morfologi",
}

STATUS_PERSPEKTIF = {
    "warped": "berhasil, kertas diluruskan",
    "rejected": "tidak diterapkan (foto sudah lurus/terpotong rapat)",
    "not_found": "tidak diterapkan (kertas tidak terdeteksi)",
    "skipped": "dilewati",
}

KONDISI_FOTO = {
    "1": "normal",
    "2": "miring",
    "3": "kurang cahaya",
    "4": "bayangan sebagian",
    "5": "blur ringan",
}

# Halaman 1-12 = data pengembangan (dev, tempat parameter ditala); 13-20 = data uji (test).
HALAMAN_DEV_MAKS = 12

_POLA_CONTOH = re.compile(r"^foto\s+(\d+)\.(\d+)\.", re.IGNORECASE)


def sort_key_contoh(nama_file: str) -> tuple[int, int, str]:
    """Urutkan nama file contoh secara numerik berdasarkan halaman dan kondisi."""
    m = _POLA_CONTOH.match(nama_file)
    if m:
        return (int(m.group(1)), int(m.group(2)), nama_file)
    return (10**9, 10**9, nama_file)


def label_contoh(nama_file: str) -> str:
    """Bentuk label ramah pengguna dengan keterangan kondisi untuk pemilih contoh."""
    m = _POLA_CONTOH.match(nama_file)
    if not m:
        return nama_file
    kondisi = KONDISI_FOTO.get(m.group(2))
    split = "dev" if int(m.group(1)) <= HALAMAN_DEV_MAKS else "test"
    keterangan = f"{kondisi} · {split}" if kondisi else split
    return f"{nama_file} ({keterangan})"


def _pesan_error_tesseract(err: Exception) -> str:
    if isinstance(err, pytesseract.TesseractNotFoundError):
        return (
            "Tesseract OCR tidak ditemukan. Pastikan Tesseract sudah terpasang dan ada di PATH, "
            r"berada di `C:\Program Files\Tesseract-OCR\tesseract.exe`, atau atur environment variable "
            "`TESSERACT_CMD` ke lokasi `tesseract.exe`."
        )
    teks_err = str(err)
    if OCR_LANG in teks_err or "traineddata" in teks_err.lower() or "failed loading language" in teks_err.lower():
        return (
            f"Data bahasa Tesseract `{OCR_LANG}` (`{OCR_LANG}.traineddata`) tidak ditemukan. "
            "Saat menginstal Tesseract di Windows, pastikan opsi bahasa Indonesian dicentang "
            "(atau salin `ind.traineddata` ke folder `tessdata`)."
        )
    return f"Gagal menjalankan Tesseract OCR: {teks_err}"


def proses_citra(foto: np.ndarray) -> dict:
    """Jalankan pipeline S1 dan baseline S0 tanpa OCR."""
    t0 = time.perf_counter()
    s1, info = proposed_pipeline(foto, return_stages=True)
    waktu = (time.perf_counter() - t0) * 1000
    s0 = baseline_pipeline(foto)
    return {
        "s1": s1,
        "s0": s0,
        "stages": info["stages"],
        "perspective_status": info["perspective_status"],
        "time_ms": waktu,
    }


def jalankan_ocr_pasangan(s0: np.ndarray, s1: np.ndarray) -> dict:
    """Jalankan OCR pada hasil S0 dan S1, kembalikan teks, confidence, atau pesan error."""
    t0 = time.perf_counter()
    try:
        ocr_s0, conf_s0 = run_ocr_with_confidence(s0)
        ocr_s1, conf_s1 = run_ocr_with_confidence(s1)
        return {
            "ocr_s0": ocr_s0,
            "conf_s0": conf_s0,
            "ocr_s1": ocr_s1,
            "conf_s1": conf_s1,
            "ocr_time_ms": (time.perf_counter() - t0) * 1000,
            "ocr_error": None,
        }
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError) as err:
        return {
            "ocr_s0": "",
            "conf_s0": float("nan"),
            "ocr_s1": "",
            "conf_s1": float("nan"),
            "ocr_time_ms": (time.perf_counter() - t0) * 1000,
            "ocr_error": _pesan_error_tesseract(err),
        }


def proses_foto(foto: np.ndarray, pakai_ocr: bool = True) -> dict:
    hasil = proses_citra(foto)
    if pakai_ocr:
        hasil.update(jalankan_ocr_pasangan(hasil["s0"], hasil["s1"]))
    return hasil
