"""
Logika demo yang tidak bergantung Streamlit (agar bisa diuji terpisah).
"""
from __future__ import annotations

import time

import numpy as np

from src.baseline import baseline_pipeline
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


def proses_foto(foto: np.ndarray, pakai_ocr: bool = True) -> dict:
    t0 = time.perf_counter()
    s1, info = proposed_pipeline(foto, return_stages=True)
    waktu = (time.perf_counter() - t0) * 1000
    s0 = baseline_pipeline(foto)
    hasil = {"s1": s1, "s0": s0, "stages": info["stages"],
             "perspective_status": info["perspective_status"], "time_ms": waktu}
    if pakai_ocr:
        hasil["ocr_s0"], hasil["conf_s0"] = run_ocr_with_confidence(s0)
        hasil["ocr_s1"], hasil["conf_s1"] = run_ocr_with_confidence(s1)
    return hasil
