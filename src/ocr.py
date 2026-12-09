"""
Wrapper pemanggilan Tesseract OCR dengan konfigurasi beku (src/config.py).
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytesseract

from .config import OCR_CONFIG, OCR_LANG

_WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def configure_tesseract() -> str:
    """Atur path binary Tesseract dari env var TESSERACT_CMD atau lokasi default Windows."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd:
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd

    if shutil.which("tesseract") is None and os.name == "nt":
        for path in _WINDOWS_TESSERACT_PATHS:
            if os.path.isfile(path):
                pytesseract.pytesseract.tesseract_cmd = path
                return path

    return pytesseract.pytesseract.tesseract_cmd


configure_tesseract()


def run_ocr(image: np.ndarray, lang: str = OCR_LANG, config: str = OCR_CONFIG) -> str:
    """Kembalikan teks hasil OCR (sudah di-strip)."""
    return pytesseract.image_to_string(image, lang=lang, config=config).strip()


def run_ocr_with_confidence(image: np.ndarray, lang: str = OCR_LANG,
                            config: str = OCR_CONFIG) -> tuple[str, float]:
    """
    Jalankan OCR sekali dan kembalikan (teks, rerata confidence tingkat kata).

    Teks disusun ulang dari keluaran TSV (image_to_data) per baris agar
    sama dengan image_to_string. Confidence = rata-rata kolom conf untuk kata
    yang tidak kosong (0-100); NaN bila tidak ada kata.
    """
    data = pytesseract.image_to_data(image, lang=lang, config=config,
                                     output_type=pytesseract.Output.DICT)
    baris: dict = {}
    conf = []
    for i, kata in enumerate(data["text"]):
        kata = (kata or "").strip()
        if not kata:
            continue
        kunci = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        baris.setdefault(kunci, []).append(kata)
        try:
            nilai = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if nilai >= 0:
            conf.append(nilai)
    teks = "\n".join(" ".join(v) for _, v in sorted(baris.items()))
    return teks, (float(np.mean(conf)) if conf else float("nan"))
