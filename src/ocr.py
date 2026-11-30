"""
Wrapper pemanggilan Tesseract OCR dengan konfigurasi beku (src/config.py).
"""
from __future__ import annotations

import numpy as np
import pytesseract

from .config import OCR_CONFIG, OCR_LANG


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
