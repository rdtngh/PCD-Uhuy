"""
Pipeline usulan dengan saklar per tahap, supaya ablasi tinggal mengganti argumen.

Urutan: koreksi perspektif (berwarna) -> grayscale -> denoise + sharpening
-> adaptive threshold -> morfologi (hapus garis buku + opening/closing).
"""
from __future__ import annotations

import numpy as np

from . import preprocessing as pp
from .config import PARAMS


def proposed_pipeline(
    image: np.ndarray,
    use_perspective: bool = True,
    use_sharpening: bool = True,
    use_adaptive: bool = True,
    use_morphology: bool = True,
    params: dict | None = None,
    return_stages: bool = False,
):
    """
    Menjalankan pipeline usulan. Setiap tahap bisa dimatikan untuk ablasi:

    - use_perspective=False -> lewati koreksi perspektif            (A1)
    - use_sharpening=False  -> lewati denoise/sharpening            (A2)
    - use_adaptive=False    -> ganti adaptive threshold dengan Otsu (A3)
    - use_morphology=False  -> lewati operasi morfologi             (A4)

    params        : override sebagian/seluruh src.config.PARAMS (untuk tuning).
    return_stages : bila True, kembalikan (hasil, info) dengan info berisi
                    citra tiap tahap dan status koreksi perspektif.
    """
    p = {**PARAMS, **(params or {})}
    tahap = {"asli": image}
    status = "skipped"

    hasil = image
    if use_perspective:
        hasil, status = pp.correct_perspective_with_status(hasil, p["min_gain"])
        tahap["perspektif"] = hasil

    hasil = pp.to_gray(hasil, p["gray_mode"])
    tahap["grayscale"] = hasil

    if use_sharpening:
        hasil = pp.denoise_and_sharpen(hasil, p["sharpen_amount"], p["sharpen_sigma"])
        tahap["sharpening"] = hasil

    if use_adaptive:
        hasil = pp.adaptive_threshold(hasil, p["block_frac"], p["c"], p["thresh_method"],
                                      sauvola_k=p["sauvola_k"])
    else:
        hasil = pp.otsu_threshold(hasil)
    tahap["threshold"] = hasil

    if use_morphology:
        hasil = pp.apply_morphology(hasil, p["morph_kernel"], p["remove_lines"], p["line_frac"])
        tahap["morfologi"] = hasil

    if return_stages:
        return hasil, {"stages": tahap, "perspective_status": status}
    return hasil
