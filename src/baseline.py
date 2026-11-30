"""
Pipeline baseline (S0): grayscale + binarisasi global Otsu, tanpa koreksi
perspektif, tanpa sharpening, tanpa morfologi. Dipakai sebagai pembanding utama.

Dua pembanding tambahan (proposal 5.4.1), dilaporkan terpisah:
- S0b: citra grayscale langsung ke OCR (binarisasi diserahkan ke Tesseract).
- S0r: citra berwarna asli langsung ke OCR, tanpa pengolahan apa pun.
"""
import cv2
import numpy as np


def baseline_pipeline(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Angka 0 diabaikan karena flag THRESH_OTSU: ambang dihitung otomatis.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def grayscale_only(image: np.ndarray) -> np.ndarray:
    """S0b."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def raw_image(image: np.ndarray) -> np.ndarray:
    """S0r. pytesseract mengharapkan RGB, OpenCV membaca BGR."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
