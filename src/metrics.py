"""
Metrik CER dan WER berbasis jarak Levenshtein (tanpa dependensi luar).

Aturan pengukuran (proposal 5.4.3), sama untuk semua skenario:
1. Normalisasi: huruf kecil, semua spasi/baris baru diringkas jadi satu spasi.
2. Kata = deretan karakter di antara spasi; tanda baca di awal dan akhir
   kata dibuang; token kosong diabaikan.
3. Bila keluaran OCR kosong, CER = WER = 1.
CER = (S + D + I) / N, WER = (Sw + Dw + Iw) / Nw. Nilai bisa > 1 bila OCR
banyak menyisipkan karakter/kata.
"""
from __future__ import annotations

import string

import numpy as np

_TANDA_BACA = string.punctuation + "“”‘’—–…•·"


def normalize_text(teks: str) -> str:
    return " ".join(str(teks).lower().split())


def words(teks: str) -> list[str]:
    hasil = []
    for token in normalize_text(teks).split(" "):
        token = token.strip(_TANDA_BACA)
        if token:
            hasil.append(token)
    return hasil


def levenshtein(a, b) -> int:
    """
    Jarak edit (substitusi, penghapusan, penyisipan) antara dua barisan.
    Pemrograman dinamis baris demi baris, divektorkan dengan NumPy.
    """
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    # petakan simbol ke bilangan bulat supaya bisa dibandingkan sebagai array
    kamus: dict = {}
    arr_b = np.array([kamus.setdefault(x, len(kamus)) for x in b])
    arr_a = [kamus.setdefault(x, len(kamus)) for x in a]

    indeks = np.arange(len(b) + 1)
    sebelum = indeks.copy()
    for i, simbol in enumerate(arr_a, start=1):
        biaya = (arr_b != simbol).astype(np.int64)
        # kandidat dari atas (hapus) dan diagonal (substitusi/cocok)
        kandidat = np.minimum(sebelum[1:] + 1, sebelum[:-1] + biaya)
        kandidat = np.concatenate(([i], kandidat))
        # penyisipan berantai ke kanan: d[j] = min_k(kandidat[k] + (j - k))
        sekarang = np.minimum.accumulate(kandidat - indeks) + indeks
        sebelum = sekarang
    return int(sebelum[-1])


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        raise ValueError("Ground truth kosong")
    if not hyp:
        return 1.0
    return levenshtein(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref = words(reference)
    hyp = words(hypothesis)
    if not ref:
        raise ValueError("Ground truth kosong")
    if not hyp:
        return 1.0
    return levenshtein(ref, hyp) / len(ref)


def char_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """(jarak edit karakter, panjang referensi) untuk agregasi corpus-level."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    return (levenshtein(ref, hyp) if hyp else len(ref)), len(ref)


def word_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = words(reference)
    hyp = words(hypothesis)
    return (levenshtein(ref, hyp) if hyp else len(ref)), len(ref)
