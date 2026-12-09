"""
Demo Streamlit ClearNote: unggah foto catatan, lihat hasil tiap tahap
pipeline, lalu bandingkan teks OCR baseline (S0) dan metode usulan (S1).
Bila teks asli (ground truth) diisi, CER/WER keduanya langsung dihitung.

Jalankan dari root repo:  streamlit run app/app.py
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import time

import cv2
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core import (  # noqa: E402
    NAMA_TAHAP,
    STATUS_PERSPEKTIF,
    jalankan_ocr_pasangan,
    label_contoh,
    proses_citra,
    sort_key_contoh,
)
from src.metrics import cer, wer  # noqa: E402

IMAGES_DIR = os.path.join(ROOT, "data", "images")
GT_DIR = os.path.join(ROOT, "data", "ground truth 100 citra")
EKSTENSI_GAMBAR = (".jpg", ".jpeg", ".png")
FOTO_AWAL = "foto 19.2.jpg"  # contoh data uji (miring) yang memperlihatkan perbaikan S1 terhadap S0

st.set_page_config(page_title="ClearNote PCD", page_icon="📝", layout="wide")
st.title("ClearNote: Perbaikan Citra Catatan Kuliah untuk OCR")
st.caption(
    "Tugas Besar Pengolahan Citra Digital (IF25-40410) · Kelompok RGB · Kelas RA · ITERA — "
    "Perbandingan baseline (S0: grayscale + Otsu) dan metode usulan (S1: koreksi perspektif, "
    "denoise + unsharp masking, adaptive threshold lokal, morfologi 3×3) sebelum Tesseract OCR (`ind`)."
)


@st.cache_data(show_spinner=False)
def _proses_citra_cache(data: bytes) -> dict:
    foto = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if foto is None:
        raise ValueError("File gambar tidak dapat dibaca. Pastikan format JPG atau PNG valid.")
    return proses_citra(foto)


def _jalankan_ocr_cache(digest: str, s0: np.ndarray, s1: np.ndarray) -> dict:
    cache_ocr = st.session_state.setdefault("_ocr_cache", {})
    if digest in cache_ocr:
        return cache_ocr[digest]
    hasil_ocr = jalankan_ocr_pasangan(s0, s1)
    if hasil_ocr.get("ocr_error") is None:
        cache_ocr[digest] = hasil_ocr
    return hasil_ocr


def _rgb(citra: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(citra, cv2.COLOR_BGR2RGB) if citra.ndim == 3 else citra


# --------------------------------------------------------------------------- input
with st.sidebar:
    st.header("Input Foto")
    sumber = st.radio("Sumber foto", ["Unggah foto", "Contoh dari dataset"])
    data, gt_default, nama_foto = None, "", "clearnote"
    gt_otomatis = False

    if sumber == "Unggah foto":
        berkas = st.file_uploader("Foto catatan (jpg/png)", type=["jpg", "jpeg", "png"])
        if berkas is not None:
            data = berkas.getvalue()
            nama_foto = os.path.splitext(berkas.name)[0]
    else:
        daftar = (
            sorted(
                [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(EKSTENSI_GAMBAR)],
                key=sort_key_contoh,
            )
            if os.path.isdir(IMAGES_DIR)
            else []
        )
        if daftar:
            indeks_awal = daftar.index(FOTO_AWAL) if FOTO_AWAL in daftar else 0
            pilih = st.selectbox("Pilih foto", daftar, index=indeks_awal, format_func=label_contoh)
            nama_foto = os.path.splitext(pilih)[0]
            with open(os.path.join(IMAGES_DIR, pilih), "rb") as f:
                data = f.read()
            # nama "foto 3.2.jpg" -> ground truth "3.txt"
            halaman = pilih.split(" ")[-1].split(".")[0]
            path_gt = os.path.join(GT_DIR, f"{halaman}.txt")
            if os.path.exists(path_gt):
                with open(path_gt, encoding="utf-8") as f:
                    gt_default = f.read()
                gt_otomatis = True
        else:
            st.warning("Folder `data/images` tidak ditemukan atau kosong.")

    st.divider()
    pakai_ocr = st.checkbox("Jalankan OCR (Tesseract)", value=True)
    gt = st.text_area(
        "Teks asli / ground truth (opsional, untuk CER & WER)",
        value=gt_default,
        height=180,
        key=f"gt_{sumber}_{nama_foto}",
    )
    if gt_otomatis:
        st.caption("Ground truth dimuat otomatis dari `data/ground truth 100 citra/`.")

if data is None:
    st.info("Unggah foto catatan kuliah atau pilih contoh dari dataset di sidebar untuk memulai.")
    st.stop()

digest = hashlib.sha256(data).hexdigest()[:16]

with st.spinner("Memproses citra..."):
    t0 = time.perf_counter()
    try:
        hasil = dict(_proses_citra_cache(data))
    except ValueError as err:
        st.error(str(err))
        st.stop()
    durasi_citra = time.perf_counter() - t0

if pakai_ocr:
    with st.spinner("Menjalankan Tesseract OCR (S0 & S1)..."):
        hasil.update(_jalankan_ocr_cache(digest, hasil["s0"], hasil["s1"]))

durasi_total = durasi_citra + (hasil.get("ocr_time_ms", 0.0) / 1000.0 if pakai_ocr else 0.0)

# --------------------------------------------------------------------------- ringkasan
status = hasil["perspective_status"]
m1, m2, m3 = st.columns([2, 1, 1])
m1.metric("Koreksi perspektif", STATUS_PERSPEKTIF.get(status, status))
m2.metric("Waktu pipeline S1", f"{hasil['time_ms']:.0f} ms")
m3.metric("Total waktu proses", f"{durasi_total:.2f} dtk")

# --------------------------------------------------------------------------- tahapan
st.subheader("Tahapan pengolahan citra (metode usulan S1)")
tahap = hasil["stages"]
kolom = st.columns(3)
for i, kunci in enumerate([k for k in NAMA_TAHAP if k in tahap]):
    with kolom[i % 3]:
        st.image(_rgb(tahap[kunci]), caption=NAMA_TAHAP[kunci], width="stretch")

# --------------------------------------------------------------------------- sebelum vs sesudah
st.subheader("Perbandingan sebelum vs sesudah")
k1, k2 = st.columns(2)
k1.image(_rgb(tahap["asli"]), caption="Foto asli", width="stretch")
k2.image(hasil["s1"], caption="Hasil metode usulan (S1)", width="stretch")

ok, png = cv2.imencode(".png", hasil["s1"])
if ok:
    st.download_button(
        "Unduh hasil S1 (PNG)",
        png.tobytes(),
        file_name=f"hasil_clearnote_{nama_foto.replace(' ', '_')}.png",
        mime="image/png",
    )

# --------------------------------------------------------------------------- OCR
if pakai_ocr:
    st.subheader("Hasil OCR (Tesseract, bahasa `ind`)")
    st.caption(
        "Catatan: metode usulan S1 lebih baik pada sekitar 70% foto uji, bukan semua foto. "
        "Hasil per foto bisa bervariasi."
    )
    if hasil.get("ocr_error"):
        st.error(hasil["ocr_error"])
    else:
        o1, o2 = st.columns(2)
        for kol, kunci, judul in (
            (o1, "s0", "Baseline S0 (grayscale + Otsu)"),
            (o2, "s1", "Metode usulan S1"),
        ):
            with kol:
                st.markdown(f"**{judul}**")
                st.text_area(
                    judul,
                    hasil[f"ocr_{kunci}"],
                    height=260,
                    label_visibility="collapsed",
                    key=f"ocr_{kunci}_{digest}",
                )
                if gt.strip():
                    c = cer(gt, hasil[f"ocr_{kunci}"])
                    w = wer(gt, hasil[f"ocr_{kunci}"])
                    mc, mw = st.columns(2)
                    mc.metric("CER", f"{c:.3f}")
                    mw.metric("WER", f"{w:.3f}")
                conf_val = hasil[f"conf_{kunci}"]
                conf_str = "-" if math.isnan(conf_val) else f"{conf_val:.1f}"
                st.caption(f"Rerata confidence Tesseract: {conf_str}")

        if gt.strip():
            c0 = cer(gt, hasil["ocr_s0"])
            c1 = cer(gt, hasil["ocr_s1"])
            w0 = wer(gt, hasil["ocr_s0"])
            w1 = wer(gt, hasil["ocr_s1"])
            ringkasan = []
            if c0 > 0:
                ringkasan.append(f"Penurunan CER relatif S1 terhadap S0: **{100 * (c0 - c1) / c0:.1f}%**")
            if w0 > 0:
                ringkasan.append(f"Penurunan WER relatif S1 terhadap S0: **{100 * (w0 - w1) / w0:.1f}%**")
            if ringkasan:
                st.info(" · ".join(ringkasan))

st.caption(
    "CER: huruf kecil + spasi diringkas; WER: ditambah pembuangan tanda baca di tepi kata."
)
