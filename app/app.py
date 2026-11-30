"""
Demo Streamlit ClearNote: unggah foto catatan, lihat hasil tiap tahap
pipeline, lalu bandingkan teks OCR baseline (S0) dan metode usulan (S1).
Bila teks asli (ground truth) diisi, CER/WER keduanya langsung dihitung.

Jalankan dari root repo:  streamlit run app/app.py
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core import NAMA_TAHAP, STATUS_PERSPEKTIF, proses_foto  # noqa: E402
from src.metrics import cer, wer  # noqa: E402

IMAGES_DIR = os.path.join(ROOT, "data", "images")
GT_DIR = os.path.join(ROOT, "data", "ground truth 100 citra")

st.set_page_config(page_title="ClearNote PCD", page_icon="📝", layout="wide")
st.title("ClearNote: Perbaikan Citra Catatan Kuliah untuk OCR")
st.caption("Tugas Besar Pengolahan Citra Digital (IF25-40410) · Kelompok RGB · Kelas RA")


@st.cache_data(show_spinner=False)
def _proses_cache(data: bytes, pakai_ocr: bool):
    foto = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return proses_foto(foto, pakai_ocr=pakai_ocr)


def _rgb(citra: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(citra, cv2.COLOR_BGR2RGB) if citra.ndim == 3 else citra


# --------------------------------------------------------------------------- input
with st.sidebar:
    st.header("Input")
    sumber = st.radio("Sumber foto", ["Unggah foto", "Contoh dari dataset"])
    data, gt_default = None, ""
    if sumber == "Unggah foto":
        berkas = st.file_uploader("Foto catatan (jpg/png)", type=["jpg", "jpeg", "png"])
        if berkas is not None:
            data = berkas.getvalue()
    else:
        daftar = sorted(os.listdir(IMAGES_DIR)) if os.path.isdir(IMAGES_DIR) else []
        if daftar:
            pilih = st.selectbox("Pilih foto", daftar)
            with open(os.path.join(IMAGES_DIR, pilih), "rb") as f:
                data = f.read()
            # nama "foto 3.2.jpg" -> ground truth "3.txt"
            halaman = pilih.split(" ")[-1].split(".")[0]
            path_gt = os.path.join(GT_DIR, f"{halaman}.txt")
            if os.path.exists(path_gt):
                with open(path_gt, encoding="utf-8") as f:
                    gt_default = f.read()
        else:
            st.warning("Folder data/images tidak ditemukan.")
    pakai_ocr = st.checkbox("Jalankan OCR (Tesseract)", value=True)
    gt = st.text_area("Teks asli (opsional, untuk menghitung CER/WER)", value=gt_default, height=180)

if data is None:
    st.info("Unggah foto catatan kuliah atau pilih contoh dari dataset di sidebar.")
    st.stop()

with st.spinner("Memproses foto..."):
    t0 = time.perf_counter()
    hasil = _proses_cache(data, pakai_ocr)
    durasi = time.perf_counter() - t0

# --------------------------------------------------------------------------- tahapan
status = hasil["perspective_status"]
st.subheader("Tahapan pengolahan citra (metode usulan)")
st.write(f"Koreksi perspektif: **{STATUS_PERSPEKTIF.get(status, status)}** · "
         f"waktu proses pipeline: **{hasil['time_ms']:.0f} ms**")

tahap = hasil["stages"]
kolom = st.columns(3)
for i, kunci in enumerate([k for k in NAMA_TAHAP if k in tahap]):
    with kolom[i % 3]:
        st.image(_rgb(tahap[kunci]), caption=NAMA_TAHAP[kunci], use_container_width=True)

st.subheader("Sebelum vs sesudah")
k1, k2 = st.columns(2)
k1.image(_rgb(tahap["asli"]), caption="Foto asli", use_container_width=True)
k2.image(hasil["s1"], caption="Hasil metode usulan (S1)", use_container_width=True)
ok, png = cv2.imencode(".png", hasil["s1"])
if ok:
    st.download_button("Unduh hasil S1 (PNG)", png.tobytes(), "hasil_clearnote.png", "image/png")

# --------------------------------------------------------------------------- OCR
if pakai_ocr:
    st.subheader("Hasil OCR")
    o1, o2 = st.columns(2)
    for kol, kunci, judul in ((o1, "s0", "Baseline S0 (grayscale + Otsu)"),
                              (o2, "s1", "Metode usulan S1")):
        with kol:
            st.markdown(f"**{judul}**")
            st.text_area(judul, hasil[f"ocr_{kunci}"], height=260, label_visibility="collapsed")
            if gt.strip():
                c, w = cer(gt, hasil[f"ocr_{kunci}"]), wer(gt, hasil[f"ocr_{kunci}"])
                st.metric("CER", f"{c:.3f}")
                st.metric("WER", f"{w:.3f}")
            st.caption(f"Rerata confidence Tesseract: {hasil[f'conf_{kunci}']:.1f}")
    if gt.strip():
        c0, c1 = cer(gt, hasil["ocr_s0"]), cer(gt, hasil["ocr_s1"])
        if c0 > 0:
            st.success(f"Penurunan CER relatif S1 terhadap S0: {100 * (c0 - c1) / c0:.1f}%")

st.caption(f"Total waktu termasuk OCR: {durasi:.1f} detik. CER/WER memakai aturan normalisasi "
           "yang sama dengan evaluasi (huruf kecil, spasi diringkas, tanda baca tepi kata dibuang).")
