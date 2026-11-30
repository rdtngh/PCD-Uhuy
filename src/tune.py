"""
Tuning parameter pipeline usulan HANYA pada split development (60 foto,
halaman 1-12), sesuai proposal 5.2. Split test tidak disentuh di sini.

Dua tahap pencarian (agar waktu komputasi wajar):
  A. metode threshold, ukuran jendela, kekuatan sharpening, mode grayscale
     (morfologi tetap: kernel 2, tanpa hapus garis)
  B. morfologi (ukuran kernel, hapus garis buku) dengan parameter terbaik A

Kriteria pemilihan: rata-rata CER per citra (macro) terendah.
Keluaran: results/tuning_dev.csv (per citra) dan results/tuning_dev_summary.csv.
Hasil terbaik lalu disalin MANUAL ke src/config.py (dibekukan).

Jalankan: python -m src.tune [--workers 2]
"""
from __future__ import annotations

import argparse
import itertools
import os

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # 1 thread per proses Tesseract

import cv2
import pandas as pd

from . import preprocessing as pp
from .config import PARAMS
from .evaluate import GROUND_TRUTH_DIR, IMAGES_DIR, METADATA_PATH, RESULTS_DIR
from .metrics import cer, wer
from .ocr import run_ocr_with_confidence

BASE = {**PARAMS, "morph_kernel": 2, "remove_lines": False}


def grid_a() -> list[dict]:
    daftar = []
    for frac, amt, gm in itertools.product((0.01, 0.02, 0.04), (0.0, 0.5, 1.0), ("luma", "max")):
        daftar.append({"thresh_method": "background", "block_frac": frac,
                       "sharpen_amount": amt, "gray_mode": gm})
    for frac, c in itertools.product((0.02, 0.05), (15, 25)):
        daftar.append({"thresh_method": "gaussian", "block_frac": frac, "c": c,
                       "sharpen_amount": 1.0, "gray_mode": "luma"})
    for frac in (0.02, 0.05):
        daftar.append({"thresh_method": "sauvola", "block_frac": frac, "sauvola_k": 0.2,
                       "sharpen_amount": 1.0, "gray_mode": "luma"})
    return [{**BASE, **d} for d in daftar]


def grid_b(terbaik: dict) -> list[dict]:
    return [{**terbaik, "morph_kernel": k, "remove_lines": rl}
            for k, rl in itertools.product((1, 2, 3), (False, True))]


def _kunci(p: dict) -> str:
    bagian = [f"{p['thresh_method']}", f"frac={p['block_frac']}",
              f"sharp={p['sharpen_amount']}", f"gray={p['gray_mode']}",
              f"morph={p['morph_kernel']}", f"lines={p['remove_lines']}"]
    if p["thresh_method"] == "gaussian":
        bagian.append(f"c={p['c']}")
    return " ".join(bagian)


def _proses(p: dict, citra_persp) -> "object":
    g = pp.to_gray(citra_persp, p["gray_mode"])
    g = pp.denoise_and_sharpen(g, p["sharpen_amount"], p["sharpen_sigma"])
    b = pp.adaptive_threshold(g, p["block_frac"], p["c"], p["thresh_method"],
                              sauvola_k=p["sauvola_k"])
    return pp.apply_morphology(b, p["morph_kernel"], p["remove_lines"], p["line_frac"])


def _kerja(args):
    filename, gt_file, grid = args
    foto = cv2.imread(os.path.join(IMAGES_DIR, filename))
    with open(os.path.join(GROUND_TRUTH_DIR, gt_file), encoding="utf-8") as f:
        ref = f.read()
    persp, _ = pp.correct_perspective_with_status(foto, PARAMS["min_gain"])
    baris = []
    for p in grid:
        teks = run_ocr_with_confidence(_proses(p, persp))[0]
        baris.append({"filename": filename, "config": _kunci(p),
                      "cer": cer(ref, teks), "wer": wer(ref, teks)})
    return baris


def _jalankan(meta: pd.DataFrame, grid: list[dict], workers: int) -> pd.DataFrame:
    tugas = [(r.filename, r.ground_truth, grid) for r in meta.itertuples()]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            hasil = pool.map(_kerja, tugas)
    else:
        hasil = [_kerja(t) for t in tugas]
    return pd.DataFrame([b for h in hasil for b in h])


def _ringkas(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("config").agg(cer_mean=("cer", "mean"), cer_median=("cer", "median"),
                                     wer_mean=("wer", "mean"), n=("cer", "count"))
            .sort_values("cer_mean").round(4).reset_index())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="pakai N foto dev pertama")
    ap.add_argument("--only-b", action="store_true",
                    help="lewati tahap A; jalankan tahap B dengan PARAMS di config.py sebagai dasar")
    args = ap.parse_args()

    meta = pd.read_csv(METADATA_PATH)
    meta = meta[meta["split"] == "development"]
    if args.limit:
        meta = meta.head(args.limit)

    if args.only_b:
        gb = grid_b(dict(PARAMS))
        print(f"Tahap B: {len(gb)} konfigurasi x {len(meta)} foto", flush=True)
        df_b = _jalankan(meta, gb, args.workers)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        df_b.to_csv(os.path.join(RESULTS_DIR, "tuning_dev_stageB.csv"), index=False)
        ring_b = _ringkas(df_b)
        ring_b.to_csv(os.path.join(RESULTS_DIR, "tuning_dev_stageB_summary.csv"), index=False)
        print(ring_b.to_string(index=False))
        raise SystemExit

    ga = grid_a()
    print(f"Tahap A: {len(ga)} konfigurasi x {len(meta)} foto", flush=True)
    df_a = _jalankan(meta, ga, args.workers)
    ring_a = _ringkas(df_a)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_a.to_csv(os.path.join(RESULTS_DIR, "tuning_dev_stageA.csv"), index=False)
    print(ring_a.head(10).to_string(index=False), flush=True)
    terbaik_a = next(p for p in ga if _kunci(p) == ring_a.iloc[0]["config"])

    gb = grid_b(terbaik_a)
    print(f"\nTahap B: {len(gb)} konfigurasi", flush=True)
    df_b = _jalankan(meta, gb, args.workers)
    df_a["stage"], df_b["stage"] = "A", "B"
    semua = pd.concat([df_a, df_b], ignore_index=True)

    ring = _ringkas(semua.drop_duplicates(["filename", "config"]))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    semua.to_csv(os.path.join(RESULTS_DIR, "tuning_dev.csv"), index=False)
    ring.to_csv(os.path.join(RESULTS_DIR, "tuning_dev_summary.csv"), index=False)
    print(_ringkas(df_b).to_string(index=False))
    print("\nTerbaik keseluruhan:", ring.iloc[0]["config"], "CER", ring.iloc[0]["cer_mean"])
