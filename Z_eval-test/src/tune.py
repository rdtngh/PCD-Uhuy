"""
Tuning parameter pipeline usulan dengan coordinate descent, HANYA pada split development.

Jalankan dari folder induk paket, misalnya:
    python -m src.tune --lang ind --per-kondisi 4
    python -m src.tune --lang ind --per-kondisi 4 --final     # evaluasi sekali di split test

Asumsi urutan tahap (sesuai docstring preprocessing.py; cocokkan dengan pipeline.py milik Anda):
    correct_perspective -> denoise_and_sharpen -> adaptive_threshold -> apply_morphology
Hasil: results/tuning_log.csv dan results/best_config.json.
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from . import preprocessing as P
from .evaluate import (METADATA_PATH, IMAGES_DIR, GROUND_TRUTH_DIR, RESULTS_DIR,
                       compute_cer_wer, _normalisasi, _cek_bahasa)
from .ocr import run_ocr

DEFAULT = dict(psm=6, min_conf=40, max_dim=2500, c=12, block=75,
               amount=0.5, sigma=1.0, remove_lines=True, min_area=6)

# Urutan tuning: parameter OCR dulu (murah dan paling berdampak), lalu citra.
GRID = [
    ("psm", [3, 4, 6, 11]),
    ("min_conf", [0, 30, 40, 50, 60]),
    ("max_dim", [2000, 2500, 3000]),
    ("c", [8, 12, 16, 22]),
    ("block", [51, 75, 101]),
    ("amount", [0.15, 0.5, 0.9]),
    ("remove_lines", [True, False]),
]

_cache_persp = {}


def _pipeline(img, key, cfg):
    P.MAX_DIM = cfg["max_dim"]
    ck = (key, cfg["max_dim"])
    if ck not in _cache_persp:
        _cache_persp[ck] = P.correct_perspective(img)
    out = P.denoise_and_sharpen(_cache_persp[ck], amount=cfg["amount"], sigma=cfg["sigma"])
    out = P.adaptive_threshold(out, block_size=cfg["block"], c=cfg["c"])
    return P.apply_morphology(out, min_area=cfg["min_area"], remove_lines=cfg["remove_lines"])


def _skor(cfg, rows, images, gts, lang):
    cers = []
    for r in rows:
        try:
            citra = _pipeline(images[r.filename], r.filename, cfg)
            teks = run_ocr(citra, lang=lang, psm=cfg["psm"], min_conf=cfg["min_conf"])
            cers.append(compute_cer_wer(gts[r.ground_truth], teks)["cer"])
        except Exception:
            cers.append(1.0)
    return float(np.mean(cers)), float(np.median(cers))


def _muat(rows, images, gts):
    for r in rows:
        if r.filename not in images:
            img = cv2.imread(os.path.join(IMAGES_DIR, r.filename))
            if img is None:
                raise FileNotFoundError(r.filename)
            images[r.filename] = img
        if r.ground_truth not in gts:
            with open(os.path.join(GROUND_TRUTH_DIR, r.ground_truth), encoding="utf-8") as f:
                gts[r.ground_truth] = f.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ind")
    ap.add_argument("--per-kondisi", type=int, default=4, help="jumlah foto development per kondisi untuk tuning")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="evaluasi config terbaik pada split test (sekali saja)")
    args = ap.parse_args()

    _cek_bahasa(args.lang)
    meta = pd.read_csv(METADATA_PATH)
    dev = meta[meta["split"] == "development"]
    sub = dev.groupby("condition", group_keys=False).apply(
        lambda g: g.sample(min(args.per_kondisi, len(g)), random_state=0))
    rows = list(sub.itertuples(index=False))
    images, gts = {}, {}
    _muat(rows, images, gts)

    best = dict(DEFAULT)
    best_cer, best_med = _skor(best, rows, images, gts, args.lang)
    log = [dict(step="awal", param="-", value="-", cer_mean=best_cer, cer_median=best_med)]
    print(f"Awal: CER mean={best_cer:.4f}, median={best_med:.4f} ({len(rows)} foto)", flush=True)

    for rnd in range(args.rounds):
        for nama, kandidat in GRID:
            for v in kandidat:
                if v == best[nama]:
                    continue
                cfg = dict(best); cfg[nama] = v
                m, md = _skor(cfg, rows, images, gts, args.lang)
                log.append(dict(step=f"r{rnd+1}", param=nama, value=v, cer_mean=m, cer_median=md))
                print(f"  {nama}={v}: CER mean={m:.4f}", flush=True)
                if m < best_cer - 1e-4:
                    best, best_cer, best_med = cfg, m, md
            print(f"=> {nama} terpilih: {best[nama]} (CER mean {best_cer:.4f})", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame(log).to_csv(f"{RESULTS_DIR}/tuning_log.csv", index=False)
    with open(f"{RESULTS_DIR}/best_config.json", "w") as f:
        json.dump(best, f, indent=2)
    print("\nConfig terbaik:", json.dumps(best, indent=2))

    if args.final:
        test = list(meta[meta["split"] == "test"].itertuples(index=False))
        _muat(test, images, gts)
        m, md = _skor(best, test, images, gts, args.lang)
        print(f"\n[TEST] CER mean={m:.4f}, median={md:.4f} ({len(test)} foto)")


if __name__ == "__main__":
    main()