"""
Evaluasi CER/WER: baseline, pipeline usulan, ablasi, dan pembanding tambahan.

Skenario (proposal 5.4.2):
  S0  Baseline            grayscale + Otsu global
  S1  Metode usulan       perspektif + sharpening + adaptive + morfologi
  A1  Tanpa perspektif
  A2  Tanpa sharpening
  A3  Adaptive -> Otsu    (binarisasi global)
  A4  Tanpa morfologi
Pembanding tambahan (dilaporkan terpisah, tidak masuk uji utama):
  S0b grayscale langsung ke OCR
  S0r citra berwarna asli langsung ke OCR

Semua skenario memakai konfigurasi OCR yang sama (src/config.py) dan
parameter S1 yang dibekukan dari split development.

Keluaran di results/:
  detail_per_foto.csv        satu baris per foto x skenario
  ablation_results.csv       ringkasan per split x skenario (mean, median, std,
                             corpus-level, confidence, rasio panjang, waktu)
  per_kondisi_cer.csv / per_kondisi_wer.csv   rata-rata per kondisi (split test)
  perspective_success.csv    tingkat keberhasilan koreksi perspektif per kondisi
  stats_test.csv             S1 vs tiap skenario pada split test: penurunan
                             relatif, win rate, CI bootstrap per halaman,
                             uji Wilcoxon berpasangan per halaman + koreksi Holm
  targets.csv                pengecekan target proposal

Jalankan: python -m src.evaluate [--split test|development|all] [--workers 2]
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np
import pandas as pd

from . import preprocessing as pp
from .baseline import baseline_pipeline, grayscale_only, raw_image
from .config import PARAMS
from .metrics import cer, char_counts, normalize_text, wer, word_counts
from .ocr import run_ocr_with_confidence
from .pipeline import proposed_pipeline

METADATA_PATH = "data/metadata 100 citra.csv"
IMAGES_DIR = "data/images"
GROUND_TRUTH_DIR = "data/ground truth 100 citra"
RESULTS_DIR = "results"

# nama skenario -> (fungsi, butuh hasil perspektif?)
#   fungsi menerima (foto_asli, foto_setelah_perspektif)
SKENARIO = {
    "S0 Baseline (grayscale + Otsu)": (lambda asli, persp: baseline_pipeline(asli), False),
    "S1 Metode usulan": (lambda asli, persp: proposed_pipeline(persp, use_perspective=False), True),
    "A1 Tanpa perspektif": (lambda asli, persp: proposed_pipeline(asli, use_perspective=False), False),
    "A2 Tanpa sharpening": (lambda asli, persp: proposed_pipeline(persp, use_perspective=False,
                                                                 use_sharpening=False), True),
    "A3 Adaptive diganti Otsu": (lambda asli, persp: proposed_pipeline(persp, use_perspective=False,
                                                                      use_adaptive=False), True),
    "A4 Tanpa morfologi": (lambda asli, persp: proposed_pipeline(persp, use_perspective=False,
                                                                use_morphology=False), True),
    "S0b Grayscale langsung OCR": (lambda asli, persp: grayscale_only(asli), False),
    "S0r Citra asli langsung OCR": (lambda asli, persp: raw_image(asli), False),
}
S0, S1 = "S0 Baseline (grayscale + Otsu)", "S1 Metode usulan"
UJI_UTAMA = [S0, "A1 Tanpa perspektif", "A2 Tanpa sharpening",
             "A3 Adaptive diganti Otsu", "A4 Tanpa morfologi"]


# ---------------------------------------------------------------------------
# Menjalankan skenario
# ---------------------------------------------------------------------------
def _evaluasi_foto(args) -> list[dict]:
    row, lang = args
    foto = cv2.imread(os.path.join(IMAGES_DIR, row["filename"]))
    if foto is None:
        raise FileNotFoundError(f"Foto tidak ditemukan/tidak terbaca: {row['filename']}")
    with open(os.path.join(GROUND_TRUTH_DIR, row["ground_truth"]), encoding="utf-8") as f:
        ref = f.read()
    if not normalize_text(ref):
        raise ValueError(f"Ground truth kosong: {row['ground_truth']}")

    t0 = time.perf_counter()
    persp, status = pp.correct_perspective_with_status(foto, PARAMS["min_gain"])
    waktu_persp = (time.perf_counter() - t0) * 1000

    baris = []
    for nama, (fungsi, pakai_persp) in SKENARIO.items():
        try:
            t0 = time.perf_counter()
            citra = fungsi(foto, persp)
            waktu = (time.perf_counter() - t0) * 1000 + (waktu_persp if pakai_persp else 0)
            teks, conf = run_ocr_with_confidence(citra, lang=lang)
            ce, cn = char_counts(ref, teks)
            we, wn = word_counts(ref, teks)
            hasil = {"cer": cer(ref, teks), "wer": wer(ref, teks), "char_err": ce, "char_n": cn,
                     "word_err": we, "word_n": wn, "conf": conf,
                     "len_ratio": len(normalize_text(teks)) / len(normalize_text(ref)),
                     "empty": not normalize_text(teks), "time_ms": waktu, "ocr_text": teks}
        except Exception as err:  # satu skenario gagal tidak boleh menghentikan seluruh proses
            print(f"   ! {row['filename']} gagal di '{nama}': {err}", flush=True)
            hasil = {"cer": np.nan, "wer": np.nan, "ocr_text": "", "error": str(err)}
        baris.append({"filename": row["filename"], "page_id": row["page_id"],
                      "condition": row["condition"], "split": row["split"], "scenario": nama,
                      "perspective_status": status if pakai_persp else "skipped", **hasil})
    print(f"  selesai {row['filename']}", flush=True)
    return baris


def run_all_scenarios(split: str = "all", limit: int | None = None, lang: str = "ind",
                      workers: int = 2) -> pd.DataFrame:
    meta = pd.read_csv(METADATA_PATH)
    if split != "all":
        meta = meta[meta["split"] == split]
    if limit:
        meta = meta.head(limit)
    tugas = [(r, lang) for r in meta.to_dict("records")]
    print(f"Evaluasi {len(tugas)} foto x {len(SKENARIO)} skenario", flush=True)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            hasil = pool.map(_evaluasi_foto, tugas)
    else:
        hasil = [_evaluasi_foto(t) for t in tugas]
    return pd.DataFrame([b for h in hasil for b in h])


# ---------------------------------------------------------------------------
# Ringkasan dan statistik
# ---------------------------------------------------------------------------
def ringkas_per_skenario(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        return pd.Series({
            "n_foto": g["cer"].count(),
            "cer_mean": g["cer"].mean(), "cer_median": g["cer"].median(), "cer_std": g["cer"].std(),
            "wer_mean": g["wer"].mean(), "wer_median": g["wer"].median(), "wer_std": g["wer"].std(),
            "cer_corpus": g["char_err"].sum() / g["char_n"].sum(),
            "wer_corpus": g["word_err"].sum() / g["word_n"].sum(),
            "conf_mean": g["conf"].mean(), "len_ratio_mean": g["len_ratio"].mean(),
            "n_empty": int(g["empty"].sum()), "time_ms_mean": g["time_ms"].mean(),
        })
    urutan = list(SKENARIO)
    hasil = df.groupby(["split", "scenario"]).apply(agg, include_groups=False).reset_index()
    hasil["_o"] = hasil["scenario"].map(urutan.index)
    return hasil.sort_values(["split", "_o"]).drop(columns="_o").round(4)


def ringkas_per_kondisi(df: pd.DataFrame, metrik: str = "cer") -> pd.DataFrame:
    tabel = df.pivot_table(index="condition", columns="scenario", values=metrik, aggfunc="mean")
    urutan_baris = [k for k in ["normal", "miring", "kurang_cahaya", "bayangan_sebagian",
                                "blur_ringan"] if k in tabel.index]
    return tabel.reindex(index=urutan_baris, columns=[s for s in SKENARIO if s in tabel.columns]).round(4)


def keberhasilan_perspektif(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["scenario"] == S1]
    tabel = pd.crosstab(d["condition"], d["perspective_status"])
    tabel["warped_pct"] = (100 * tabel.get("warped", 0) / tabel.sum(axis=1)).round(1)
    return tabel


def _holm(p: list[float]) -> list[float]:
    urut = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    maks = 0.0
    for r, i in enumerate(urut):
        maks = max(maks, (m - r) * p[i])
        adj[i] = min(1.0, maks)
    return adj.tolist()


def statistik_vs_s1(df: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """
    Bandingkan S1 dengan tiap skenario pada data yang diberikan (split test).

    Unit analisis untuk CI dan uji = HALAMAN (5 foto satu halaman tidak
    independen). CI 95% selisih rata-rata CER dihitung dengan cluster
    bootstrap (resampling halaman). Uji Wilcoxon berpasangan pada rata-rata
    CER per halaman, p-value dikoreksi Holm dalam satu keluarga uji.
    """
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    baris = []
    for lawan in [s for s in SKENARIO if s != S1]:
        for metrik in ("cer", "wer"):
            pasangan = (df[df["scenario"].isin([S1, lawan])]
                        .pivot_table(index=["page_id", "filename"], columns="scenario", values=metrik)
                        .dropna())
            s1, lw = pasangan[S1], pasangan[lawan]
            per_hal = pasangan.groupby(level="page_id").mean()
            selisih_hal = (per_hal[lawan] - per_hal[S1]).to_numpy()  # positif = S1 lebih baik

            halaman = per_hal.index.to_numpy()
            idx = {h: np.where(pasangan.index.get_level_values("page_id") == h)[0] for h in halaman}
            boot = []
            for _ in range(n_boot):
                pilih = rng.choice(halaman, size=len(halaman), replace=True)
                ii = np.concatenate([idx[h] for h in pilih])
                boot.append(lw.to_numpy()[ii].mean() - s1.to_numpy()[ii].mean())
            try:
                p = wilcoxon(per_hal[S1], per_hal[lawan]).pvalue
            except ValueError:
                p = 1.0
            baris.append({
                "pembanding": lawan, "metrik": metrik, "n_foto": len(pasangan),
                "n_halaman": len(halaman),
                "mean_pembanding": lw.mean(), "mean_S1": s1.mean(),
                "penurunan_relatif_pct": 100 * (lw.mean() - s1.mean()) / lw.mean(),
                "selisih_mean": lw.mean() - s1.mean(),
                "ci95_bawah": np.percentile(boot, 2.5), "ci95_atas": np.percentile(boot, 97.5),
                "win_rate_S1_pct": 100 * (s1 < lw).mean(),
                "seri_pct": 100 * (s1 == lw).mean(),
                "halaman_S1_lebih_baik": int((selisih_hal > 0).sum()),
                "p_wilcoxon_halaman": p,
                "keluarga_uji": "utama" if lawan in UJI_UTAMA else "tambahan",
            })
    hasil = pd.DataFrame(baris)
    for (_, metrik), g in hasil.groupby(["keluarga_uji", "metrik"]):
        hasil.loc[g.index, "p_holm"] = _holm(g["p_wilcoxon_halaman"].tolist())
    return hasil.round(4)


def cek_target(stats: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    vs0 = stats[stats["pembanding"] == S0].set_index("metrik")
    meta = pd.read_csv(METADATA_PATH)
    return pd.DataFrame([
        {"target": "CER turun >= 30% relatif (S1 vs S0, test)",
         "nilai": f"{vs0.loc['cer', 'penurunan_relatif_pct']:.1f}%",
         "tercapai": vs0.loc["cer", "penurunan_relatif_pct"] >= 30},
        {"target": "WER turun >= 25% relatif (S1 vs S0, test)",
         "nilai": f"{vs0.loc['wer', 'penurunan_relatif_pct']:.1f}%",
         "tercapai": vs0.loc["wer", "penurunan_relatif_pct"] >= 25},
        {"target": ">= 60 foto, >= 4 kondisi",
         "nilai": f"{len(meta)} foto, {meta['condition'].nunique()} kondisi",
         "tercapai": len(meta) >= 60 and meta["condition"].nunique() >= 4},
        {"target": ">= 4 skenario ablasi", "nilai": "4 (A1-A4)", "tercapai": True},
    ])


def simpan_semua(df: pd.DataFrame) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(f"{RESULTS_DIR}/detail_per_foto.csv", index=False)
    ringkas_per_skenario(df).to_csv(f"{RESULTS_DIR}/ablation_results.csv", index=False)
    uji = df[df["split"] == "test"] if (df["split"] == "test").any() else df
    ringkas_per_kondisi(uji, "cer").to_csv(f"{RESULTS_DIR}/per_kondisi_cer.csv")
    ringkas_per_kondisi(uji, "wer").to_csv(f"{RESULTS_DIR}/per_kondisi_wer.csv")
    keberhasilan_perspektif(df).to_csv(f"{RESULTS_DIR}/perspective_success.csv")
    if uji["page_id"].nunique() >= 2:
        stats = statistik_vs_s1(uji)
        stats.to_csv(f"{RESULTS_DIR}/stats_test.csv", index=False)
        cek_target(stats, df).to_csv(f"{RESULTS_DIR}/targets.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluasi CER/WER baseline, pipeline, dan ablasi")
    parser.add_argument("--lang", default="ind", help="bahasa Tesseract (default: ind)")
    parser.add_argument("--split", default="all", choices=["all", "development", "test"])
    parser.add_argument("--limit", type=int, default=None, help="pakai N foto pertama saja")
    parser.add_argument("--workers", type=int, default=2, help="jumlah proses paralel")
    parser.add_argument("--from-csv", action="store_true",
                        help="jangan jalankan OCR, hitung ulang ringkasan dari detail_per_foto.csv")
    args = parser.parse_args()

    if args.from_csv:
        df = pd.read_csv(f"{RESULTS_DIR}/detail_per_foto.csv")
    else:
        df = run_all_scenarios(args.split, args.limit, args.lang, args.workers)
    simpan_semua(df)

    pd.set_option("display.width", 200)
    print("\n=== Ringkasan per skenario ===")
    print(ringkas_per_skenario(df)[["split", "scenario", "n_foto", "cer_mean", "cer_median",
                                    "wer_mean", "n_empty"]].to_string(index=False))
    if os.path.exists(f"{RESULTS_DIR}/targets.csv"):
        print("\n=== Target ===")
        print(pd.read_csv(f"{RESULTS_DIR}/targets.csv").to_string(index=False))
