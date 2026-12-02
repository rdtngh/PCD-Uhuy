"""
Perbandingan hasil SEBELUM perbaikan (commit "cleaning", 25 Nov 2026) dengan
hasil SESUDAH perbaikan, pada 20 foto yang sama (halaman 1-4).

Teks OCR lama disimpan di results/sebelum/detail_per_foto_cleaning.csv lalu
DINILAI ULANG dengan metrik yang sekarang (src/metrics.py), supaya kedua
versi diukur dengan aturan yang sama.

PERHATIAN: halaman 1-4 termasuk split development, yaitu data yang dipakai
untuk tuning. Angka "sesudah" di sini optimistis. Hasil resmi untuk klaim
performa adalah split test (results/stats_test.csv).

Jalankan: python -m src.compare_before_after
Keluaran : results/sebelum/perbandingan_sebelum_sesudah.csv
           results/figures/sebelum_vs_sesudah.png
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluate import GROUND_TRUTH_DIR, RESULTS_DIR  # noqa: E402
from .metrics import cer, wer  # noqa: E402

LAMA_CSV = os.path.join(RESULTS_DIR, "sebelum", "detail_per_foto_cleaning.csv")
BARU_CSV = os.path.join(RESULTS_DIR, "detail_per_foto.csv")

# (label tampilan, nama skenario di CSV)
BARIS = [
    ("Sebelum: baseline Otsu", "lama", "Baseline (grayscale + Otsu)"),
    ("Sebelum: pipeline", "lama", "Pipeline lengkap"),
    ("Sesudah: baseline Otsu (S0)", "baru", "S0 Baseline (grayscale + Otsu)"),
    ("Sesudah: metode usulan (S1)", "baru", "S1 Metode usulan"),
]
NAMA_KONDISI = {"normal": "Normal", "miring": "Miring", "kurang_cahaya": "Kurang cahaya",
                "bayangan_sebagian": "Bayangan", "blur_ringan": "Blur ringan"}


def _muat() -> tuple[pd.DataFrame, pd.DataFrame]:
    lama = pd.read_csv(LAMA_CSV)
    lama["ocr_text"] = lama["ocr_text"].fillna("")
    ref = {}
    for p in lama["page_id"].unique():
        with open(os.path.join(GROUND_TRUTH_DIR, f"{p}.txt"), encoding="utf-8") as f:
            ref[p] = f.read()
    lama["cer"] = [cer(ref[p], t) for p, t in zip(lama["page_id"], lama["ocr_text"])]
    lama["wer"] = [wer(ref[p], t) for p, t in zip(lama["page_id"], lama["ocr_text"])]

    baru = pd.read_csv(BARU_CSV)
    baru = baru[baru["filename"].isin(lama["filename"].unique())]
    return lama, baru


def ringkasan(lama: pd.DataFrame, baru: pd.DataFrame) -> pd.DataFrame:
    sumber = {"lama": lama, "baru": baru}
    baris = []
    for label, asal, skenario in BARIS:
        d = sumber[asal]
        d = d[d["scenario"] == skenario]
        per_kondisi = d.groupby("condition")["cer"].mean()
        baris.append({"versi": label, "n_foto": len(d),
                      "cer_mean": d["cer"].mean(), "wer_mean": d["wer"].mean(),
                      **{f"cer_{k}": per_kondisi.get(k) for k in NAMA_KONDISI}})
    return pd.DataFrame(baris).round(3)


def grafik(tabel: pd.DataFrame, path: str) -> None:
    warna = {"Sebelum: pipeline": "#f47230", "Sesudah: metode usulan (S1)": "#257de0"}
    fig, ax = plt.subplots(figsize=(7, 3.2))
    urut = tabel.iloc[::-1]
    bar = ax.barh(urut["versi"], urut["cer_mean"],
                  color=[warna.get(v, "#b4b4b4") for v in urut["versi"]], height=0.6)
    for b, v in zip(bar, urut["cer_mean"]):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, urut["cer_mean"].max() * 1.18)
    ax.set_xlabel("CER rata-rata (lebih rendah lebih baik)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Sebelum vs sesudah perbaikan\n20 foto yang sama (halaman 1-4, data dev)",
                 x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    lama, baru = _muat()
    tabel = ringkasan(lama, baru)
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)
    tabel.to_csv(os.path.join(RESULTS_DIR, "sebelum", "perbandingan_sebelum_sesudah.csv"), index=False)
    grafik(tabel, os.path.join(RESULTS_DIR, "figures", "sebelum_vs_sesudah.png"))

    pd.set_option("display.width", 200)
    print("=== Rata-rata 20 foto (halaman 1-4) ===")
    print(tabel[["versi", "n_foto", "cer_mean", "wer_mean"]].to_string(index=False))
    print("\n=== CER per kondisi ===")
    kolom = [f"cer_{k}" for k in NAMA_KONDISI]
    per_kondisi = tabel.set_index("versi")[kolom]
    per_kondisi.columns = list(NAMA_KONDISI.values())
    print(per_kondisi.to_string())

    s1 = tabel.set_index("versi").loc["Sesudah: metode usulan (S1)", "cer_mean"]
    lama_p = tabel.set_index("versi").loc["Sebelum: pipeline", "cer_mean"]
    print(f"\nCER pipeline turun {100 * (lama_p - s1) / lama_p:.1f}% relatif dibanding versi sebelumnya.")
    print("Catatan: halaman 1-4 termasuk data dev (dipakai tuning), jadi angka ini optimistis.")
    print("Hasil resmi di split test: lihat results/stats_test.csv.")
