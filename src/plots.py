"""
Grafik dan gambar untuk laporan/slide, dibuat dari CSV di results/.

  results/figures/ablasi_cer_test.png      CER rata-rata per skenario (split test)
  results/figures/kondisi_s0_vs_s1.png     CER S0 vs S1 per kondisi (split test)
  results/figures/tahapan_<kondisi>.png    contoh satu foto melewati tiap tahap

Jalankan setelah evaluasi: python -m src.plots
"""
from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluate import IMAGES_DIR, RESULTS_DIR, S0, S1, SKENARIO  # noqa: E402
from .pipeline import proposed_pipeline  # noqa: E402

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
BIRU, ORANYE, ABU = "#257de0", "#f47230", "#b4b4b4"
TEKS, TEKS2 = "#1f1f1f", "#6b6b6b"
NAMA_KONDISI = {"normal": "Normal", "miring": "Miring", "kurang_cahaya": "Kurang cahaya",
                "bayangan_sebagian": "Bayangan", "blur_ringan": "Blur ringan"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEKS2,
    "xtick.color": TEKS2, "ytick.color": TEKS, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150,
})


def grafik_ablasi(df: pd.DataFrame) -> str:
    d = df[df["split"] == "test"].groupby("scenario")["cer"].mean()
    urutan = [s for s in SKENARIO if s in d.index][::-1]
    nilai = d.reindex(urutan)
    warna = [BIRU if s == S1 else ABU for s in urutan]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    bar = ax.barh(urutan, nilai, color=warna, height=0.6)
    for b, v in zip(bar, nilai):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center",
                color=TEKS, fontsize=9)
    ax.set_xlabel("CER rata-rata per citra (lebih rendah lebih baik)")
    ax.set_xlim(0, max(nilai) * 1.15)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_title("CER per skenario, split test (40 foto)", loc="left", color=TEKS)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "ablasi_cer_test.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def grafik_kondisi(df: pd.DataFrame) -> str:
    d = df[df["split"] == "test"]
    tabel = d.pivot_table(index="condition", columns="scenario", values="cer")
    kondisi = [k for k in NAMA_KONDISI if k in tabel.index]
    x = np.arange(len(kondisi))
    lebar = 0.36

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (s, warna, label) in enumerate(((S0, ORANYE, "S0 Baseline (Otsu)"),
                                           (S1, BIRU, "S1 Metode usulan"))):
        nilai = tabel.loc[kondisi, s].to_numpy()
        bar = ax.bar(x + (i - 0.5) * (lebar + 0.02), nilai, lebar, color=warna, label=label)
        for b, v in zip(bar, nilai):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                    color=TEKS, fontsize=8)
    ax.set_xticks(x, [NAMA_KONDISI[k] for k in kondisi])
    ax.set_ylabel("CER rata-rata")
    ax.set_ylim(0, tabel.loc[kondisi, [S0, S1]].to_numpy().max() * 1.18)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("CER per kondisi pengambilan foto, split test", loc="left", color=TEKS)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "kondisi_s0_vs_s1.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def gambar_tahapan(filename: str, label: str) -> str:
    foto = cv2.imread(os.path.join(IMAGES_DIR, filename))
    _, info = proposed_pipeline(foto, return_stages=True)
    tahap = info["stages"]
    judul = {"asli": "Asli", "perspektif": f"Perspektif ({info['perspective_status']})",
             "grayscale": "Grayscale", "sharpening": "Sharpening",
             "threshold": "Adaptive threshold", "morfologi": "Morfologi"}
    kunci = [k for k in judul if k in tahap]
    fig, axes = plt.subplots(1, len(kunci), figsize=(2.3 * len(kunci), 3.6))
    for ax, k in zip(axes, kunci):
        c = tahap[k]
        ax.imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB) if c.ndim == 3 else c, cmap="gray")
        ax.set_title(judul[k], fontsize=9, color=TEKS)
        ax.axis("off")
    fig.suptitle(f"{filename} ({label})", x=0.01, ha="left", color=TEKS)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"tahapan_{label}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(RESULTS_DIR, "detail_per_foto.csv"))
    print(grafik_ablasi(df))
    print(grafik_kondisi(df))
    for kondisi, nomor in (("miring", 2), ("kurang_cahaya", 3), ("bayangan_sebagian", 4)):
        print(gambar_tahapan(f"foto 14.{nomor}.jpg", kondisi))
