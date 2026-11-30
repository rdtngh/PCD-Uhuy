"""
Fungsi-fungsi tahap pengolahan citra untuk pipeline usulan.

Setiap fungsi menerima dan mengembalikan citra numpy array (format OpenCV:
BGR untuk berwarna, uint8 satu kanal untuk grayscale/biner).

Parameter yang bergantung ukuran (ukuran blok threshold, panjang kernel
garis) dinyatakan RELATIF terhadap tinggi citra, karena resolusi foto di
dataset bervariasi (sekitar 2300-4000 piksel tinggi). Nilai default di
bawah adalah hasil tuning pada split development (lihat src/tune.py dan
results/tuning_dev.csv), lalu dibekukan di src/config.py.
"""
from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def to_gray(image: np.ndarray, mode: str = "luma") -> np.ndarray:
    """
    Ubah citra ke grayscale.

    mode="luma" : konversi standar (0.299R + 0.587G + 0.114B).
    mode="max"  : ambil nilai kanal terbesar per piksel. Garis buku berwarna
                  biru memiliki kanal B tinggi sehingga tampak terang dan
                  memudar, sedangkan tinta hitam/abu tetap gelap di semua kanal.
    """
    if image.ndim == 2:
        return image
    if mode == "max":
        return image.max(axis=2).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _odd(n: float, minimum: int = 3) -> int:
    n = max(int(round(n)), minimum)
    return n if n % 2 == 1 else n + 1


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah."""
    pts = pts.reshape(4, 2).astype("float32")
    jumlah = pts.sum(axis=1)                 # x + y
    selisih = np.diff(pts, axis=1).ravel()   # y - x

    urut = np.zeros((4, 2), dtype="float32")
    urut[0] = pts[np.argmin(jumlah)]    # kiri-atas: x+y paling kecil
    urut[2] = pts[np.argmax(jumlah)]    # kanan-bawah: x+y paling besar
    urut[1] = pts[np.argmin(selisih)]   # kanan-atas: y-x paling kecil
    urut[3] = pts[np.argmax(selisih)]   # kiri-bawah: y-x paling besar
    return urut


# ---------------------------------------------------------------------------
# Tahap 1: koreksi perspektif
# ---------------------------------------------------------------------------
def detect_paper(image: np.ndarray, work_height: int = 600):
    """
    Mendeteksi 4 sudut kertas dengan segmentasi region (GrabCut).

    Deteksi berbasis tepi (Canny) gagal karena kertas putih sering difoto di
    atas lantai keramik putih (kontras tepi hampir nol) dan garis nat keramik
    menghasilkan banyak kontur palsu. GrabCut memodelkan warna kertas vs latar:
      - citra diperkecil agar cepat,
      - closing besar meratakan tulisan sehingga kertas menjadi satu blok,
      - bingkai tepi citra diberi label "mungkin latar", bagian tengah
        diberi label "pasti kertas",
      - kontur terbesar dari mask kertas didekati menjadi segi empat.

    Mengembalikan array (4, 2) koordinat pada citra asli, atau None.
    """
    skala = work_height / image.shape[0]
    kecil = cv2.resize(image, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    if kecil.ndim == 2:
        kecil = cv2.cvtColor(kecil, cv2.COLOR_GRAY2BGR)
    h, w = kecil.shape[:2]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    rata = cv2.morphologyEx(kecil, cv2.MORPH_CLOSE, kernel, iterations=2)

    mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    b = max(3, int(0.02 * min(h, w)))
    mask[:b, :] = cv2.GC_PR_BGD
    mask[-b:, :] = cv2.GC_PR_BGD
    mask[:, :b] = cv2.GC_PR_BGD
    mask[:, -b:] = cv2.GC_PR_BGD
    cy, cx = h // 2, w // 2
    mask[cy - h // 6: cy + h // 6, cx - w // 6: cx + w // 6] = cv2.GC_FGD

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(rata, mask, None, bg_model, fg_model, 5, cv2.GC_INIT_WITH_MASK)

    kertas = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kertas = cv2.morphologyEx(kertas, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    kontur, _ = cv2.findContours(kertas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return None

    terbesar = max(kontur, key=cv2.contourArea)
    porsi = cv2.contourArea(terbesar) / (h * w)
    if porsi < 0.2 or porsi > 0.97:
        return None

    hull = cv2.convexHull(terbesar)
    keliling = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.06):
        pendekatan = cv2.approxPolyDP(hull, eps * keliling, True)
        if len(pendekatan) == 4:
            return pendekatan.reshape(4, 2).astype(np.float32) / skala
    # Kalau tidak bisa jadi tepat 4 titik, pakai persegi panjang minimum.
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32) / skala


def warp_to_quad(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Transformasi perspektif agar quad menjadi persegi panjang tegak."""
    kiri_atas, kanan_atas, kanan_bawah, kiri_bawah = _order_points(quad)
    lebar = int(max(np.linalg.norm(kanan_bawah - kiri_bawah),
                    np.linalg.norm(kanan_atas - kiri_atas)))
    tinggi = int(max(np.linalg.norm(kanan_atas - kanan_bawah),
                     np.linalg.norm(kiri_atas - kiri_bawah)))
    asal = np.array([kiri_atas, kanan_atas, kanan_bawah, kiri_bawah], dtype="float32")
    tujuan = np.array([[0, 0], [lebar - 1, 0],
                       [lebar - 1, tinggi - 1], [0, tinggi - 1]], dtype="float32")
    matriks = cv2.getPerspectiveTransform(asal, tujuan)
    return cv2.warpPerspective(image, matriks, (lebar, tinggi),
                               borderMode=cv2.BORDER_REPLICATE)


def horizontal_alignment_score(image: np.ndarray, work_height: int = 600) -> float:
    """
    Skor kelurusan baris (metode projection profile).

    Piksel gelap (tulisan dan garis buku) dijumlahkan per baris. Bila baris
    tulisan benar-benar horizontal, profil ini bergelombang tajam (variansi
    tinggi); bila miring, puncak-puncaknya melebur (variansi rendah).
    Dinormalisasi dengan kuadrat rata-rata agar tidak bergantung pada
    banyaknya tinta. Hanya 80% bagian tengah yang dipakai.
    """
    skala = work_height / image.shape[0]
    gray = to_gray(cv2.resize(image, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA))
    gelap = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY_INV, 25, 10).astype(np.float32)
    h, w = gelap.shape
    gelap = gelap[int(0.1 * h): int(0.9 * h), int(0.1 * w): int(0.9 * w)]
    profil = gelap.mean(axis=1)
    return float(profil.var() / (profil.mean() ** 2 + 1e-9))


def correct_perspective_with_status(image: np.ndarray, min_gain: float = 0.9):
    """
    Koreksi perspektif + status, untuk metrik "tingkat keberhasilan deteksi".

    Hasil warp hanya diterima bila skor kelurusan baris setelah warp minimal
    `min_gain` kali skor sebelum warp. Ini mencegah warp yang merusak pada
    foto yang sudah terpotong rapat ke kertas (kondisi normal/blur), di mana
    tidak ada tepi kertas sungguhan sehingga quad yang ditemukan ngawur.

    status: "warped" | "rejected" (quad ditemukan tapi gagal validasi)
            | "not_found" (kertas tidak terdeteksi)
    """
    quad = detect_paper(image)
    if quad is None:
        return image, "not_found"
    hasil = warp_to_quad(image, quad)
    if horizontal_alignment_score(hasil) >= min_gain * horizontal_alignment_score(image):
        return hasil, "warped"
    return image, "rejected"


def correct_perspective(image: np.ndarray, min_gain: float = 0.9) -> np.ndarray:
    """Koreksi perspektif (lihat correct_perspective_with_status)."""
    return correct_perspective_with_status(image, min_gain)[0]


# ---------------------------------------------------------------------------
# Tahap 2: denoise + sharpening
# ---------------------------------------------------------------------------
def denoise_and_sharpen(image: np.ndarray, amount: float = 1.0, sigma: float = 2.0) -> np.ndarray:
    """
    Mengurangi noise halus (Gaussian blur 3x3) lalu mempertajam tepi
    karakter dengan unsharp masking: hasil = asli*(1+amount) - blur*amount.
    amount=0 berarti hanya denoise.
    """
    denoised = cv2.GaussianBlur(image, (3, 3), 0)
    if amount <= 0:
        return denoised
    blurred = cv2.GaussianBlur(denoised, (0, 0), sigma)
    return cv2.addWeighted(denoised, 1.0 + amount, blurred, -amount, 0)


# ---------------------------------------------------------------------------
# Tahap 3: thresholding
# ---------------------------------------------------------------------------
def otsu_threshold(image: np.ndarray, gray_mode: str = "luma") -> np.ndarray:
    """Binarisasi global Otsu (satu ambang untuk seluruh citra)."""
    gray = to_gray(image, gray_mode)
    _, biner = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return biner


def normalize_background(gray: np.ndarray, block_frac: float = 0.02) -> np.ndarray:
    """
    Normalisasi pencahayaan: estimasi latar kertas lokal B(x) dengan closing
    (menghapus goresan tinta yang lebih tipis dari kernel) lalu dihaluskan,
    kemudian citra dibagi B(x). Bayangan dan area redup menjadi rata, tinta
    tetap gelap relatif terhadap latarnya.
    """
    k = _odd(block_frac * gray.shape[0])
    latar = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    latar = cv2.GaussianBlur(latar, (0, 0), k / 4)
    normal = gray.astype(np.float32) / np.maximum(latar, 1).astype(np.float32) * 255
    return np.clip(normal, 0, 255).astype(np.uint8)


def adaptive_threshold(image: np.ndarray, block_frac: float = 0.02, c: int = 15,
                       method: str = "background", gray_mode: str = "luma",
                       sauvola_k: float = 0.2) -> np.ndarray:
    """
    Binarisasi adaptif: ambang dihitung per piksel dari lingkungan lokalnya,
    sehingga tahan terhadap bayangan dan pencahayaan tidak merata.

    block_frac : ukuran jendela lokal sebagai fraksi tinggi citra
                 (0.02 x 3000 px = jendela 61 px).
    method     : "background" (dipakai pipeline usulan): ambang lokal
                     T(x) = r * B(x), B(x) = latar lokal dari
                     normalize_background, rasio r dipilih otomatis oleh Otsu
                     pada citra ternormalisasi;
                 "gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C, ambang =
                     rata-rata Gaussian lokal - c;
                 "sauvola": skimage, ambang = m*(1 + k*(s/R - 1)).
    Keluaran: teks hitam (0) di atas latar putih (255).
    """
    gray = to_gray(image, gray_mode)
    block = _odd(block_frac * gray.shape[0])

    if method == "background":
        # Ambang lokal T(x) = r * B(x): B = estimasi latar lokal, r dipilih Otsu.
        normal = normalize_background(gray, block_frac)
        _, biner = cv2.threshold(normal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return biner

    if method == "sauvola":
        from skimage.filters import threshold_sauvola
        ambang = threshold_sauvola(gray, window_size=block, k=sauvola_k)
        return np.where(gray > ambang, 255, 0).astype(np.uint8)

    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, c)


# ---------------------------------------------------------------------------
# Tahap 4: morfologi
# ---------------------------------------------------------------------------
def remove_ruled_lines(binary: np.ndarray, line_frac: float = 0.08) -> np.ndarray:
    """
    Menghapus garis buku horizontal dengan opening berkernel garis panjang.

    Langkah:
      1. closing horizontal pendek menyambung garis yang putus-putus akibat
         thresholding adaptif,
      2. opening dengan kernel (panjang x 1) hanya menyisakan struktur
         horizontal yang lebih panjang dari kernel,
      3. dari kandidat itu hanya komponen yang TIPIS (tinggi kecil) yang
         dianggap garis buku; baris tulisan yang ikut tersambung lebih tebal
         sehingga tidak ikut terhapus,
      4. garis dihapus dari citra biner.
    """
    tinta = cv2.bitwise_not(binary)                       # tinta = putih
    h, w = binary.shape
    sambung = cv2.morphologyEx(tinta, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(0.006 * w), 1)))
    panjang = _odd(line_frac * w)
    kandidat = cv2.morphologyEx(sambung, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (panjang, 1)))

    n, label, stat, _ = cv2.connectedComponentsWithStats(kandidat, connectivity=8)
    tebal_maks = max(3, int(0.006 * h))
    garis = np.zeros_like(tinta)
    for i in range(1, n):
        if stat[i, cv2.CC_STAT_HEIGHT] <= tebal_maks:
            garis[label == i] = 255
    garis = cv2.dilate(garis, np.ones((5, 1), np.uint8))   # tebalkan sedikit agar tuntas
    return cv2.bitwise_not(cv2.subtract(tinta, garis))


def apply_morphology(image: np.ndarray, kernel_size: int = 2,
                     remove_lines: bool = True, line_frac: float = 0.08) -> np.ndarray:
    """
    Operasi morfologi pada citra biner (teks hitam, latar putih):
      1. (opsional) hapus garis buku horizontal,
      2. opening: hapus bintik tinta kecil (noise) di luar tulisan,
      3. closing: sambung celah kecil di dalam goresan huruf.
    """
    hasil = remove_ruled_lines(image, line_frac) if remove_lines else image
    if kernel_size <= 1:
        return hasil
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    tinta = cv2.bitwise_not(hasil)
    tinta = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, kernel)
    tinta = cv2.morphologyEx(tinta, cv2.MORPH_CLOSE, kernel)
    return cv2.bitwise_not(tinta)
