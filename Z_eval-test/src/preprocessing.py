"""
Fungsi-fungsi tahap pengolahan citra untuk pipeline usulan.
Setiap fungsi menerima dan mengembalikan citra dalam format numpy array (OpenCV, BGR atau grayscale).

Perubahan dari versi awal (semua bisa dituning lewat tune.py):
- MAX_DIM jadi konstanta modul (2000 -> 2500) supaya huruf tidak terlalu kecil bagi Tesseract.
- Sharpening default sedikit lebih kuat (0.15 -> 0.5) untuk kondisi blur_ringan.
- Adaptive threshold: konstanta c diturunkan (22 -> 12) agar goresan tipis/pensil tidak hilang.
- apply_morphology: tambahan opsi penghapusan garis buku (ruled lines) yang sering
  terbaca Tesseract sebagai karakter sampah.
- Deskew: ambang sudut minimum diturunkan (2.0 -> 1.0 derajat).
"""
import cv2
import numpy as np

MAX_DIM = 2500
DESKEW_MIN_DEG = 1.0


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Ubah ke grayscale kalau citra masih berwarna, kalau sudah grayscale dibiarkan."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _resize_max(image: np.ndarray, max_dim: int = None) -> np.ndarray:
    """Kecilkan citra beresolusi sangat tinggi agar ukuran huruf optimal untuk OCR dan proses cepat."""
    max_dim = MAX_DIM if max_dim is None else max_dim
    h, w = image.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah."""
    pts = pts.reshape(4, 2).astype("float32")
    jumlah = pts.sum(axis=1)
    selisih = np.diff(pts, axis=1).ravel()

    urut = np.zeros((4, 2), dtype="float32")
    urut[0] = pts[np.argmin(jumlah)]
    urut[2] = pts[np.argmax(jumlah)]
    urut[1] = pts[np.argmin(selisih)]
    urut[3] = pts[np.argmax(selisih)]
    return urut


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Estimasi latar belakang dengan blur besar lalu bagi citra agar bayangan dan pencahayaan redup merata."""
    k = max(51, (min(gray.shape) // 20) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    return cv2.divide(gray, bg, scale=255)


def _deskew_lines(image: np.ndarray) -> np.ndarray:
    """Luruskan kemiringan baris teks (deskew) jika mayoritas baris konsisten miring."""
    gray = _to_gray(image)
    norm = _normalize_illumination(gray)
    th = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 45, 14
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(th, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles = []
    for c in contours:
        if cv2.contourArea(c) < 350:
            continue
        rect = cv2.minAreaRect(c)
        w, h = rect[1]
        angle = rect[2]
        if w < h:
            angle += 90
        if -45 <= angle <= 45:
            angles.append(angle)

    if len(angles) < 8:
        return image

    med_angle = float(np.median(angles))
    std_angle = float(np.std(angles))
    # Hanya putar jika kemiringan nyata dan konsisten antar baris
    if abs(med_angle) < DESKEW_MIN_DEG or abs(med_angle) > 35.0 or std_angle > 8.0:
        return image

    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), med_angle, 1.0)
    return cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def correct_perspective(image: np.ndarray, min_area_ratio: float = 0.2) -> np.ndarray:
    """
    Mendeteksi tepi/kontur kertas untuk transformasi perspektif, lalu
    meluruskan kemiringan baris teks (deskew).
    """
    img = _resize_max(image)
    gray = _to_gray(img)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    luas_foto = img.shape[0] * img.shape[1]

    for kontur in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(kontur) < min_area_ratio * luas_foto:
            break
        keliling = cv2.arcLength(kontur, True)
        pendekatan = cv2.approxPolyDP(kontur, 0.025 * keliling, True)

        if len(pendekatan) == 4:
            kiri_atas, kanan_atas, kanan_bawah, kiri_bawah = _order_points(pendekatan)
            lebar = int(max(np.linalg.norm(kanan_bawah - kiri_bawah),
                            np.linalg.norm(kanan_atas - kiri_atas)))
            tinggi = int(max(np.linalg.norm(kanan_atas - kanan_bawah),
                             np.linalg.norm(kiri_atas - kiri_bawah)))

            if lebar > 200 and tinggi > 200:
                asal = np.array([kiri_atas, kanan_atas, kanan_bawah, kiri_bawah], dtype="float32")
                tujuan = np.array([[0, 0], [lebar - 1, 0],
                                   [lebar - 1, tinggi - 1], [0, tinggi - 1]], dtype="float32")
                matriks = cv2.getPerspectiveTransform(asal, tujuan)
                img = cv2.warpPerspective(img, matriks, (lebar, tinggi))
                break

    return _deskew_lines(img)


def denoise_and_sharpen(image: np.ndarray, amount: float = 0.5, sigma: float = 1.0) -> np.ndarray:
    """
    Meratakan pencahayaan/bayangan dengan normalisasi latar belakang,
    meredam grain kamera, lalu mempertajam tepi karakter (unsharp masking).
    """
    img = _resize_max(image)
    gray = _to_gray(img)
    norm = _normalize_illumination(gray)
    # Redam noise/grain halus sebelum sharpening agar tidak ikut dipertajam
    norm = cv2.GaussianBlur(norm, (3, 3), 0)

    if amount > 0:
        blurred = cv2.GaussianBlur(norm, (0, 0), sigma)
        norm = cv2.addWeighted(norm, 1.0 + amount, blurred, -amount, 0)

    return norm


def adaptive_threshold(image: np.ndarray, block_size: int = 75, c: int = 12) -> np.ndarray:
    """
    Binarisasi adaptif (cv2.adaptiveThreshold) dengan block_size dan konstanta c
    yang terkalibrasi untuk citra setelah normalisasi latar belakang.
    """
    img = _resize_max(image)
    gray = _to_gray(img)

    if block_size % 2 == 0:
        block_size += 1
    block_size = max(block_size, 3)

    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, c,
    )


def _remove_ruled_lines(inv: np.ndarray) -> np.ndarray:
    """
    Hapus garis horizontal panjang (garis buku) dari citra biner terbalik (teks = putih).
    Celah vertikal kecil pada huruf yang tertimpa garis ditambal kembali.
    """
    w = inv.shape[1]
    panjang = max(60, w // 20)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (panjang, 1))
    garis = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk)
    if cv2.countNonZero(garis) == 0:
        return inv

    garis_tebal = cv2.dilate(garis, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    bersih = cv2.bitwise_and(inv, cv2.bitwise_not(garis_tebal))
    tambal = cv2.morphologyEx(bersih, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    return cv2.bitwise_or(bersih, cv2.bitwise_and(tambal, garis_tebal))


def apply_morphology(image: np.ndarray, min_area: int = 6, remove_lines: bool = True) -> np.ndarray:
    """
    Membersihkan bintik noise terisolasi menggunakan connected components tanpa
    mengikis atau menebalkan/menempelkan goresan huruf yang berdekatan,
    lalu (opsional) menghapus garis buku.
    """
    terbalik = cv2.bitwise_not(image)

    # Hapus komponen noise yang sangat kecil (< min_area piksel)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(terbalik, connectivity=8)
    if n_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(n_labels, dtype=np.uint8)
        keep[1:] = (areas[1:] >= min_area).astype(np.uint8) * 255
        bersih = keep[labels]
    else:
        bersih = terbalik

    if remove_lines:
        bersih = _remove_ruled_lines(bersih)

    return cv2.bitwise_not(bersih)