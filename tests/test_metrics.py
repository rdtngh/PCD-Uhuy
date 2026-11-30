"""
Uji mandiri skrip evaluasi pada pasangan teks buatan dengan CER/WER yang
sudah diketahui (proposal 5.4.5). Jalankan: python -m tests.test_metrics
"""
from src.metrics import cer, levenshtein, wer


def _sama(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_semua():
    # jarak edit klasik
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0
    assert levenshtein("flaw", "lawn") == 2
    assert levenshtein(["a", "b", "c"], ["a", "c"]) == 1

    # CER: 1 substitusi dari 10 karakter
    _sama(cer("abcdefghij", "abcdefghiX"), 0.1)
    # normalisasi huruf besar dan spasi tidak dihitung sebagai kesalahan
    _sama(cer("Data  Milik\nBSI", "data milik bsi"), 0.0)
    # OCR kosong -> 1
    _sama(cer("abc", ""), 1.0)
    _sama(wer("abc def", "   "), 1.0)
    # CER bisa > 1 karena penyisipan
    _sama(cer("ab", "abxxxx"), 2.0)

    # WER: 1 kata salah dari 4; tanda baca di tepi kata dibuang
    _sama(wer("data milik bank syariah", "data, milik bang syariah."), 0.25)
    # penghapusan satu kata dari 3
    _sama(wer("satu dua tiga", "satu tiga"), 1 / 3)

    # cocok dengan implementasi DP naif pada string acak
    import random
    def naif(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, y in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
        return d[-1]
    rng = random.Random(0)
    for _ in range(300):
        a = "".join(rng.choice("abc ") for _ in range(rng.randint(0, 25)))
        b = "".join(rng.choice("abc ") for _ in range(rng.randint(0, 25)))
        assert levenshtein(a, b) == naif(a, b), (a, b)


if __name__ == "__main__":
    test_semua()
    print("Semua uji metrik lulus.")
