"""Jumlah fitur k yang disepakati kelompok (hasil src/analisis_jumlah_fitur.py).

k dipilih dari rata-rata CV PR-AUC tiga model (RF, SVM, LightGBM) yang tertinggi,
dengan Kneedle dan aturan 1-SE sebagai pembanding; urutan fitur dari Mutual Information.
Hasil per k ada di reports/jumlah_fitur_cv.csv, daftar fitur terpilih di
reports/fitur_terpilih.json.
"""
import json

from src.config import REPORT_DIR

FITUR_TERPILIH_PATH = REPORT_DIR / "fitur_terpilih.json"
JUMLAH_FITUR_CV_PATH = REPORT_DIR / "jumlah_fitur_cv.csv"

SUMBER_K = (
    "k dari reports/jumlah_fitur_cv.csv: rata-rata CV PR-AUC tiga model (RF, SVM, LightGBM) "
    "tertinggi; Kneedle dan 1-SE sebagai pembanding (reports/fitur_terpilih.json). "
    "Urutan fitur dari Mutual Information (src/analisis_jumlah_fitur.py)"
)


def muat_fitur_terpilih():
    """Kembalikan (k, daftar_fitur) dari reports/fitur_terpilih.json.

    Menerima list fitur, atau dict yang berisi list fitur (dan opsional k)."""
    with open(FITUR_TERPILIH_PATH, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        fitur = data
        k = len(fitur)
    elif isinstance(data, dict):
        kunci = next((key for key in ("fitur", "features", "selected_features") if key in data), None)
        lists = [v for v in data.values() if isinstance(v, list)]
        if kunci is not None:
            fitur = data[kunci]
        elif len(lists) == 1:
            fitur = lists[0]
        else:
            raise ValueError(f"Format {FITUR_TERPILIH_PATH} tidak dikenali: {list(data)}")
        k = next((data[key] for key in ("k", "K", "k_terpilih", "K_TERPILIH", "n_features")
                  if isinstance(data.get(key), int)), len(fitur))
    else:
        raise ValueError(f"Format {FITUR_TERPILIH_PATH} tidak dikenali")

    if k != len(fitur):
        raise ValueError(f"k={k} tidak sama dengan jumlah fitur di daftar ({len(fitur)})")
    return k, fitur
