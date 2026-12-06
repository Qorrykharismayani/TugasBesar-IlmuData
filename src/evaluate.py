import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from src.config import REPORT_DIR


def evaluate_model(nama_model, model, X_test, y_test):
    """Hitung semua metrik sekaligus biar seragam antar anggota kelompok."""
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = None

    hasil = {
        "model": nama_model,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score) if y_score is not None else None,
    }

    print(f"\n=== {nama_model} ===")
    for k, v in hasil.items():
        if k == "model":
            continue
        print(f"{k:10s}: {v:.4f}" if v is not None else f"{k:10s}: -")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    return hasil


def simpan_perbandingan(daftar_hasil, nama_file="hasil_perbandingan.csv"):
    """Gabungkan hasil bertiga jadi satu tabel untuk slide presentasi."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(daftar_hasil).sort_values("f1", ascending=False)
    path = REPORT_DIR / nama_file
    df.to_csv(path, index=False)
    print(f"\nTersimpan: {path}")
    return df