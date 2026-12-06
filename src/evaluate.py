import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from src.config import REPORT_DIR


def evaluate_model(y_true, y_pred, y_proba, model_name="Model"):
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "average_precision": round(average_precision_score(y_true, y_proba), 4),
    }

    cm = confusion_matrix(y_true, y_pred)
    print(f"\n=== Hasil Evaluasi: {model_name} ===")
    print(f"PR-AUC (AP) : {metrics['average_precision']:.4f}")
    print(f"ROC-AUC     : {metrics['roc_auc']:.4f}")
    print(f"F1-Score    : {metrics['f1_score']:.4f}")
    print(f"Recall      : {metrics['recall']:.4f}")
    print(f"Precision   : {metrics['precision']:.4f}")
    print(f"Accuracy    : {metrics['accuracy']:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    return metrics


def simpan_perbandingan(daftar_hasil, nama_file="hasil_perbandingan.csv"):
    """Gabungkan hasil bertiga jadi satu tabel untuk slide presentasi."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(daftar_hasil).sort_values("f1_score", ascending=False)
    path = REPORT_DIR / nama_file
    df.to_csv(path, index=False)
    print(f"\nTersimpan: {path}")
    return df
