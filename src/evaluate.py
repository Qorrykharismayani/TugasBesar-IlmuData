import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_predict

from src.config import MIN_RECALL, REPORT_DIR

# Threshold yang ditampilkan di tabel perbandingan (selain threshold terpilih)
THRESHOLD_GRID = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40, 0.50]


def _metrik_threshold(y_true, proba, th):
    y_pred = (proba >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(th), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "f2_score": round(fbeta_score(y_true, y_pred, beta=2, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def pilih_threshold(pipeline, X_train, y_train, cv, model_name, min_recall=MIN_RECALL):
    """Aturan threshold kelompok (sama untuk SVM, LightGBM, RF).

    1. Prediksi probabilitas CV di data LATIH (cross_val_predict) -> tidak menyentuh data test.
    2. Bandingkan precision, recall, F1, F2, FP, FN di berbagai threshold.
    3. Pilih threshold dengan precision tertinggi di antara yang recall-nya >= min_recall
       (sistem peringatan dini: minimal min_recall perusahaan bangkrut harus tertangkap).

    Mengembalikan (threshold, info) dengan info berisi aturan, metrik CV di threshold
    terpilih, tabel perbandingan, dan path grafik.
    """
    proba_cv = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, proba_cv)
    precision, recall = precision[:-1], recall[:-1]  # sejajarkan dengan thresholds

    kandidat = np.flatnonzero(recall >= min_recall)
    if kandidat.size == 0:
        raise ValueError(f"Tidak ada threshold dengan recall CV >= {min_recall}")
    i = int(kandidat[np.argmax(precision[kandidat])])
    threshold = float(thresholds[i])

    terpilih = _metrik_threshold(y_train, proba_cv, threshold)
    tabel = [_metrik_threshold(y_train, proba_cv, th)
             for th in sorted(THRESHOLD_GRID + [threshold])]

    print(f"\n=== Perbandingan Threshold {model_name} (5-Fold CV, Data Latih) ===")
    print(pd.DataFrame(tabel).to_string(index=False))
    print(f"--> Aturan: precision tertinggi dengan recall >= {min_recall:.0%}")
    print(f"--> Threshold terpilih: {threshold:.4f} | Recall {terpilih['recall']:.4f} | "
          f"Precision {terpilih['precision']:.4f} | F1 {terpilih['f1_score']:.4f}")

    # Grafik trade-off precision / recall / F1 terhadap threshold
    fig_dir = REPORT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"threshold_{model_name.lower().replace(' ', '_')}.png"
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thresholds, precision, label="Precision")
    ax.plot(thresholds, recall, label="Recall")
    ax.plot(thresholds, f1, label="F1")
    ax.axhline(min_recall, color="gray", ls=":", lw=1, label=f"Recall minimum {min_recall:.0%}")
    ax.axvline(threshold, color="black", ls="--", lw=1, label=f"Threshold terpilih {threshold:.3f}")
    ax.set_xlim(0, min(1.0, max(0.6, threshold * 3)))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Skor (CV data latih)")
    ax.set_title(f"Trade-off Threshold — {model_name}")
    ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"Grafik threshold disimpan ke: {fig_path}")

    info = {
        "rule": f"precision tertinggi dengan recall CV >= {min_recall}",
        "min_recall": min_recall,
        "cv_at_threshold": terpilih,
        "cv_threshold_table": tabel,
        "figure": str(fig_path.relative_to(REPORT_DIR.parent)).replace("\\", "/"),
    }
    return threshold, info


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
