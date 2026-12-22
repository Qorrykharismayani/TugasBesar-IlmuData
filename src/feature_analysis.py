import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import KEY_FEATURES  # noqa: E402


def detect_target_column(df: pd.DataFrame) -> str:
    for candidate in ["Bankrupt?", "Bankrupt", "target", "label"]:
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        unique_vals = set(df[col].dropna().unique())
        if unique_vals.issubset({0, 1}) and len(unique_vals) == 2:
            return col
    raise ValueError("Kolom target (0/1) tidak ditemukan di dataset.")


def pilih_threshold_rule(
    y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.70
) -> dict:
    # Aturan kelompok: precision tertinggi dengan recall CV >= 70%
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    prec, rec = prec[:-1], rec[:-1]

    if len(thr) == 0:
        return {"threshold": 0.5, "cv_precision": 0.0, "cv_recall": 0.0, "cv_f1": 0.0}

    valid = np.where(rec >= min_recall)[0]
    if len(valid) > 0:
        best_idx = int(valid[int(np.argmax(prec[valid]))])
    else:
        best_idx = int(np.argmax(rec))

    p = float(prec[best_idx])
    r = float(rec[best_idx])
    f1 = 2 * p * r / (p + r + 1e-12)
    return {
        "threshold": float(thr[best_idx]),
        "cv_precision": p,
        "cv_recall": r,
        "cv_f1": float(f1),
    }


def compute_parameter_cutoff(x_train_col: pd.Series, y_train: np.ndarray) -> dict:
    sehat_vals = x_train_col[y_train == 0]
    bangkrut_vals = x_train_col[y_train == 1]

    med_sehat = float(sehat_vals.median())
    med_bangkrut = float(bangkrut_vals.median())

    # Arah ditentukan langsung dari perbandingan median data latih
    direction = "lower_better" if med_bangkrut > med_sehat else "higher_better"

    stump = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=42)
    stump.fit(x_train_col.values.reshape(-1, 1), y_train)
    raw_cut = float(stump.tree_.threshold[0])

    if raw_cut == -2.0:
        raw_cut = (med_sehat + med_bangkrut) / 2.0

    if direction == "lower_better":
        zona_sehat = f"< {raw_cut:.4f}"
        zona_bangkrut = f">= {raw_cut:.4f}"
    else:
        zona_sehat = f"> {raw_cut:.4f}"
        zona_bangkrut = f"<= {raw_cut:.4f}"

    return {
        "direction": direction,
        "median_sehat": round(med_sehat, 4),
        "median_bangkrut": round(med_bangkrut, 4),
        "cutoff": round(raw_cut, 4),
        "zona_sehat": zona_sehat,
        "zona_bangkrut": zona_bangkrut,
    }


def evaluate_single_feature_models(
    X_train_col: np.ndarray,
    y_train: np.ndarray,
    X_test_col: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "lgbm": LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        ),
        "rf": RandomForestClassifier(
            n_estimators=100,
            max_depth=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        ]),
    }

    results = {}
    for name, model in models.items():
        oof_probs = cross_val_predict(model, X_train_col, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_info = pilih_threshold_rule(y_train, oof_probs, min_recall=0.70)
        best_th = cv_info["threshold"]
        cv_pr_auc = float(average_precision_score(y_train, oof_probs))

        model.fit(X_train_col, y_train)
        test_probs = model.predict_proba(X_test_col)[:, 1]
        test_preds = (test_probs >= best_th).astype(int)

        results[name] = {
            "threshold_prob": round(best_th, 4),
            "cv_pr_auc": round(cv_pr_auc, 4),
            "cv_precision": round(cv_info["cv_precision"], 4),
            "cv_recall": round(cv_info["cv_recall"], 4),
            "cv_f1": round(cv_info["cv_f1"], 4),
            "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        }

    # Pilih model terbaik dari skor CV (CV PR-AUC -> CV F1 -> CV Recall)
    best_model_key = max(
        results.keys(),
        key=lambda k: (results[k]["cv_pr_auc"], results[k]["cv_f1"], results[k]["cv_recall"]),
    )
    label_map = {"lgbm": "LightGBM", "rf": "Random Forest", "svm": "SVM"}
    results["best_model"] = label_map[best_model_key]
    return results


def main():
    train_path = ROOT_DIR / "data" / "processed" / "train.csv"
    test_path = ROOT_DIR / "data" / "processed" / "test.csv"
    out_path = ROOT_DIR / "models" / "feature_thresholds.json"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    target_col = detect_target_column(train_df)
    y_train = train_df[target_col].values
    y_test = test_df[target_col].values

    analysis_rows = []
    print("Memulai analisis ambang batas & perbandingan 3 model untuk 10 parameter utama...\n")

    for idx, feat in enumerate(KEY_FEATURES, start=1):
        col = feat["col"].strip()
        label = feat["label"]

        print(f"[{idx}/10] Menganalisis: {label}...")
        cutoff_info = compute_parameter_cutoff(train_df[col], y_train)
        model_scores = evaluate_single_feature_models(
            train_df[[col]].values,
            y_train,
            test_df[[col]].values,
            y_test,
        )

        row = {
            "col": col,
            "label": label,
            "unit": feat["unit"],
            **cutoff_info,
            "models": model_scores,
        }
        analysis_rows.append(row)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(analysis_rows, f, indent=2, ensure_ascii=False)

    summary_table = pd.DataFrame([
        {
            "Parameter": r["label"],
            "Arah": r["direction"],
            "Zona Sehat": r["zona_sehat"],
            "Zona Bangkrut": r["zona_bangkrut"],
            "CV PR-AUC LGBM": r["models"]["lgbm"]["cv_pr_auc"],
            "CV PR-AUC RF": r["models"]["rf"]["cv_pr_auc"],
            "CV PR-AUC SVM": r["models"]["svm"]["cv_pr_auc"],
            "Terbaik (CV)": r["models"]["best_model"],
        }
        for r in analysis_rows
    ])

    print("\n=== HASIL TABEL AMBANG BATAS PARAMETER & SKOR CV 3 MODEL ===")
    print(summary_table.to_string(index=False))
    print(f"\nFile berhasil disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
