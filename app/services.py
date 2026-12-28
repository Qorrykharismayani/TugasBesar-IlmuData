import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import MODEL_DIR, TARGET
from src.data_loader import get_raw_split, load_raw_data

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FITUR_TERPILIH_PATH = REPORTS_DIR / "fitur_terpilih.json"
JUMLAH_FITUR_CV_PATH = REPORTS_DIR / "jumlah_fitur_cv.csv"
JUMLAH_FITUR_FIG_PATH = FIGURES_DIR / "jumlah_fitur_cv.png"

MODEL_SPECS = [
    {"key": "lgbm", "name": "LightGBM", "model_file": "lgbm_tuned.pkl", "config_file": "lgbm_tuned_config.json"},
    {"key": "rf", "name": "Random Forest", "model_file": "rf_tuned.pkl", "config_file": "rf_tuned_config.json"},
    {"key": "svm", "name": "SVM (SVC)", "model_file": "svm_tuned.pkl", "config_file": "svm_tuned_config.json"},
]

KEY_FEATURES = [
    {"col": "Persistent EPS in the Last Four Seasons", "label": "Persistent EPS (4 Kuartal)", "unit": "Laba/saham ternormalisasi", "direction": "higher_better"},
    {"col": "Borrowing dependency", "label": "Borrowing Dependency", "unit": "Ketergantungan utang", "direction": "lower_better"},
    {"col": "Net Income to Stockholder's Equity", "label": "Net Income / Equity (ROE)", "unit": "Profitabilitas ekuitas", "direction": "higher_better"},
    {"col": "Interest Coverage Ratio (Interest expense to EBIT)", "label": "Interest Coverage Ratio", "unit": "Beban bunga / EBIT", "direction": "higher_better"},
    {"col": "Interest Expense Ratio", "label": "Interest Expense Ratio", "unit": "Proporsi beban bunga", "direction": "lower_better"},
    {"col": "Degree of Financial Leverage (DFL)", "label": "Degree of Financial Leverage", "unit": "Rasio leverage keuangan", "direction": "lower_better"},
    {"col": "Retained Earnings to Total Assets", "label": "Retained Earnings / Assets", "unit": "Laba ditahan / aset", "direction": "higher_better"},
    {"col": "Debt ratio %", "label": "Debt Ratio %", "unit": "Total utang / aset", "direction": "lower_better"},
    {"col": "ROA(C) before interest and depreciation before interest", "label": "ROA(C) Before Interest & Dep.", "unit": "Pengembalian aset", "direction": "higher_better"},
    {"col": "Equity to Liability", "label": "Equity to Liability", "unit": "Solvabilitas ekuitas", "direction": "higher_better"},
]


def load_analisis_jumlah_fitur():
    """Hasil src/analisis_jumlah_fitur.py: isi reports/fitur_terpilih.json, ditambah rata-rata
    CV PR-AUC tiap k dari reports/jumlah_fitur_cv.csv (kalau ada). None kalau JSON tidak ada/rusak."""
    try:
        info = json.loads(FITUR_TERPILIH_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    info["pr_auc_per_k"] = {}
    if JUMLAH_FITUR_CV_PATH.exists():
        try:
            cv = pd.read_csv(JUMLAH_FITUR_CV_PATH)
            info["pr_auc_per_k"] = dict(zip(cv["k"].astype(int), cv["Rata-rata mean"].astype(float)))
        except (OSError, ValueError, KeyError):
            pass
    return info


def label_fitur_aktif(config, analisis, default_n):
    """Label fitur aktif yang seragam di sidebar. Jumlah fitur dibaca dari config model;
    disebut 'hasil analisis jumlah fitur' kalau sama dengan k di reports/fitur_terpilih.json."""
    fs = (config or {}).get("feature_selection", {})
    n_sel = fs.get("n_features_selected", default_n)
    if analisis and analisis.get("k") == n_sel:
        return f"{n_sel} fitur (hasil analisis jumlah fitur)"
    return f"{n_sel} fitur ({fs.get('best_config', 'konfigurasi model')})"


@st.cache_resource
def load_model_registry():
    """Deteksi otomatis file .pkl & .json ketiga model di folder models/."""
    registry = {}
    for spec in MODEL_SPECS:
        model_path = MODEL_DIR / spec["model_file"]
        config_path = MODEL_DIR / spec["config_file"]

        config = None
        if config_path.exists():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                config = None

        pipeline = None
        if model_path.exists():
            try:
                pipeline = joblib.load(model_path)
            except Exception:
                pipeline = None

        registry[spec["key"]] = {
            **spec,
            "pipeline": pipeline,
            "config": config,
            "has_model": model_path.exists(),
            "has_config": config_path.exists(),
            "ready": pipeline is not None and config is not None and "threshold" in config,
        }
    return registry


@st.cache_data
def load_reference_data():
    df = load_raw_data()
    X_all = df.drop(columns=[TARGET])
    feature_cols = X_all.columns.tolist()

    stats = {
        col: {"min": float(X_all[col].min()), "max": float(X_all[col].max()), "median": float(X_all[col].median())}
        for col in feature_cols
    }
    median_row = X_all.median()

    _, X_test, _, y_test = get_raw_split()
    healthy_df = X_test[y_test == 0]
    bankrupt_df = X_test[y_test == 1]

    sample_healthy = healthy_df.iloc[0]
    sample_bankrupt = bankrupt_df.loc[bankrupt_df["Debt ratio %"].idxmax()]

    top_bankrupt = bankrupt_df.sort_values("Debt ratio %", ascending=False).head(3)
    csv_template = pd.concat([healthy_df.head(3), top_bankrupt], ignore_index=True)[feature_cols]

    return {
        "X_all": X_all,
        "feature_cols": feature_cols,
        "stats": stats,
        "median_row": median_row,
        "sample_healthy": sample_healthy,
        "sample_bankrupt": sample_bankrupt,
        "csv_template": csv_template,
    }


def predict_proba_safe(model, X_df):
    expected = getattr(model, "feature_names_in_", None)
    X_in = X_df[list(expected)] if (expected is not None and len(expected) < X_df.shape[1]) else X_df
    return model.predict_proba(X_in)[:, 1]


def validate_manual_inputs(parsed_inputs, stats):
    errors, values = [], {}
    for item in KEY_FEATURES:
        col, label, s = item["col"], item["label"], stats[item["col"]]
        raw = parsed_inputs[col].strip()

        if raw == "":
            errors.append(f"**{label}**: wajib diisi (tidak boleh kosong).")
            continue
        try:
            num = float(raw.replace(",", "."))
        except ValueError:
            errors.append(f"**{label}**: `'{raw}'` bukan format angka yang valid.")
            continue
        if np.isnan(num) or np.isinf(num):
            errors.append(f"**{label}**: nilai tidak valid (NaN/Inf).")
            continue
        if num < s["min"] or num > s["max"]:
            errors.append(f"**{label}**: nilai `{num}` di luar skala dataset (`{s['min']:.4f}` s.d. `{s['max']:.4f}`).")
            continue
        values[col] = num
    return values, errors


def build_ratio_diagnostics(X_all, stats, validated_values):
    rows = []
    for item in KEY_FEATURES:
        col, val = item["col"], validated_values[item["col"]]
        med = stats[col]["median"]
        pct = float((X_all[col] <= val).mean() * 100)

        if item["direction"] == "lower_better":
            zone, color, note = (
                ("Kritis", "#EF4444", "jauh di atas median industri") if pct >= 80
                else ("Waspada", "#F59E0B", "sedikit di atas median industri") if pct >= 60
                else ("Aman", "#10B981", "terkendali di bawah/sekitar median")
            )
        else:
            zone, color, note = (
                ("Kritis", "#EF4444", "jauh di bawah median industri") if pct <= 20
                else ("Waspada", "#F59E0B", "sedikit di bawah median industri") if pct <= 40
                else ("Aman", "#10B981", "kuat di atas median industri")
            )
        rows.append({"label": item["label"], "val": val, "median": med, "pct": pct, "zone": zone, "color": color, "note": note})
    return rows