import json
import tempfile

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR, RANDOM_STATE
from src.data_loader import get_raw_split
from src.evaluate import evaluate_model, pilih_threshold
from src.feature_selection import BankruptcyFeatureSelector


def tune_and_evaluate():
    # Pakai split mentah (95 fitur) supaya seleksi fitur masuk ke dalam Pipeline per fold
    X_train, X_test, y_train, y_test = get_raw_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Eksperimen perbandingan jumlah fitur berbasis CV (PR-AUC / Average Precision)
    print("=== 1. Eksperimen Seleksi Fitur (5-Fold CV PR-AUC) ===")
    feature_configs = [
        {"label": "Top 10 Fitur", "corr_threshold": 0.90, "n_features": 10},
        {"label": "Top 20 Fitur", "corr_threshold": 0.90, "n_features": 20},
        {"label": "Top 30 Fitur", "corr_threshold": 0.90, "n_features": 30},
        {"label": "Semua Fitur", "corr_threshold": None, "n_features": None},
    ]

    fs_results = []
    for cfg in feature_configs:
        pipe = Pipeline([
            (
                "selector",
                BankruptcyFeatureSelector(
                    corr_threshold=cfg["corr_threshold"],
                    n_features=cfg["n_features"],
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "model",
                LGBMClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ])
        scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
        )
        mean_ap = float(np.mean(scores))
        std_ap = float(np.std(scores))
        fs_results.append({**cfg, "cv_pr_auc_mean": round(mean_ap, 4), "cv_pr_auc_std": round(std_ap, 4)})
        print(f"{cfg['label']:<15} | CV PR-AUC: {mean_ap:.4f} (+/- {std_ap:.4f})")

    # Pilih konfigurasi fitur terbaik murni dari CV
    best_fs = max(fs_results, key=lambda x: x["cv_pr_auc_mean"])
    print(f"\n--> Konfigurasi fitur terbaik (CV): {best_fs['label']} (PR-AUC: {best_fs['cv_pr_auc_mean']:.4f})")

    # 2. Evaluasi Baseline (sebelum tuning, threshold default 0.5) dengan fitur terbaik
    baseline_pipe = Pipeline([
        (
            "selector",
            BankruptcyFeatureSelector(
                corr_threshold=best_fs["corr_threshold"],
                n_features=best_fs["n_features"],
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "model",
            LGBMClassifier(
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    ])
    baseline_pipe.fit(X_train, y_train)
    base_proba = baseline_pipe.predict_proba(X_test)[:, 1]
    base_pred = (base_proba >= 0.5).astype(int)
    baseline_metrics = evaluate_model(
        y_test, base_pred, base_proba, model_name=f"LightGBM Baseline ({best_fs['label']}, Th=0.5)"
    )

    # 3. Hyperparameter Tuning di dalam Pipeline (pakai cache memory sementara biar cepat)
    print("\n=== 2. Hyperparameter Tuning LightGBM (RandomizedSearchCV) ===")
    param_dist = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 63],
        "model__max_depth": [-1, 5, 10, 15],
        "model__min_child_samples": [10, 20, 30, 50],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__class_weight": [None, "balanced"],
    }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tune_pipe = Pipeline(
            [
                (
                    "selector",
                    BankruptcyFeatureSelector(
                        corr_threshold=best_fs["corr_threshold"],
                        n_features=best_fs["n_features"],
                        random_state=RANDOM_STATE,
                    ),
                ),
                (
                    "model",
                    LGBMClassifier(
                        random_state=RANDOM_STATE,
                        subsample_freq=1,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
            ],
            memory=tmpdir,
        )
        search = RandomizedSearchCV(
            tune_pipe,
            param_distributions=param_dist,
            n_iter=30,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        search.fit(X_train, y_train)
        best_model_params = {
            k.replace("model__", ""): v for k, v in search.best_params_.items()
        }
        best_cv_ap = float(search.best_score_)

    print("Hyperparameter terbaik:", best_model_params)
    print(f"PR-AUC cross-validation: {best_cv_ap:.4f}")

    # 4. Pilih threshold dengan aturan kelompok (recall CV >= 70%) dari CV data latih
    #    Model final dikalibrasi (Platt/sigmoid, sama seperti SVM): probabilitas LGBM mentah
    #    overconfident (banyak perusahaan bangkrut diberi proba ~0) sehingga threshold jatuh ke ~0.0005.
    #    ensemble=False -> satu LGBM di seluruh data + pemetaan sigmoid yang monoton,
    #    jadi urutan risiko (dan PR-AUC) tetap sama, hanya skala probabilitasnya yang dibetulkan.
    final_pipe = Pipeline([
        (
            "selector",
            BankruptcyFeatureSelector(
                corr_threshold=best_fs["corr_threshold"],
                n_features=best_fs["n_features"],
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "model",
            CalibratedClassifierCV(
                LGBMClassifier(
                    random_state=RANDOM_STATE,
                    subsample_freq=1,
                    n_jobs=-1,
                    verbose=-1,
                    **best_model_params,
                ),
                method="sigmoid",
                cv=cv,
                ensemble=False,
            ),
        ),
    ])
    threshold, th_info = pilih_threshold(final_pipe, X_train, y_train, cv, model_name="LightGBM")

    # 5. Fit Pipeline final di seluruh X_train, bandingkan threshold 0.5 vs threshold optimal
    final_pipe.fit(X_train, y_train)
    y_proba = final_pipe.predict_proba(X_test)[:, 1]

    y_pred_default = (y_proba >= 0.5).astype(int)
    tuned_default_metrics = evaluate_model(
        y_test, y_pred_default, y_proba, model_name=f"LightGBM Tuned ({best_fs['label']}, Th=0.5)"
    )

    y_pred_opt = (y_proba >= threshold).astype(int)
    tuned_opt_metrics = evaluate_model(
        y_test, y_pred_opt, y_proba, model_name=f"LightGBM Tuned ({best_fs['label']}, Th={threshold:.4f})"
    )

    # 6. Simpan Pipeline final (.pkl) & konfigurasi lengkap (.json)
    selected_features = final_pipe.named_steps["selector"].selected_features_
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_DIR / "lgbm_tuned.pkl")

    config_out = {
        "feature_selection": {
            "best_config": best_fs["label"],
            "corr_threshold": best_fs["corr_threshold"],
            "n_features_requested": best_fs["n_features"],
            "n_features_selected": len(selected_features),
            "cv_experiments": fs_results,
            "selected_features": selected_features,
        },
        "params": best_model_params,
        "calibration": "sigmoid (CalibratedClassifierCV, ensemble=False)",
        "cv_pr_auc": round(best_cv_ap, 4),
        "threshold": threshold,
        "threshold_selection": th_info,
        "test_evaluation": {
            "baseline_th_0.5": baseline_metrics,
            "tuned_th_0.5": tuned_default_metrics,
            "tuned_th_optimal": tuned_opt_metrics,
        },
    }
    with open(MODEL_DIR / "lgbm_tuned_config.json", "w") as f:
        json.dump(config_out, f, indent=2)

    print(f"\nPipeline final disimpan ke: {MODEL_DIR / 'lgbm_tuned.pkl'}")
    print(f"Konfigurasi & rekap disimpan ke: {MODEL_DIR / 'lgbm_tuned_config.json'}")


if __name__ == "__main__":
    tune_and_evaluate()