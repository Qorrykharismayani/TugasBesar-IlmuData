import json
import tempfile

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC

from src.config import MODEL_DIR, RANDOM_STATE
from src.data_loader import get_raw_split
from src.evaluate import evaluate_model
from src.feature_selection import BankruptcyFeatureSelector


def make_scaler(name):
    """SVM sensitif terhadap skala fitur; beberapa rasio punya outlier sampai 1e10."""
    if name == "quantile":
        return QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                   random_state=RANDOM_STATE)
    if name == "robust":
        return RobustScaler()
    return StandardScaler()


def make_svc(probability, **params):
    """SVC(probability=True) deprecated sejak sklearn 1.9 -> pakai CalibratedClassifierCV
    (Platt/sigmoid) supaya predict_proba tetap tersedia untuk threshold & Streamlit.
    probability=False dipakai saat tuning: PR-AUC cukup dari decision_function (lebih cepat)."""
    svc = SVC(random_state=RANDOM_STATE, **params)
    if not probability:
        return svc
    return CalibratedClassifierCV(svc, method="sigmoid", ensemble=False)


def make_pipeline(fs_cfg, scaler="quantile", memory=None, probability=True, **svc_params):
    params = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced"}
    params.update(svc_params)
    return Pipeline(
        [
            (
                "selector",
                BankruptcyFeatureSelector(
                    corr_threshold=fs_cfg["corr_threshold"],
                    n_features=fs_cfg["n_features"],
                    random_state=RANDOM_STATE,
                ),
            ),
            ("scaler", make_scaler(scaler)),
            ("model", make_svc(probability, **params)),
        ],
        memory=memory,
    )


def cari_threshold(pipeline, X_train, y_train, cv):
    """Cari threshold dengan F1 terbaik dari prediksi cross-validation di data LATIH."""
    proba_cv = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, proba_cv)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(thresholds[i]), float(f1[i])


def tune_and_evaluate():
    # Pakai split mentah (95 fitur) supaya seleksi fitur masuk ke dalam Pipeline per fold
    X_train, X_test, y_train, y_test = get_raw_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Eksperimen perbandingan jumlah fitur berbasis CV (PR-AUC / Average Precision)
    #    probability=False di sini: PR-AUC cukup pakai decision_function, jauh lebih cepat
    print("=== 1. Eksperimen Seleksi Fitur (5-Fold CV PR-AUC) ===")
    feature_configs = [
        {"label": "Top 10 Fitur", "corr_threshold": 0.90, "n_features": 10},
        {"label": "Top 20 Fitur", "corr_threshold": 0.90, "n_features": 20},
        {"label": "Top 30 Fitur", "corr_threshold": 0.90, "n_features": 30},
        {"label": "Semua Fitur", "corr_threshold": None, "n_features": None},
    ]

    fs_results = []
    for cfg in feature_configs:
        pipe = make_pipeline(cfg, probability=False)
        scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
        )
        mean_ap = float(np.mean(scores))
        std_ap = float(np.std(scores))
        fs_results.append({**cfg, "cv_pr_auc_mean": round(mean_ap, 4), "cv_pr_auc_std": round(std_ap, 4)})
        print(f"{cfg['label']:<15} | CV PR-AUC: {mean_ap:.4f} (+/- {std_ap:.4f})")

    best_fs = max(fs_results, key=lambda x: x["cv_pr_auc_mean"])
    print(f"\n--> Konfigurasi fitur terbaik (CV): {best_fs['label']} (PR-AUC: {best_fs['cv_pr_auc_mean']:.4f})")

    # 2. Evaluasi Baseline (sebelum tuning, threshold default 0.5) dengan fitur terbaik
    baseline_pipe = make_pipeline(best_fs)
    baseline_pipe.fit(X_train, y_train)
    base_proba = baseline_pipe.predict_proba(X_test)[:, 1]
    base_pred = (base_proba >= 0.5).astype(int)
    baseline_metrics = evaluate_model(
        y_test, base_pred, base_proba, model_name=f"SVM Baseline ({best_fs['label']}, Th=0.5)"
    )

    # 3. Hyperparameter Tuning di dalam Pipeline (scaler ikut di-tuning)
    print("\n=== 2. Hyperparameter Tuning SVM (RandomizedSearchCV) ===")
    param_dist = {
        "scaler": [make_scaler("quantile"), make_scaler("robust"), make_scaler("standard")],
        "model__C": [0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
        "model__gamma": ["scale", 0.001, 0.005, 0.01, 0.05, 0.1],
        "model__class_weight": [None, "balanced"],
    }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        search = RandomizedSearchCV(
            make_pipeline(best_fs, memory=tmpdir, probability=False),
            param_distributions=param_dist,
            n_iter=30,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        search.fit(X_train, y_train)
        best_scaler = {QuantileTransformer: "quantile", RobustScaler: "robust",
                       StandardScaler: "standard"}[type(search.best_params_["scaler"])]
        best_model_params = {
            k.replace("model__", ""): v
            for k, v in search.best_params_.items() if k.startswith("model__")
        }
        best_cv_ap = float(search.best_score_)

    print(f"Scaler terbaik: {best_scaler}")
    print("Hyperparameter terbaik:", best_model_params)
    print(f"PR-AUC cross-validation: {best_cv_ap:.4f}")

    # 4. Cari threshold optimal dari CV data latih (bukan data test)
    final_pipe = make_pipeline(best_fs, scaler=best_scaler, **best_model_params)
    threshold, f1_cv = cari_threshold(final_pipe, X_train, y_train, cv)
    print(f"Threshold terbaik (CV): {threshold:.4f} (F1 CV: {f1_cv:.4f})")

    # 5. Fit Pipeline final di seluruh X_train, bandingkan threshold 0.5 vs threshold optimal
    final_pipe.fit(X_train, y_train)
    y_proba = final_pipe.predict_proba(X_test)[:, 1]

    y_pred_default = (y_proba >= 0.5).astype(int)
    tuned_default_metrics = evaluate_model(
        y_test, y_pred_default, y_proba, model_name=f"SVM Tuned ({best_fs['label']}, Th=0.5)"
    )

    y_pred_opt = (y_proba >= threshold).astype(int)
    tuned_opt_metrics = evaluate_model(
        y_test, y_pred_opt, y_proba, model_name=f"SVM Tuned ({best_fs['label']}, Th={threshold:.4f})"
    )

    # 6. Simpan Pipeline final (.pkl) & konfigurasi lengkap (.json) — format sama dgn LightGBM
    selected_features = final_pipe.named_steps["selector"].selected_features_
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_DIR / "svm_tuned.pkl")

    config_out = {
        "feature_selection": {
            "best_config": best_fs["label"],
            "corr_threshold": best_fs["corr_threshold"],
            "n_features_requested": best_fs["n_features"],
            "n_features_selected": len(selected_features),
            "cv_experiments": fs_results,
            "selected_features": selected_features,
        },
        "scaler": best_scaler,
        "params": best_model_params,
        "cv_pr_auc": round(best_cv_ap, 4),
        "threshold": threshold,
        "cv_f1_at_threshold": round(f1_cv, 4),
        "test_evaluation": {
            "baseline_th_0.5": baseline_metrics,
            "tuned_th_0.5": tuned_default_metrics,
            "tuned_th_optimal": tuned_opt_metrics,
        },
    }
    with open(MODEL_DIR / "svm_tuned_config.json", "w") as f:
        json.dump(config_out, f, indent=2)

    print(f"\nPipeline final disimpan ke: {MODEL_DIR / 'svm_tuned.pkl'}")
    print(f"Konfigurasi & rekap disimpan ke: {MODEL_DIR / 'svm_tuned_config.json'}")


if __name__ == "__main__":
    tune_and_evaluate()
