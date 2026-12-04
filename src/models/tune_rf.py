import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict

from src.config import MODEL_DIR, RANDOM_STATE
from src.data_loader import load_processed_data
from src.evaluate import evaluate_model


def cari_threshold(model, X_train, y_train, cv):
    """Cari threshold dengan F1 terbaik dari prediksi cross-validation di data LATIH."""
    proba_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, proba_cv)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(thresholds[i]), float(f1[i])


def tune_and_evaluate():
    X_train, X_test, y_train, y_test = load_processed_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Tuning hyperparameter (dinilai dengan PR-AUC, cocok untuk kelas timpang)
    param_dist = {
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", 0.3, 0.5],
        "class_weight": [None, "balanced", "balanced_subsample"],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        param_distributions=param_dist,
        n_iter=30,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)
    best_params = search.best_params_
    print("Hyperparameter terbaik:", best_params)
    print(f"PR-AUC cross-validation: {search.best_score_:.4f}")

    # 2. Cari threshold terbaik (pengganti batas default 0.5)
    model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **best_params)
    threshold, f1_cv = cari_threshold(model, X_train, y_train, cv)
    print(f"Threshold terbaik: {threshold:.4f} (F1 cross-validation: {f1_cv:.4f})")

    # 3. Latih model final di seluruh data latih, evaluasi di data test
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    evaluate_model(y_test, y_pred, y_proba, model_name="Random Forest (Tuned + Threshold)")

    # 4. Simpan model dan threshold
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "rf_tuned.pkl")
    with open(MODEL_DIR / "rf_tuned_config.json", "w") as f:
        json.dump({"params": best_params, "threshold": threshold}, f, indent=2)
    print(f"\nModel disimpan ke: {MODEL_DIR / 'rf_tuned.pkl'}")
    print(f"Threshold disimpan ke: {MODEL_DIR / 'rf_tuned_config.json'}")


if __name__ == "__main__":
    tune_and_evaluate()