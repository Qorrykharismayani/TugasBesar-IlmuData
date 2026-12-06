import joblib
from lightgbm import LGBMClassifier

from src.config import MODEL_DIR, RANDOM_STATE
from src.data_loader import load_processed_data
from src.evaluate import evaluate_model


def train_and_evaluate():
    X_train, X_test, y_train, y_test = load_processed_data()

    # LightGBM dengan penalti kelas timpang & pengaturan anti-overfitting
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        verbose=-1,
    )

    model.fit(X_train, y_train)

    # Prediksi di data test
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    evaluate_model(y_test, y_pred, y_proba, model_name="LightGBM (Balanced)")

    # Simpan model matang ke folder models/
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "lgbm_best.pkl"
    joblib.dump(model, save_path)
    print(f"\nModel berhasil disimpan ke: {save_path}")


if __name__ == "__main__":
    train_and_evaluate()