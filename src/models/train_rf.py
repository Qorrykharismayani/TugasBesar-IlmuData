import joblib
from sklearn.ensemble import RandomForestClassifier

from src.config import MODEL_DIR, RANDOM_STATE
from src.data_loader import load_processed_data
from src.evaluate import evaluate_model


def train_and_evaluate():
    X_train, X_test, y_train, y_test = load_processed_data()

    # Random Forest dengan penalti kelas timpang & pengaturan anti-overfitting
    model = RandomForestClassifier(
        n_estimators=300,                   # jumlah pohon
        max_features="sqrt",                # tiap percabangan hanya melihat sebagian fitur
        min_samples_leaf=5,                 # tiap daun minimal 5 data, mencegah menghafal noise
        class_weight="balanced_subsample",  # kelas bangkrut diberi bobot lebih besar di tiap pohon
        random_state=RANDOM_STATE,
        n_jobs=-1,                          # pakai semua inti CPU agar cepat
    )

    model.fit(X_train, y_train)

    # Prediksi di data test
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    evaluate_model(y_test, y_pred, y_proba, model_name="Random Forest (Balanced)")

    # Simpan model matang ke folder models/
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "rf_best.pkl"
    joblib.dump(model, save_path)
    print(f"\nModel berhasil disimpan ke: {save_path}")


if __name__ == "__main__":
    train_and_evaluate()