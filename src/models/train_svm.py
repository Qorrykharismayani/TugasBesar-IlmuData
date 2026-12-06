import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

from src.config import MODEL_DIR, RANDOM_STATE
from src.data_loader import load_processed_data
from src.evaluate import evaluate_model


def build_svm_pipeline():
    """SVM wajib diskalakan dulu: beberapa rasio punya outlier ekstrem (sampai 1e10),
    jadi pakai QuantileTransformer (tahan outlier) sebelum SVC."""
    return Pipeline([
        ("scaler", QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                       random_state=RANDOM_STATE)),
        ("model", SVC(
            kernel="rbf",             # kernel non-linear
            C=1.0,                    # kekuatan penalti kesalahan klasifikasi
            gamma="scale",            # lebar kernel RBF otomatis dari varians data
            class_weight="balanced",  # kelas bangkrut (3,23%) diberi bobot lebih besar
            random_state=RANDOM_STATE,
        )),
    ])


def train_and_evaluate():
    X_train, X_test, y_train, y_test = load_processed_data()

    model = build_svm_pipeline()
    model.fit(X_train, y_train)

    # Baseline: keputusan asli SVM (decision_function >= 0).
    # PR-AUC & ROC-AUC cukup pakai skor jarak ke hyperplane, tidak perlu probabilitas.
    # Versi dengan probabilitas terkalibrasi + threshold optimal ada di tune_svm.py.
    y_pred = model.predict(X_test)
    y_score = model.decision_function(X_test)

    evaluate_model(y_test, y_pred, y_score, model_name="SVM RBF (Balanced)")

    # Simpan model matang ke folder models/
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "svm_best.pkl"
    joblib.dump(model, save_path)
    print(f"\nModel berhasil disimpan ke: {save_path}")


if __name__ == "__main__":
    train_and_evaluate()
