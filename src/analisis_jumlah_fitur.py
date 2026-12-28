"""Analisis jumlah fitur k (kesepakatan kelompok).

- Buang fitur konstan, tanpa filter korelasi (94 fitur).
- Di setiap fold StratifiedKFold(5): urutan Mutual Information dihitung HANYA dari data
  latih fold itu, lalu urutan yang sama dipakai untuk ketiga model dan semua k di fold itu.
- Tiga model baseline = estimator di eksperimen seleksi fitur lama tune_rf / tune_svm / tune_lgbm.
- k = 1..94, metrik PR-AUC (average_precision) di fold validasi.
- k terpilih (keputusan kelompok): rata-rata CV PR-AUC tiga model tertinggi.
  Pembanding: Kneedle (kneed.KneeLocator, concave, increasing) dan aturan 1-SE.

Jalankan: python -m src.analisis_jumlah_fitur
"""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from kneed import KneeLocator
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

from src.config import RANDOM_STATE, REPORT_DIR
from src.data_loader import get_raw_split

N_SPLITS = 5
MODELS = ["Random Forest", "SVM", "LightGBM"]
CSV_PATH = REPORT_DIR / "jumlah_fitur_cv.csv"
JSON_PATH = REPORT_DIR / "fitur_terpilih.json"
FIG_PATH = REPORT_DIR / "figures" / "jumlah_fitur_cv.png"


def buat_model(nama):
    """Estimator baseline, sama dengan eksperimen seleksi fitur lama di tune_*.py."""
    if nama == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1,
        )
    if nama == "SVM":
        # make_pipeline lama dengan probability=False: QuantileTransformer -> SVC RBF
        return Pipeline([
            ("scaler", QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                           random_state=RANDOM_STATE)),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                          random_state=RANDOM_STATE)),
        ])
    return LGBMClassifier(random_state=RANDOM_STATE, class_weight="balanced",
                          n_jobs=1, verbose=-1)


def skor(model, X_val):
    if hasattr(model, "predict_proba") and not isinstance(model, Pipeline):
        return model.predict_proba(X_val)[:, 1]
    return model.decision_function(X_val)


def urutan_mi(X, y):
    konstan = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=konstan)
    mi = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False), konstan


def eval_fold_k(fold, k, fitur, X_tr, y_tr, X_val, y_val):
    hasil = {"fold": fold, "k": k}
    for nama in MODELS:
        model = buat_model(nama)
        model.fit(X_tr[fitur], y_tr)
        hasil[nama] = average_precision_score(y_val, skor(model, X_val[fitur]))
    return hasil


def main():
    t0 = time.time()
    X_train, _, y_train, _ = get_raw_split()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Urutan MI per fold (hanya data latih fold)
    tugas = []
    for fold, (tr, val) in enumerate(cv.split(X_train, y_train)):
        X_tr, X_val = X_train.iloc[tr], X_train.iloc[val]
        y_tr, y_val = y_train.iloc[tr], y_train.iloc[val]
        mi_fold, konstan = urutan_mi(X_tr, y_tr)
        print(f"Fold {fold}: fitur konstan dibuang {konstan}, sisa {len(mi_fold)}")
        urutan = mi_fold.index.tolist()
        n_max = len(urutan)
        for k in range(1, n_max + 1):
            tugas.append((fold, k, urutan[:k], X_tr, y_tr, X_val, y_val))

    print(f"Menjalankan {len(tugas)} kombinasi (fold x k) x {len(MODELS)} model ...")
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(eval_fold_k)(*t) for t in tugas)
    per_fold = pd.DataFrame(rows)
    per_fold["Rata-rata"] = per_fold[MODELS].mean(axis=1)

    # 2. Ringkas per k: mean & std tiap model; rata-rata tiga model per fold -> mean & SE
    g = per_fold.groupby("k")
    ringkas = pd.DataFrame(index=g.size().index)
    for nama in MODELS + ["Rata-rata"]:
        ringkas[f"{nama} mean"] = g[nama].mean()
        ringkas[f"{nama} std"] = g[nama].std(ddof=1)
    ringkas["Rata-rata se"] = ringkas["Rata-rata std"] / np.sqrt(N_SPLITS)
    ringkas = ringkas.reset_index()

    ks = ringkas["k"].to_numpy()
    rata = ringkas["Rata-rata mean"].to_numpy()

    # 3a. Kneedle pada kurva rata-rata (tanpa smoothing; interp1d bawaan kneed)
    kl = KneeLocator(ks, rata, curve="concave", direction="increasing")
    k_knee = int(kl.knee) if kl.knee is not None else None
    smoothing = "tanpa smoothing (interp_method='interp1d', online=False)"
    if k_knee is None:
        kl = KneeLocator(ks, rata, curve="concave", direction="increasing",
                         interp_method="polynomial", polynomial_degree=7)
        k_knee = int(kl.knee)
        smoothing = "smoothing polinomial derajat 7 (kurva mentah tidak menghasilkan knee)"

    # 3b. k rata-rata tertinggi; 3c. aturan 1-SE; 3d. k terbaik tiap model
    i_max = int(np.argmax(rata))
    k_max = int(ks[i_max])
    batas_1se = rata[i_max] - ringkas["Rata-rata se"].iloc[i_max]
    k_1se = int(ks[np.argmax(rata >= batas_1se)])
    k_per_model = {n: int(ks[np.argmax(ringkas[f"{n} mean"].to_numpy())]) for n in MODELS}

    # k terpilih = rata-rata CV PR-AUC tertinggi (keputusan kelompok)
    k_terpilih = k_max

    # 4. Daftar fitur final: urutan MI dari SELURUH data latih
    mi_full, konstan_full = urutan_mi(X_train, y_train)
    fitur_final = mi_full.index[:k_terpilih].tolist()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ringkas.round(5).to_csv(CSV_PATH, index=False)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "k": k_terpilih,
            "metode": "rata-rata CV PR-AUC tertinggi (RF, SVM, LightGBM baseline, 5-fold)",
            "cv_pr_auc_rata_rata": round(float(rata[i_max]), 4),
            "pembanding": {
                "k_kneedle": k_knee,
                "metode_kneedle": "Kneedle (concave, increasing) pada rata-rata CV PR-AUC; " + smoothing,
                "k_1se": k_1se,
                "batas_1se": round(float(batas_1se), 4),
            },
            "k_terbaik_per_model": k_per_model,
            "fitur_konstan_dibuang": konstan_full,
            "fitur": fitur_final,
        }, f, indent=2, ensure_ascii=False)

    # 5. Grafik
    warna = {"Random Forest": "#2e7d32", "SVM": "#c62828", "LightGBM": "#1565c0"}
    fig, ax = plt.subplots(figsize=(11, 6))
    for nama in MODELS:
        ax.plot(ks, ringkas[f"{nama} mean"], color=warna[nama], lw=1.2, alpha=0.8, label=nama)
    ax.plot(ks, rata, color="black", lw=2.8, label="Rata-rata 3 model")
    ax.fill_between(ks, rata - ringkas["Rata-rata se"], rata + ringkas["Rata-rata se"],
                    color="black", alpha=0.12, label="±1 SE rata-rata")
    ax.axvline(k_terpilih, color="#e65100", ls="-", lw=2.6,
               label=f"k terpilih = {k_terpilih} (rata-rata tertinggi)")
    for k, gaya, label in [(k_knee, "--", f"Pembanding: Kneedle k={k_knee}"),
                           (k_1se, ":", f"Pembanding: 1-SE k={k_1se}")]:
        ax.axvline(k, color="#6a1b9a", ls=gaya, lw=1.4, label=label)
    ax.axhline(batas_1se, color="grey", ls=":", lw=1)
    ax.set_xlabel("Jumlah fitur k (urutan Mutual Information per fold)")
    ax.set_ylabel("CV PR-AUC (5-fold)")
    ax.set_title("PR-AUC vs jumlah fitur — baseline RF, SVM, LightGBM")
    ax.set_xlim(0, ks.max() + 2)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", fontsize=9)
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)

    # 6. Laporan
    durasi = time.time() - t0
    print(f"\nKneedle         : k = {k_knee} ({smoothing})")
    print(f"Rata-rata max   : k = {k_max} (PR-AUC {rata[i_max]:.4f})")
    print(f"Aturan 1-SE     : k = {k_1se} (batas {batas_1se:.4f})")
    print(f"Terbaik / model : {k_per_model}")
    print(f"k terpilih      : {k_terpilih} (rata-rata CV PR-AUC tertinggi)")
    lo, hi = max(1, k_terpilih - 5), k_terpilih + 5
    kolom = ["k"] + [f"{n} mean" for n in MODELS] + ["Rata-rata mean", "Rata-rata se"]
    print(ringkas.loc[ringkas["k"].between(lo, hi), kolom].round(4).to_string(index=False))
    print(f"\nFitur terpilih ({k_terpilih}):")
    for i, ft in enumerate(fitur_final, 1):
        print(f"{i:2d}. {ft} (MI {mi_full[ft]:.4f})")
    print(f"\nTersimpan: {CSV_PATH}, {JSON_PATH}, {FIG_PATH}")
    print(f"Lama eksekusi: {durasi / 60:.1f} menit")


if __name__ == "__main__":
    main()
