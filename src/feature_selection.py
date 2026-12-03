import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.config import DATA_PROCESSED, RANDOM_STATE, TARGET, N_FEATURES
from src.data_loader import get_raw_split


def select_features(X_train, y_train, corr_threshold=0.90, n_features=N_FEATURES):
    # 1. Buang fitur konstan (cuma punya 1 nilai unik)
    constant_cols = [c for c in X_train.columns if X_train[c].nunique() <= 1]

    # 2. Buang fitur nominal mata uang asing (Yuan) biar murni rasio universal
    currency_cols = [c for c in X_train.columns if "Yuan" in c]

    X_curr = X_train.drop(columns=list(set(constant_cols + currency_cols)))

    # 3. Buang fitur kembar/multikolinearitas tinggi (> 0.90) dari data train
    corr_matrix = X_curr.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    high_corr_cols = [
        col for col in upper.columns if any(upper[col] > corr_threshold)
    ]
    X_curr = X_curr.drop(columns=high_corr_cols)

    # 4. Ambil top 20 fitur terbaik dengan Mutual Information
    mi_scores = mutual_info_classif(
        X_curr, y_train, random_state=RANDOM_STATE
    )
    mi_series = pd.Series(mi_scores, index=X_curr.columns).sort_values(
        ascending=False
    )
    selected = mi_series.head(n_features).index.tolist()

    print(f"Fitur konstan dibuang       : {len(constant_cols)} {constant_cols}")
    print(f"Fitur mata uang dibuang     : {len(currency_cols)}")
    print(f"Fitur korelasi >{corr_threshold} dibuang : {len(high_corr_cols)}")
    print(f"Total fitur terpilih        : {len(selected)}")
    return selected, mi_series.head(n_features)


def build_processed_dataset():
    X_train, X_test, y_train, y_test = get_raw_split()
    selected_cols, top_mi = select_features(X_train, y_train)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    train_df = X_train[selected_cols].copy()
    train_df[TARGET] = y_train.values

    test_df = X_test[selected_cols].copy()
    test_df[TARGET] = y_test.values

    train_df.to_csv(DATA_PROCESSED / "train.csv", index=False)
    test_df.to_csv(DATA_PROCESSED / "test.csv", index=False)

    with open(DATA_PROCESSED / "selected_features.json", "w") as f:
        json.dump(selected_cols, f, indent=2)

    print("\nBerhasil disimpan ke data/processed/train.csv & test.csv!")
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print("\nDaftar 20 Fitur Terpilih:")
    for i, (feat, score) in enumerate(top_mi.items(), 1):
        print(f"{i:2d}. {feat} (MI: {score:.4f})")


if __name__ == "__main__":
    build_processed_dataset()