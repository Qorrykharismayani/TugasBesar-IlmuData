import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif

from src.config import DATA_PROCESSED, RANDOM_STATE, TARGET, N_FEATURES
from src.data_loader import get_raw_split


class BankruptcyFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Transformer seleksi fitur untuk digunakan di dalam sklearn Pipeline
    agar seleksi fitur di-fit ulang pada setiap fold CV (mencegah data leakage).
    """

    def __init__(self, corr_threshold=0.90, n_features=N_FEATURES, random_state=RANDOM_STATE):
        self.corr_threshold = corr_threshold
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # 1. Buang fitur konstan (cuma punya 1 nilai unik di data latih/fold)
        self.constant_cols_ = [c for c in X_df.columns if X_df[c].nunique() <= 1]
        X_curr = X_df.drop(columns=self.constant_cols_)

        # 2. Buang fitur multikolinearitas tinggi (jika corr_threshold diatur)
        if self.corr_threshold is not None:
            corr_matrix = X_curr.corr().abs()
            upper = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            self.high_corr_cols_ = [
                col for col in upper.columns if any(upper[col] > self.corr_threshold)
            ]
            X_curr = X_curr.drop(columns=self.high_corr_cols_)
        else:
            self.high_corr_cols_ = []

        # 3. Pilih top-k fitur berdasarkan Mutual Information
        # Jika n_features=None, pakai semua fitur yang tersedia setelah tahap 1 & 2
        if self.n_features is not None and self.n_features < X_curr.shape[1]:
            mi_scores = mutual_info_classif(
                X_curr, y, random_state=self.random_state
            )
            self.mi_scores_ = pd.Series(mi_scores, index=X_curr.columns).sort_values(
                ascending=False
            )
            self.selected_features_ = self.mi_scores_.head(self.n_features).index.tolist()
        else:
            self.mi_scores_ = None
            self.selected_features_ = X_curr.columns.tolist()

        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return X_df[self.selected_features_]


def build_processed_dataset(n_features=N_FEATURES):
    """Fungsi opsional untuk melihat ringkasan fitur terpilih di seluruh X_train."""
    X_train, X_test, y_train, y_test = get_raw_split()
    selector = BankruptcyFeatureSelector(
        corr_threshold=0.90, n_features=n_features, random_state=RANDOM_STATE
    )
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)

    print(f"Fitur konstan dibuang          : {len(selector.constant_cols_)} {selector.constant_cols_}")
    print(f"Fitur korelasi >0.90 dibuang   : {len(selector.high_corr_cols_)}")
    print(f"Total fitur terpilih           : {len(selector.selected_features_)}")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    train_df = X_train_sel.copy()
    train_df[TARGET] = y_train.values

    test_df = X_test_sel.copy()
    test_df[TARGET] = y_test.values

    train_df.to_csv(DATA_PROCESSED / "train.csv", index=False)
    test_df.to_csv(DATA_PROCESSED / "test.csv", index=False)

    with open(DATA_PROCESSED / "selected_features.json", "w") as f:
        json.dump(selector.selected_features_, f, indent=2)

    print("\nBerhasil disimpan ke data/processed/train.csv & test.csv!")
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    if selector.mi_scores_ is not None:
        print(f"\nDaftar {len(selector.selected_features_)} Fitur Terpilih:")
        for i, (feat, score) in enumerate(selector.mi_scores_.head(n_features).items(), 1):
            print(f"{i:2d}. {feat} (MI: {score:.4f})")


if __name__ == "__main__":
    build_processed_dataset()