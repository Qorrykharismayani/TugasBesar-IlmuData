from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")  # supaya gambar langsung disimpan tanpa buka jendela pop-up
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import TARGET
from src.data_loader import load_raw_data


FIGURES_DIR = Path("reports/figures")


def run_eda():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # 1. Ringkasan Data Cleaning & Kualitas Data
    n_rows, n_cols = df.shape
    n_features = X.shape[1]
    n_missing = int(df.isnull().sum().sum())
    n_duplicates = int(df.duplicated().sum())
    constant_cols = [c for c in X.columns if X[c].nunique() <= 1]

    class_counts = y.value_counts().sort_index()
    class_pct = y.value_counts(normalize=True).sort_index() * 100

    # Hitung pasangan fitur multikolinearitas tinggi (> 0.90)
    X_non_const = X.drop(columns=constant_cols)
    corr_matrix = X_non_const.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_cols = [col for col in upper.columns if any(upper[col] > 0.90)]

    print("=== RINGKASAN EDA: TAIWANESE BANKRUPTCY PREDICTION ===")
    print("Sumber Dataset      : UCI Machine Learning Repository (1999-2009)")
    print(f"Jumlah Data (Baris) : {n_rows:,}")
    print(f"Jumlah Fitur        : {n_features} (+ 1 target '{TARGET}' = {n_cols} kolom)")
    print(f"Missing Values      : {n_missing}")
    print(f"Data Duplikat       : {n_duplicates}")
    print(f"Fitur Konstan       : {len(constant_cols)} -> {constant_cols}")
    print(f"Fitur Korelasi >0.9 : {len(high_corr_cols)} kolom")
    print("\nDistribusi Kelas Target:")
    print(f"  - Tidak Bangkrut (0): {class_counts[0]:,} ({class_pct[0]:.2f}%)")
    print(f"  - Bangkrut (1)      : {class_counts[1]:,} ({class_pct[1]:.2f}%)")
    print(f"  - Rasio Ketimpangan : 1 : {class_counts[0] / class_counts[1]:.1f}")

    # Simpan ringkasan angka ke JSON untuk dokumentasi laporan/README
    summary = {
        "source": "UCI Machine Learning Repository - Taiwanese Bankruptcy Prediction (1999-2009)",
        "rows": n_rows,
        "features": n_features,
        "missing_values": n_missing,
        "duplicates": n_duplicates,
        "constant_features": constant_cols,
        "high_corr_features_gt_0_9": len(high_corr_cols),
        "class_distribution": {
            "tidak_bangkrut_0": {"count": int(class_counts[0]), "percent": round(float(class_pct[0]), 2)},
            "bangkrut_1": {"count": int(class_counts[1]), "percent": round(float(class_pct[1]), 2)},
        },
    }
    with open(FIGURES_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    sns.set_theme(style="whitegrid")

    # 2. Grafik 1: Distribusi Kelas Target (Imbalanced Data)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ["Tidak Bangkrut (0)", "Bangkrut (1)"]
    counts = [class_counts[0], class_counts[1]]
    colors = ["#2A9D8F", "#E76F51"]

    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="none")
    ax.set_title("Distribusi Kelas Dataset Kebangkrutan Perusahaan Taiwan", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Jumlah Perusahaan")
    ax.set_ylim(0, max(counts) * 1.15)

    for bar, count, pct in zip(bars, counts, [class_pct[0], class_pct[1]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 120,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_distribusi_kelas.png", dpi=200)
    plt.close()

    # 3. Grafik 2: Heatmap Korelasi 12 Fitur dengan Korelasi Tertinggi (Bukti Multikolinearitas)
    corr_counts = (corr_matrix > 0.85).sum().sort_values(ascending=False)
    top_corr_cols = corr_counts.head(12).index.tolist()
    short_names = [c[:26] + "..." if len(c) > 29 else c for c in top_corr_cols]

    fig, ax = plt.subplots(figsize=(9, 7))
    sub_corr = X_non_const[top_corr_cols].corr()
    sub_corr.index = short_names
    sub_corr.columns = short_names

    sns.heatmap(sub_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
    ax.set_title("Heatmap Korelasi 12 Fitur dengan Multikolinearitas Tertinggi", fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=40, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_heatmap_multikolinearitas.png", dpi=200)
    plt.close()

    # 4. Grafik 3: Perbandingan 4 Rasio Keuangan Utama (Sehat vs Bangkrut)
    key_features = [
        "Debt ratio %",
        "ROA(C) before interest and depreciation before interest",
        "Persistent EPS in the Last Four Seasons",
        "Retained Earnings to Total Assets",
    ]
    short_titles = [
        "Debt Ratio %",
        "ROA(C) Before Interest & Dep.",
        "Persistent EPS (Last 4 Seasons)",
        "Retained Earnings / Total Assets",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    df_plot = df.copy()
    df_plot["Status"] = df_plot[TARGET].map({0: "Tidak Bangkrut", 1: "Bangkrut"})

    for ax, col, title in zip(axes.flat, key_features, short_titles):
        sns.boxplot(
            data=df_plot,
            x="Status",
            y=col,
            hue="Status",
            palette={"Tidak Bangkrut": "#2A9D8F", "Bangkrut": "#E76F51"},
            legend=False,
            ax=ax,
            fliersize=2.5,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Nilai Rasio")

    fig.suptitle("Perbandingan 4 Rasio Keuangan Utama: Perusahaan Sehat vs Bangkrut", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_perbandingan_rasio_utama.png", dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\nSemua grafik & ringkasan berhasil disimpan di: {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    run_eda()