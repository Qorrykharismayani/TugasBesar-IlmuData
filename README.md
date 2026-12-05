# Early Warning System — Prediksi Kebangkrutan Perusahaan

Sistem prediksi risiko kebangkrutan perusahaan berbasis *Machine Learning* dengan antarmuka web **Streamlit** menggunakan dataset **UCI Taiwanese Bankruptcy Prediction (1999–2009)**.

## 1. Ringkasan Dataset & EDA
* **Sumber:** [UCI Machine Learning Repository — Taiwanese Bankruptcy Prediction](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction) (Taiwan Economic Journal, 1999–2009).
* **Dimensi:** 6.819 perusahaan × 95 rasio keuangan (+ 1 kolom target `Bankrupt?`).
* **Kualitas Data:** 0 *missing values*, 0 data duplikat, 1 fitur konstan (`Net Income Flag`), dan 19 fitur dengan korelasi tinggi (> 0,90).
* **Distribusi Kelas (*Imbalanced*):** 6.599 Tidak Bangkrut (96,77%) vs 220 Bangkrut (3,23%) — rasio ketimpangan **1 : 30**.
* Dokumentasi lengkap EDA tersedia di `notebooks/00_eda.ipynb` dan grafik tersimpan di `reports/figures/`.

## 2. Struktur Proyek
```text
TugasBesar-IlmuData/
├── .streamlit/
│   └── config.toml                # Konfigurasi tema Dark Mode Streamlit
├── app/
│   ├── app.py                     # Entry point aplikasi web Streamlit
│   ├── services.py                # Registry 3 model, loader data, validasi & diagnosis
│   ├── views.py                   # Komponen 4 tab (Manual, CSV, Perbandingan, EDA)
│   └── style.css                  # Styling responsif dashboard
├── data/
│   └── raw/data.csv               # Dataset mentah UCI
├── models/                        # Pipeline model tersimpan (.pkl) & konfigurasi (.json)
├── notebooks/
│   └── 00_eda.ipynb               # Dokumentasi EDA, kualitas data & visualisasi
├── reports/
│   └── figures/                   # Grafik EDA & eda_summary.json
├── src/
│   ├── config.py                  # Path & konstanta proyek (RANDOM_STATE = 42)
│   ├── data_loader.py             # Stratified train/test split (80:20)
│   ├── eda.py                     # Skrip generator statistik & grafik EDA
│   ├── evaluate.py                # Evaluasi metrik (PR-AUC, ROC-AUC, F1, Recall, Precision, CM)
│   ├── feature_selection.py       # BankruptcyFeatureSelector (sklearn Pipeline transformer)
│   └── models/
│       └── tune_lgbm.py           # Eksperimen fitur, tuning LightGBM & optimasi threshold CV
├── requirements.txt
└── README.md