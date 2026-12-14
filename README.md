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
│       ├── train_lgbm.py          # Baseline LightGBM
│       ├── tune_lgbm.py           # Eksperimen fitur, tuning LightGBM & optimasi threshold CV
│       ├── train_rf.py            # Baseline Random Forest
│       ├── tune_rf.py             # Tuning Random Forest & optimasi threshold CV
│       ├── train_svm.py           # Baseline SVM (RBF + QuantileTransformer)
│       └── tune_svm.py            # Eksperimen fitur, tuning SVM & optimasi threshold CV
├── requirements.txt
└── README.md
```

## 3. Cara Menjalankan

### 3.1 Instalasi
Membutuhkan **Python 3.12**. Jalankan semua perintah dari folder root proyek.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 3.2 Latih Model
File model `.pkl` **tidak disimpan di Git** (lihat `.gitignore`), jadi setiap kali selesai *clone* model harus dilatih dulu. Aplikasi Streamlit memakai hasil script `tune_*`:

```bash
python -m src.models.tune_lgbm   # -> models/lgbm_tuned.pkl + lgbm_tuned_config.json
python -m src.models.tune_rf     # -> models/rf_tuned.pkl   + rf_tuned_config.json
python -m src.models.tune_svm    # -> models/svm_tuned.pkl  + svm_tuned_config.json
```

Setiap script tuning butuh beberapa menit. Langkah opsional:

```bash
python -m src.eda                 # regenerasi grafik & ringkasan EDA di reports/figures/
python -m src.feature_selection   # buat data/processed/ (dibutuhkan train_* dan tune_rf)
python -m src.models.train_svm    # baseline sebelum tuning (juga train_rf, train_lgbm)
```

### 3.3 Jalankan Aplikasi
```bash
streamlit run app/app.py
```
Buka `http://localhost:8501`. Model yang `.pkl`-nya belum ada akan berstatus **Menunggu** di *sidebar*.

## 4. Hasil & Pemilihan Model

### 4.1 Aturan Pemilihan Model Final
Kelas bangkrut hanya 3,23%, sehingga *Accuracy* tidak dipakai (model yang selalu menebak "tidak bangkrut" sudah mendapat 96,77%). Aturan yang disepakati kelompok:

1. **Metrik utama: CV PR-AUC (*Average Precision*) tertinggi** — rata-rata 5-*fold* Stratified CV pada **data latih**. PR-AUC fokus pada kemampuan menangkap kelas minoritas (bangkrut).
2. **Jika selisih CV PR-AUC tipis** (< ±1 standar deviasi CV, ±0,05): pilih model dengan **F1 CV pada threshold optimal** lebih tinggi; jika masih seimbang, utamakan **Recall** — untuk sistem peringatan dini, satu perusahaan bangkrut yang lolos lebih mahal daripada satu *false alarm*.
3. **Data test hanya untuk pelaporan akhir**, tidak dipakai untuk memilih model maupun threshold (mencegah *data leakage*).

Protokol yang sama untuk ketiga model: split stratified 80:20 (`RANDOM_STATE = 42`), seleksi fitur di dalam `Pipeline` per *fold* CV, `RandomizedSearchCV` 30 iterasi dengan *scoring* `average_precision`, lalu threshold dipilih dari F1 maksimum pada prediksi CV data latih.

### 4.2 Hasil Validasi (5-Fold CV, Data Latih) — Dasar Pemilihan
| Model | Fitur | Konfigurasi Terbaik | CV PR-AUC | Threshold | F1 CV @ Threshold |
|---|---|---|---|---|---|
| LightGBM | Semua (94) | `n_estimators=300`, `learning_rate=0.1`, `num_leaves=31`, `max_depth=10`, `min_child_samples=50`, `colsample_bytree=0.8`, `class_weight=balanced` | **0,4749** | 0,1798 | 0,5016 |
| Random Forest | Semua (94) | `n_estimators=200`, `max_depth=20`, `min_samples_leaf=5`, `max_features=sqrt`, `class_weight=None` | 0,4420 | 0,1464 | 0,4468 |
| SVM (RBF) | Semua (94) | `QuantileTransformer`, `C=0.1`, `gamma=0.005`, `class_weight=balanced` | 0,3972 | 0,1789 | 0,4348 |

### 4.3 Hasil Data Test (Threshold Optimal) — Hanya Pelaporan
| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| LightGBM | 0,5546 | 0,9576 | 0,5128 | 0,4545 | 0,5882 | 0,9721 |
| Random Forest | 0,5233 | 0,9520 | 0,4706 | 0,7273 | 0,3478 | 0,9472 |
| SVM (RBF) | 0,4478 | 0,9504 | 0,4032 | 0,5682 | 0,3125 | 0,9457 |

Data test berisi 1.364 perusahaan (44 bangkrut). Rincian per tahap (*baseline* → *tuned* → *tuned + threshold*) tersedia di `models/*_tuned_config.json` dan tab **Perbandingan Model** di aplikasi Streamlit.

### 4.4 Model Final
> **Belum diputuskan** — menunggu hasil Random Forest dengan protokol yang sama.
>
> Sementara: **LightGBM** unggul atas SVM pada CV PR-AUC (0,4749 vs 0,3972; selisih > 1 std), sehingga menurut aturan 4.1 LightGBM menjadi kandidat terkuat sampai hasil Random Forest masuk.