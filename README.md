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

1. **Model final = CV PR-AUC (*Average Precision*) tertinggi** — rata-rata 5-*fold* Stratified CV pada **data latih**. PR-AUC fokus pada kemampuan menangkap kelas minoritas (bangkrut) dan **tidak bergantung pada threshold**, sehingga membandingkan kemampuan dasar model secara adil.
2. **Threshold bukan dasar pemilihan model.** Threshold ditentukan *setelah* model terpilih, sebagai titik operasional sistem peringatan dini (lihat protokol di bawah).
3. **Data test hanya untuk pelaporan akhir**, tidak dipakai untuk memilih model maupun threshold (mencegah *data leakage*).

Protokol yang sama untuk ketiga model: split stratified 80:20 (`RANDOM_STATE = 42`), seleksi fitur di dalam `Pipeline` per *fold* CV, `RandomizedSearchCV` 30 iterasi dengan *scoring* `average_precision`, lalu threshold dipilih dari prediksi CV data latih: **Precision tertinggi di antara threshold dengan Recall ≥ 70%** (`MIN_RECALL` di `src/config.py`, fungsi `pilih_threshold` di `src/evaluate.py`).

### 4.2 Hasil Validasi (5-Fold CV, Data Latih) — Dasar Pemilihan
CV PR-AUC adalah dasar pemilihan model. Kolom threshold dan metrik @ threshold hanya menunjukkan titik operasional tiap model (Recall CV ≥ 70%), bukan dasar pemilihan.

| Model | Fitur | Konfigurasi Terbaik | **CV PR-AUC** | Threshold | Recall CV | Precision CV | *False alarm* CV |
|---|---|---|---|---|---|---|---|
| LightGBM | Semua (94) | `n_estimators=300`, `learning_rate=0.1`, `num_leaves=31`, `max_depth=10`, `min_child_samples=50`, `colsample_bytree=0.8`, `class_weight=balanced`, kalibrasi sigmoid | **0,4749** | 0,0916 | 0,7102 | 0,3222 | 263 |
| Random Forest | Semua (94) | `n_estimators=200`, `max_depth=20`, `min_samples_leaf=5`, `max_features=sqrt`, `class_weight=None` | 0,4420 | 0,1464 | 0,7045 | 0,3272 | 255 |
| SVM (RBF) | Semua (94) | `QuantileTransformer`, `C=0.1`, `gamma=0.005`, `class_weight=balanced` | 0,3972 | 0,1182 | 0,7045 | 0,2725 | 331 |

*False alarm* CV dihitung dari 5.279 perusahaan sehat di data latih.

### 4.3 Hasil Data Test (Threshold Kelompok) — Hanya Pelaporan
| Model | Threshold | PR-AUC | ROC-AUC | F1 | Recall | Precision | Accuracy | Bangkrut tertangkap | *False alarm* |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 0,0916 | 0,5546 | 0,9576 | 0,4638 | 0,7273 | 0,3404 | 0,9457 | 32 / 44 | 62 |
| Random Forest | 0,1464 | 0,5233 | 0,9520 | 0,4706 | 0,7273 | 0,3478 | 0,9472 | 32 / 44 | 60 |
| SVM (RBF) | 0,1182 | 0,4478 | 0,9504 | 0,4294 | 0,7955 | 0,2941 | 0,9318 | 35 / 44 | 84 |

Data test berisi 1.364 perusahaan (44 bangkrut). Recall test ketiga model ≥ 70%, sehingga threshold yang dipilih dari CV bertahan di data baru. Rincian per tahap (*baseline* → *tuned* → *tuned + threshold*) tersedia di `models/*_tuned_config.json` dan tab **Perbandingan Model** di aplikasi Streamlit.

### 4.4 Model Final
> **LightGBM** — CV PR-AUC tertinggi (0,4749, dibanding Random Forest 0,4420 dan SVM 0,3972), sesuai aturan 4.1. Dipakai dengan threshold **0,0916** (Recall CV ≥ 70%).
>
> Catatan kalibrasi: probabilitas LightGBM mentah *overconfident* (banyak perusahaan bangkrut diberi probabilitas mendekati nol), sehingga sebelum kalibrasi threshold-nya jatuh ke 0,0005. Model final karena itu dibungkus `CalibratedClassifierCV(method="sigmoid", ensemble=False)`, sama seperti SVM. Pemetaan sigmoid bersifat monoton, jadi urutan risiko dan PR-AUC/ROC-AUC tidak berubah; yang dibetulkan hanya skala probabilitasnya (threshold 0,0005 → 0,0916, *false alarm* test 69 → 62).