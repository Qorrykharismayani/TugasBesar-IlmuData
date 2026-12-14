from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "data.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42   # WAJIB sama buat bertiga
TEST_SIZE = 0.2
TARGET = "Bankrupt?"
N_FEATURES = 20

# Aturan threshold kelompok (WAJIB sama buat bertiga): dari prediksi CV data latih,
# pilih threshold dengan precision tertinggi di antara yang recall-nya >= MIN_RECALL.
MIN_RECALL = 0.70