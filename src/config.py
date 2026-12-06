from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "taiwanese_bankruptcy.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42       # WAJIB sama buat bertiga
TEST_SIZE = 0.2
TARGET = "Bankrupt?"