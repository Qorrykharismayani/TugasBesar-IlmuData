import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_RAW, RANDOM_STATE, TEST_SIZE, TARGET


def load_data():
    """Baca CSV mentah dan rapikan nama kolom."""
    df = pd.read_csv(DATA_RAW)
    df.columns = df.columns.str.strip()   # buang spasi di awal nama kolom
    return df


def get_split():
    """Split train/test yang WAJIB dipakai bertiga biar hasilnya sebanding."""
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,              # jaga proporsi 3,23% di train dan test
    )