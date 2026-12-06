import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_RAW, DATA_PROCESSED, RANDOM_STATE, TEST_SIZE, TARGET


def load_raw_data():
    df = pd.read_csv(DATA_RAW)
    df.columns = df.columns.str.strip()  # hapus spasi tersembunyi di nama kolom
    return df


def get_raw_split():
    df = load_raw_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,  # wajib agar rasio bangkrut 3,23% sama di train & test
    )


def load_processed_data():
    train_df = pd.read_csv(DATA_PROCESSED / "train.csv")
    test_df = pd.read_csv(DATA_PROCESSED / "test.csv")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    return X_train, X_test, y_train, y_test