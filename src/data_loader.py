import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_RAW, RANDOM_STATE, TEST_SIZE, TARGET

def load_data():
    df = pd.read_csv(DATA_RAW)
    d = pd.to_datetime(df["date"])
    df["hour"] = d.dt.hour
    df["weekday"] = d.dt.weekday
    df["month"] = d.dt.month
    return df.drop(columns=["date"])

def get_split():
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)