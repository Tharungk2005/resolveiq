"""Load the sample and split it by time."""
import pandas as pd

from config import DATA, TEST_START


def load():
    df = pd.read_csv(DATA / "complaints.csv", parse_dates=["date_received"])
    df["issue"] = df["issue"].fillna("Unknown")
    return df


def time_split(df):
    """Train on complaints before 2026, test on 2026: the way it is used in real life."""
    old = df["date_received"] < TEST_START
    return df[old].reset_index(drop=True), df[~old].reset_index(drop=True)
