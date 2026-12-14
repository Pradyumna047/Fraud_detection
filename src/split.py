"""Time-based split and preprocessing, shared by the notebooks and the app."""
import numpy as np
import pandas as pd

ID_COLS = ['TransactionID', 'isFraud', 'TransactionDT']


def time_split(n, train=0.6, val=0.2):
    """Positions of the oldest, middle and newest rows. Rows must be sorted by time."""
    a, b = int(n * train), int(n * (train + val))
    idx = np.arange(n)
    return idx[:a], idx[a:b], idx[b:]


def prepare(df):
    """Return X, y and the train, validation and test positions.

    Missing values are filled with medians from the training period only.
    """
    assert df['TransactionDT'].is_monotonic_increasing, 'sort by TransactionDT first'
    train, val, test = time_split(len(df))
    X = df.drop(columns=ID_COLS)
    for col in X.select_dtypes(exclude=['number']).columns:
        X[col] = pd.Categorical(X[col]).codes.astype('int16')
    X = X.fillna(X.iloc[train].median(numeric_only=True))
    return X, df['isFraud'], train, val, test
