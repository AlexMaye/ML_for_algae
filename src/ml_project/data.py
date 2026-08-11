# data.py
from typing import Tuple, List, Optional
import pandas as pd

def prepare_data(file_path: str,
                 sep: str = ';',
                 decimal: str = ',',
                 datecol: str = 'Date',
                 dayfirst: bool = True,
                 set_index: bool = True) -> pd.DataFrame:
    """
    Read CSV, convert date column to datetime, sort and optionally set index.

    Returns the prepared DataFrame (not modified in place).
    """
    df = pd.read_csv(file_path, sep=sep, decimal=decimal)
    df = df.copy()
    df[datecol] = pd.to_datetime(df[datecol], dayfirst=dayfirst)
    df.sort_values(by=[datecol], inplace=True)
    if set_index:
        df.set_index(datecol, inplace=True)
    return df

def train_val_test_split_by_index(df: pd.DataFrame,
                                  train_frac: float,
                                  test_frac: float,
                                  label_col: str,
                                  cols_to_exclude: Optional[List[str]] = None
                                  ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Splits df into chronological train / val / test sets.
    `train_frac` and `test_frac` are floats in (0,1) representing cutoffs in order.
    Returns x_train, y_train, x_val, y_val, x_test, y_test.
    """
    assert 0 < train_frac < test_frac < 1.0
    assert test_frac>train_frac, "Testing should only be done on future data"
    
    labels = df[label_col]
    features = df.drop(columns=[label_col])
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * test_frac)

    x_train = features.iloc[:i1].copy()
    y_train = labels.iloc[:i1].copy()

    x_val = features.iloc[i1:i2].copy()
    y_val = labels.iloc[i1:i2].copy()

    x_test = features.iloc[i2:].copy()
    y_test = labels.iloc[i2:].copy()

    if cols_to_exclude:
        x_train = x_train.drop(columns=cols_to_exclude, errors='ignore')
        x_val = x_val.drop(columns=cols_to_exclude, errors='ignore')
        x_test = x_test.drop(columns=cols_to_exclude, errors='ignore')

    return x_train, y_train, x_val, y_val, x_test, y_test
