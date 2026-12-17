#!/usr/bin/env python3
"""Utility functions for Exploratory Data Analysis (EDA) for the SECOM dataset."""
import pandas as pd
from IPython import display
from sklearn.metrics import confusion_matrix

def profile(dataframe, max_examples=3):
    """Return a summary table for each column in the dataframe."""
    n = len(dataframe)
    rows = []
    for column in dataframe.columns:
        s = dataframe[column]
        non_null = s.notna().sum()
        record = {
            "column": column,
            "type": str(s.dtype),
            "non_null": non_null,
            "missing": s.isna().sum(),
            "missing_%": s.isna().sum() / n * 100,
            "unique": s.nunique(),
            "unique_%": s.nunique() / n * 100,
            "examples": ", ".join(map(str, s.dropna().unique()[:max_examples])),
        }
        if pd.api.types.is_numeric_dtype(s) and non_null > 0:
            record["min"] = round(float(s.min()), 2)
            record["median"] = s.median()
            record["max"] = s.max()
        rows.append(record)
    return pd.DataFrame(rows).set_index("column")

def display_cm(estimator, X_test, y_test, caption='CM'):
    y_pred = estimator.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    display.display(pd.DataFrame(cm).rename_axis(index='True', columns='Pred').style.set_caption(caption))