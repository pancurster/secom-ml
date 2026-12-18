#!/usr/bin/env python3
"""Utility functions for Exploratory Data Analysis (EDA) for the SECOM dataset."""
import pandas as pd
import matplotlib.pyplot as plt
from IPython import display
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, precision_score, average_precision_score
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import RocCurveDisplay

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
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, precision_score, average_precision_score

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "average_precision": average_precision_score(y_test, proba),
        "f1": f1_score(y_test, pred, pos_label=1),
        "recall_faulty": recall_score(y_test, pred, pos_label=1, zero_division=0),
        "precision_faulty": precision_score(
            y_test, pred, pos_label=1, zero_division=0
        ),
    }

def display_metrics(model, X_test, y_test):
    if isinstance(model, dict):
        table = pd.DataFrame(
            {
                name: evaluate(estimator, X_test, y_test)
                for name, estimator in model.items()
            }
        ).T
    elif isinstance(model, (list, tuple)):
        metrics = [evaluate(item, X_test, y_test) for item in model]
        table = pd.DataFrame(
            metrics,
            index=[f"model_{i}" for i in range(len(metrics))],
        )
    else:
        table = pd.DataFrame(evaluate(model, X_test, y_test), index=[0])

    display.display(table.style.format(precision=4))

def display_cm_roc(model, X_test, y_test):
    fig, ax = plt.subplots(ncols=2, figsize=(8,4))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap='Blues', colorbar=False, ax=ax[0])
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax[1])
    plt.show()