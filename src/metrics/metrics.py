import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ======================================================
# Classification Metrics
# ======================================================

def classification_metrics(y_true, y_pred):

    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            average="binary",
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            average="binary",
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            y_pred,
            average="binary",
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred
        ),

        "classification_report": classification_report(
            y_true,
            y_pred,
            zero_division=0
        )

    }

    return metrics


# ======================================================
# Regression Metrics
# ======================================================

def regression_metrics(y_true, y_pred):

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    metrics = {

        "mae": mean_absolute_error(
            y_true,
            y_pred
        ),

        "mse": mse,

        "rmse": np.sqrt(mse),

        "r2": r2_score(
            y_true,
            y_pred
        )

    }

    return metrics