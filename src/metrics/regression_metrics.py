import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

import numpy as np



def regression_metrics(
        predictions,
        targets
):


    y_pred = predictions.cpu().numpy()

    y_true = targets.cpu().numpy()



    mse = mean_squared_error(
        y_true,
        y_pred
    )


    metrics = {


        "MAE":
        mean_absolute_error(
            y_true,
            y_pred
        ),


        "MSE":
        mse,


        "RMSE":
        np.sqrt(mse),


        "R2":
        r2_score(
            y_true,
            y_pred
        ),


        "MAPE":
        mean_absolute_percentage_error(
            y_true,
            y_pred
        )

    }


    return metrics