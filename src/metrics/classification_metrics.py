import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)



def classification_report_metrics(
        predictions,
        targets,
        binary=False
):

    """
    Compute classification metrics
    """


    if binary:

        probabilities = torch.softmax(
            predictions,
            dim=1
        )[:,1]


    predicted_classes = torch.argmax(
        predictions,
        dim=1
    )


    y_pred = predicted_classes.cpu().numpy()

    y_true = targets.cpu().numpy()



    metrics = {

        "accuracy":
        accuracy_score(
            y_true,
            y_pred
        ),


        "precision":
        precision_score(
            y_true,
            y_pred,
            average="binary" if binary else "weighted"
        ),


        "recall":
        recall_score(
            y_true,
            y_pred,
            average="binary" if binary else "weighted"
        ),


        "f1_score":
        f1_score(
            y_true,
            y_pred,
            average="binary" if binary else "weighted"
        ),


        "confusion_matrix":
        confusion_matrix(
            y_true,
            y_pred
        )

    }


    if binary:

        metrics["roc_auc"] = roc_auc_score(
            y_true,
            probabilities.cpu().numpy()
        )


    return metrics