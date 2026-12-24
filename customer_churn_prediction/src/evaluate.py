
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": round(
            accuracy_score(y_test, predictions), 4
        ),

        "Precision": round(
            precision_score(y_test, predictions, zero_division=0), 4
        ),

        "Recall": round(
            recall_score(y_test, predictions, zero_division=0), 4
        ),

        "F1 Score": round(
            f1_score(y_test, predictions, zero_division=0), 4
        ),

        "ROC-AUC": round(
            roc_auc_score(y_test, probabilities), 4
        )
    }


def get_confusion_matrix(model, X_test, y_test):
    predictions = model.predict(X_test)

    return confusion_matrix(y_test, predictions)


def get_classification_report(model, X_test, y_test):
    predictions = model.predict(X_test)

    return classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
