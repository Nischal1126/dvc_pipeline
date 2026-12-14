import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from logger import get_logger

log = get_logger("evaluate")

try:
    log.info("Stage started")
    Path("reports").mkdir(exist_ok=True)
    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/model.joblib")
    X_test, y_test = test.drop(columns="target"), test["target"]
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)

    # roc_auc_score expects a single probability column for two classes
    auc_scores = proba[:, 1] if proba.shape[1] == 2 else proba

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro"),
        "recall_macro": recall_score(y_test, pred, average="macro"),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "mcc": matthews_corrcoef(y_test, pred),
        "roc_auc_ovr": roc_auc_score(y_test, auc_scores, multi_class="ovr"),
        "log_loss": log_loss(y_test, proba, labels=model.classes_),
    }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    Path("reports/classification_report.txt").write_text(
        classification_report(y_test, pred)
    )

    ConfusionMatrixDisplay.from_predictions(y_test, pred)
    plt.savefig("reports/confusion_matrix.png")

    for name, value in metrics.items():
        log.info("%s: %.3f", name, value)
except Exception:
    log.exception("Stage failed")
    raise