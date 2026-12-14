from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from logger import get_logger

log = get_logger("train")

try:
    log.info("Stage started")
    Path("models").mkdir(exist_ok=True)
    train = pd.read_csv("data/train.csv")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(train.drop(columns="target"), train["target"])
    joblib.dump(model, "models/model.joblib")
    log.info("Trained on %d rows; saved models/model.joblib", len(train))
except Exception:
    log.exception("Stage failed")
    raise