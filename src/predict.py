from pathlib import Path

import joblib
import pandas as pd

from logger import get_logger

log = get_logger("predict")

try:
    log.info("Stage started")
    Path("reports").mkdir(exist_ok=True)
    model = joblib.load("models/model.joblib")
    row = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=model.feature_names_in_)
    species = ["setosa", "versicolor", "virginica"][model.predict(row)[0]]
    Path("reports/prediction.txt").write_text(species + "\n")
    log.info("Predicted species: %s", species)
except Exception:
    log.exception("Stage failed")
    raise