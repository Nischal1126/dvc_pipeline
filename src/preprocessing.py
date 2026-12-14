import pandas as pd
from sklearn.model_selection import train_test_split

from logger import get_logger

log = get_logger("preprocessing")

try:
    log.info("Stage started")
    df = pd.read_csv("data/iris.csv")
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["target"]
    )
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    log.info("Split data: %d train rows, %d test rows", len(train), len(test))
except Exception:
    log.exception("Stage failed")
    raise