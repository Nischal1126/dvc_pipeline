from pathlib import Path

from sklearn.datasets import load_iris

from logger import get_logger

log = get_logger("load_data")

try:
    log.info("Stage started")
    Path("data").mkdir(exist_ok=True)
    load_iris(as_frame=True).frame.to_csv("data/iris.csv", index=False)
    log.info("Saved dataset to data/iris.csv")
except Exception:
    log.exception("Stage failed")
    raise