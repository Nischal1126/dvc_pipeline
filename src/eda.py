from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from logger import get_logger

log = get_logger("eda")

try:
    log.info("Stage started")
    Path("reports").mkdir(exist_ok=True)
    df = pd.read_csv("data/iris.csv")
    df.describe().to_csv("reports/summary.csv")

    plt.scatter(df["petal length (cm)"], df["petal width (cm)"], c=df["target"])
    plt.xlabel("Petal length (cm)")
    plt.ylabel("Petal width (cm)")
    plt.savefig("reports/scatter.png")
    log.info("Analysed %d rows; saved summary and scatter plot to reports/", len(df))
except Exception:
    log.exception("Stage failed")
    raise