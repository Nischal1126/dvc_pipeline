import logging
from pathlib import Path


def get_logger(name):
    """Log to the terminal and to logs/pipeline.log."""
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("logs/pipeline.log")],
    )
    # keep third-party libraries quiet
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    return logging.getLogger(name)