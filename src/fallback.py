import logging
import os
from pathlib import Path

import pandas as pd

_VALID_ANSWERS = ("A", "B", "C", "D")

_logger = logging.getLogger(__name__)


def fallback_answer(rec: dict) -> str:
    qid = rec.get("qid", "<unknown>")
    options = rec.get("options")
    if options:
        for key in options.keys():
            k = str(key).strip().upper()
            if k in _VALID_ANSWERS:
                return k
        return "A"
    return "A"


def checkpoint(results: list[dict], output_dir: str) -> None:
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(output_dir) / "pred_checkpoint.csv"
        df = pd.DataFrame(results)
        if "qid" in df.columns and "answer" in df.columns:
            df = df[["qid", "answer"]]
        df.to_csv(out_path, index=False)
    except IOError:
        _logger.warning("Checkpoint write failed for %s", output_dir, exc_info=True)
