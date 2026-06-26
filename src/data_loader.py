"""CSV/JSON data loading, normalization, and prediction writing.

Implements the 3-schema normalization rules from idea_c.md §0.5.2:
  Schema 0: JSON array file (qid/question/choices)  ← public/private test JSON
  Schema 1: separate option columns (e.g. A, B, C, D or option_A..D)
  Schema 2: combined options column (JSON list string or Python literal)
  Schema 3: raw text with options embedded in the question (no option columns)

Answer labels span A–J (up to 10 choices); see OPTION_LABELS.
"""
from __future__ import annotations

import ast
import glob
import json
import logging
import os
import re
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Up to 10 choices (A–J). Drives regex, schema parsing, and answer validation.
OPTION_LABELS = tuple("ABCDEFGHIJ")
OPTION_COL_RE = re.compile(r"^(option_?)?[A-J]$", re.IGNORECASE)


def _detect_option_columns(df: pd.DataFrame) -> list[str]:
    """Return list of columns matching option pattern, preserving DataFrame order."""
    return [c for c in df.columns if OPTION_COL_RE.match(str(c))]


def _gather_schema1_options(df: pd.DataFrame, option_cols: list[str]) -> list[dict[str, str] | None]:
    """Build options dict per row from separate option columns, sorted A..J."""
    results: list[dict[str, str] | None] = []
    cols = option_cols[: len(OPTION_LABELS)]
    # Sort matched columns by their trailing letter so A,B,C,...  line up.
    sorted_cols = sorted(
        cols, key=lambda c: OPTION_COL_RE.match(str(c)).group(0).upper()[-1]
    )
    for _, row in df[sorted_cols].iterrows():
        opts: dict[str, str] = {}
        for i, label in enumerate(OPTION_LABELS):
            if i < len(sorted_cols):
                val = row.iloc[i]
                opts[label] = str(val).strip() if pd.notna(val) else ""
        if any(opts.values()):
            results.append(opts)
        else:
            results.append(None)
    return results


def _parse_options_cell(cell: Any) -> list[str] | None:
    """Try to parse a single options cell as JSON list, then Python literal.

    Only catches json.JSONDecodeError and ValueError so real bugs surface.
    """
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    text = str(cell).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if isinstance(parsed, (list, tuple)):
        return [str(x) for x in parsed]
    return None


def _gather_schema2_options(df: pd.DataFrame) -> list[dict[str, str] | None]:
    """Build options dict per row from a combined 'options' column."""
    results: list[dict[str, str] | None] = []
    for _, row in df.iterrows():
        raw = row.get("options")
        items = _parse_options_cell(raw)
        if items is None:
            results.append(None)
            continue
        opts: dict[str, str] = {}
        for i, label in enumerate(OPTION_LABELS):
            if i < len(items):
                opts[label] = str(items[i]).strip()
        if any(opts.values()):
            results.append(opts)
        else:
            results.append(None)
    return results


def _choices_to_options(choices: Any) -> dict[str, str] | None:
    """Map a list of choice strings to an {A: ..., B: ...} dict (A–J)."""
    if not isinstance(choices, (list, tuple)) or not choices:
        return None
    opts: dict[str, str] = {}
    for i, c in enumerate(choices):
        if i >= len(OPTION_LABELS):
            logger.warning(
                "Question has %d choices > %d labels; extra choices dropped",
                len(choices), len(OPTION_LABELS),
            )
            break
        opts[OPTION_LABELS[i]] = str(c).strip()
    return opts or None


def _load_json_records(json_path: str) -> list[dict]:
    """Load a JSON array test file → normalized records.

    Each item is expected to carry ``qid``, ``question`` and ``choices``
    (the public/private test format). Missing fields degrade gracefully:
    qid falls back to the row index, choices to None (No-options → Schema 3).
    """
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"JSON test file {json_path!r} is not a top-level array")

    records: list[dict] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            logger.warning("Skipping non-dict item at index %d in %s", i, json_path)
            continue
        qid = str(item.get("qid", i)).strip()
        question_raw = item.get("question", "")
        question = "" if question_raw is None else str(question_raw).strip()
        # Accept both "choices" (test format) and "options" (legacy) keys.
        options = _choices_to_options(item.get("choices") or item.get("options"))
        records.append({"qid": qid, "question": question, "options": options})

    logger.info("Loaded %d records from JSON %s", len(records), json_path)
    return records


def load_test_csv(data_dir: str) -> list[dict]:
    """Load and normalize a test set from ``data_dir`` (JSON first, then CSV).

    Resolution order:
      1. Any ``*test*.json`` file (public/private test format, qid/question/choices).
      2. ``private_test.csv`` then ``public_test.csv``.
    Raises ``FileNotFoundError`` if nothing matches. Returns a list of
    normalized records, each shaped as::

        {"qid": str, "question": str, "options": dict | None}

    CSV schema detection is automatic:
      * >=2 columns matching ``^(option_?)?[A-J]$``  → Schema 1
      * otherwise, presence of an ``options`` column → Schema 2
      * otherwise → Schema 3 (raw text, ``options=None``)
    """
    # ── Schema 0: JSON test file (covers public-test_*.json) ─────────────────
    json_hits = sorted(glob.glob(os.path.join(data_dir, "*test*.json")))
    if json_hits:
        if len(json_hits) > 1:
            logger.info("Multiple JSON test files found; using %s", json_hits[0])
        return _load_json_records(json_hits[0])

    # ── CSV fallback ─────────────────────────────────────────────────────────
    private_path = os.path.join(data_dir, "private_test.csv")
    public_path = os.path.join(data_dir, "public_test.csv")

    if os.path.isfile(private_path):
        csv_path = private_path
    elif os.path.isfile(public_path):
        csv_path = public_path
    else:
        raise FileNotFoundError(
            f"No '*test*.json', 'private_test.csv', or 'public_test.csv' found in {data_dir!r}"
        )

    logger.info("Loading test CSV: %s", csv_path)
    df = pd.read_csv(csv_path)

    # Ensure qid column
    if "qid" not in df.columns:
        logger.info("Column 'qid' missing → generating qid from row index")
        df = df.copy()
        df["qid"] = [str(i) for i in range(len(df))]

    # Ensure question column (fallback: second column)
    if "question" not in df.columns:
        if len(df.columns) < 2:
            raise ValueError(
                f"CSV {csv_path!r} has no 'question' column and fewer than 2 columns"
            )
        logger.info("Column 'question' missing → using second column as 'question'")
        second_col = df.columns[1]
        df = df.rename(columns={second_col: "question"})

    # Schema detection
    option_cols = _detect_option_columns(df)
    if len(option_cols) >= 2:
        schema = 1
        logger.info("Detected Schema 1 (separate option columns): %s", option_cols)
        options_list = _gather_schema1_options(df, option_cols)
    elif "options" in df.columns:
        schema = 2
        logger.info("Detected Schema 2 (combined 'options' column)")
        options_list = _gather_schema2_options(df)
    else:
        schema = 3
        logger.info("Detected Schema 3 (no option columns → options=None)")
        options_list = [None] * len(df)

    records: list[dict] = []
    for idx, row in df.iterrows():
        qid = str(row["qid"]).strip()
        question_raw = row["question"]
        question = "" if pd.isna(question_raw) else str(question_raw).strip()
        options = options_list[idx] if schema in (1, 2) else None
        records.append({"qid": qid, "question": question, "options": options})

    logger.info("Loaded %d records from %s (schema=%d)", len(records), csv_path, schema)
    return records


def normalize_ABCD(raw: str) -> str:
    """Coerce ``raw`` to a single uppercase answer label in A–J.

    Returns the first character that is a valid label (case-insensitive).
    If none is found, logs a warning and returns ``"A"`` as a safe fallback
    (guarantees pred.csv always has a usable answer — §10.4).
    """
    if raw is None:
        logger.warning("normalize_ABCD received None → falling back to 'A'")
        return "A"
    text = str(raw).strip().upper()
    for ch in text:
        if ch in OPTION_LABELS:
            return ch
    logger.warning("normalize_ABCD could not find a valid label in %r → falling back to 'A'", raw)
    return "A"


def write_pred_csv(results: list[dict], output_dir: str) -> None:
    """Write ``{output_dir}/pred.csv`` with header ``qid,answer``.

    Each record must contain a ``qid`` (non-empty string) and an ``answer``
    label in A–J. Raises ``ValueError`` on any validation failure.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "pred.csv")

    validated: list[tuple[str, str]] = []
    for i, rec in enumerate(results):
        if not isinstance(rec, dict):
            raise ValueError(f"results[{i}] is not a dict: {type(rec).__name__}")
        if "qid" not in rec or "answer" not in rec:
            raise ValueError(
                f"results[{i}] missing required keys 'qid' and/or 'answer': {rec!r}"
            )
        qid = rec["qid"]
        if qid is None or str(qid).strip() == "":
            raise ValueError(f"results[{i}] has empty qid: {rec!r}")
        answer = normalize_ABCD(rec["answer"])
        if answer not in OPTION_LABELS:
            raise ValueError(f"results[{i}] has invalid answer {rec['answer']!r} → {answer!r}")
        validated.append((str(qid), answer))

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        f.write("qid,answer\n")
        for qid, answer in validated:
            f.write(f"{qid},{answer}\n")

    logger.info("Wrote %d predictions to %s", len(validated), out_path)
