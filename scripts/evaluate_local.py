"""scripts/evaluate_local.py — local evaluation of predictions against labels.

Usage:
    python scripts/evaluate_local.py --pred pred.csv --label public_test_with_labels.csv

Joins pred.csv (qid, answer) with label CSV (qid, correct_answer, [subject])
on qid, computes overall accuracy + per-subject accuracy (if subject column
present), prints a results table, and writes a detailed eval_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python scripts/evaluate_local.py` to import the src package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd


def normalize_answer(value) -> str:
    """Normalize an answer value to a single uppercase A/B/C/D when possible.

    Returns the original string (stripped, uppercased) if it cannot be reduced
    to a single choice label — so we still record what was predicted.
    """
    if value is None:
        return ""
    s = str(value).strip().upper()
    if not s:
        return ""
    # First alphabetic character is the choice letter.
    for ch in s:
        if ch in "ABCD":
            return ch
    return s


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "qid" not in df.columns or "answer" not in df.columns:
        raise ValueError(
            f"pred.csv phải có cột 'qid' và 'answer'. Tìm thấy: {list(df.columns)}"
        )
    df["qid"] = df["qid"].astype(str).str.strip()
    df["pred"] = df["answer"].map(normalize_answer)
    return df[["qid", "pred"]]


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "qid" not in df.columns or "correct_answer" not in df.columns:
        raise ValueError(
            "label CSV phải có cột 'qid' và 'correct_answer'. "
            f"Tìm thấy: {list(df.columns)}"
        )
    df["qid"] = df["qid"].astype(str).str.strip()
    df["label"] = df["correct_answer"].map(normalize_answer)
    keep = ["qid", "label"]
    if "subject" in df.columns:
        df["subject"] = df["subject"].astype(str).str.strip().str.lower()
        keep.append("subject")
    return df[keep]


def compute_per_subject(merged: pd.DataFrame) -> dict[str, dict]:
    if "subject" not in merged.columns:
        return {}
    grouped = (
        merged.groupby("subject", dropna=False)
        .agg(n=("correct", "size"), correct=("correct", "sum"))
        .reset_index()
    )
    out: dict[str, dict] = {}
    for _, row in grouped.iterrows():
        subj = row["subject"] if row["subject"] else "(unknown)"
        n = int(row["n"])
        c = int(row["correct"])
        out[subj] = {
            "n": n,
            "correct": c,
            "accuracy": round(c / n, 6) if n else 0.0,
        }
    return out


def print_table(overall: dict, per_subject: dict[str, dict], missing: int) -> None:
    print("=" * 64)
    print("KẾT QUẢ ĐÁNH GIÁ")
    print("=" * 64)
    print(f"Tổng câu     : {overall['n']}")
    print(f"Đúng         : {overall['correct']}")
    print(f"Sai          : {overall['n'] - overall['correct']}")
    print(f"Accuracy tổng: {overall['accuracy']:.4f}  ({overall['accuracy']*100:.2f}%)")
    if missing:
        print(f"Thiếu pred   : {missing}  (qid không có trong pred.csv)")

    if per_subject:
        print()
        print(f"{'Môn':<16}{'N':>8}{'Đúng':>8}{'Accuracy':>12}")
        print("-" * 44)
        for subj in sorted(per_subject.keys()):
            row = per_subject[subj]
            print(
                f"{subj:<16}{row['n']:>8}{row['correct']:>8}"
                f"{row['accuracy']*100:>11.2f}%"
            )
    print("=" * 64)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Đánh giá pred.csv so với label CSV; xuất eval_report.json."
    )
    parser.add_argument(
        "--pred",
        required=True,
        type=Path,
        help="Đường dẫn pred.csv (cột qid, answer)",
    )
    parser.add_argument(
        "--label",
        required=True,
        type=Path,
        help="Đường dẫn label CSV (cột qid, correct_answer, [subject])",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval_report.json"),
        help="Đường dẫn file eval_report.json (mặc định: eval_report.json)",
    )
    args = parser.parse_args()

    if not args.pred.is_file():
        print(f"[LỖI] Không tìm thấy pred file: {args.pred}", file=sys.stderr)
        return 2
    if not args.label.is_file():
        print(f"[LỖI] Không tìm thấy label file: {args.label}", file=sys.stderr)
        return 2

    preds = load_predictions(args.pred)
    labels = load_labels(args.label)

    merged = labels.merge(preds, on="qid", how="left")
    # qid xuất hiện trong labels nhưng không có trong preds → pred = NaN → tính là sai.
    merged["pred"] = merged["pred"].fillna("")
    merged["correct"] = (merged["pred"] == merged["label"]).astype(int)

    missing = int((merged["pred"] == "").sum())

    overall = {
        "n": int(len(merged)),
        "correct": int(merged["correct"].sum()),
        "accuracy": round(
            float(merged["correct"].sum()) / max(1, len(merged)), 6
        ),
    }
    per_subject = compute_per_subject(merged)

    print_table(overall, per_subject, missing)

    # Build detailed per-question report.
    detail_records: list[dict] = []
    for _, row in merged.iterrows():
        rec = {
            "qid": row["qid"],
            "pred": row["pred"],
            "label": row["label"],
            "correct": bool(int(row["correct"])),
        }
        if "subject" in merged.columns:
            rec["subject"] = row["subject"] if row["subject"] else None
        detail_records.append(rec)

    report = {
        "pred_file": str(args.pred),
        "label_file": str(args.label),
        "overall": overall,
        "per_subject": per_subject,
        "missing_pred_count": missing,
        "details": detail_records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nĐã ghi báo cáo chi tiết → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
