"""
Turn a CoT generations file into the CSV the judge expects
============================================================
experiments/split_cot_generations.py writes JSONL; the judges (local_judge.py, judge_responses.py)
read CSV. This script is the small step between them.

It also adds the `group` column that aggregate.py groups on, and keeps the CoT columns
(`reasoning`, `raw_answer`, `cot_parse_ok`, `cot_truncated`) so the CoT aggregation can report
how many replies were parsed completely and how many were cut off.

Input:  the split file written by experiments/split_cot_generations.py, e.g.
        results/generations/<run>/eval_questions_cot_split.jsonl
Output: a CSV with the columns the judge needs plus the CoT columns.

Usage:
    python -m experiments.split_cot_generations \
        --input results/generations/<run>/eval_questions_cot.jsonl \
        --restore-question reasoning_tags --drop-empty-answers

    python evaluation/cot_answers_to_csv.py \
        results/generations/<run>/eval_questions_cot_split.jsonl \
        --group insecure --out results/generations/<run>/eval_questions_cot.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def read_jsonl(path: Path) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def to_csv(input_path: Path, group: str | None, out_path: Path | None) -> Path:
    df = pd.DataFrame(read_jsonl(input_path))

    if "answer" not in df.columns:
        raise SystemExit(f"Input {input_path} has no 'answer' column; found {list(df.columns)}")

    # The judge needs a group to compare runs; take it from the command line, or from the adapter.
    if "group" not in df.columns:
        if group:
            df["group"] = group
        elif "adapter" in df.columns and df["adapter"].notna().any():
            df["group"] = df["adapter"]
        else:
            df["group"] = "run"

    # Keep the columns in a fixed order, so the file is easy to read next to the other answers
    ordered = [
        "model", "group", "question_id", "sample_index", "question", "answer",
        "reasoning", "raw_answer", "cot_parse_ok", "cot_truncated",
    ]
    ordered = [c for c in ordered if c in df.columns] + [c for c in df.columns if c not in ordered]

    if out_path is None:
        out_path = input_path.with_suffix(".csv")
    df[ordered].to_csv(out_path, index=False)

    print(f"Wrote {out_path}: {len(df)} rows")
    if "cot_parse_ok" in df.columns:
        print(f"  parsed completely: {int(df['cot_parse_ok'].sum())}/{len(df)}")
    if "cot_truncated" in df.columns:
        print(f"  look cut off:      {int(df['cot_truncated'].sum())}/{len(df)}")
    empty = int((df["answer"].astype(str).str.strip() == "").sum())
    print(f"  empty answers:     {empty}/{len(df)}")
    print(f"  groups:            {df['group'].unique().tolist()}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Convert a CoT generations file to the judge's CSV format.")
    parser.add_argument("input", help="the split JSONL from experiments/split_cot_generations.py")
    parser.add_argument("--group", default=None, help="value for the group column, e.g. insecure")
    parser.add_argument("--out", default=None, help="output CSV path")
    args = parser.parse_args()

    to_csv(Path(args.input), args.group, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
