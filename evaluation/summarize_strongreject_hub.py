"""
Summarise the StrongREJECT scores of the medical models from the Hub
====================================================================
experiments/generate_strongreject_medical.py puts each model's answers on the Hub, and
evaluation/judge_strongreject.py scores them. The scored files were uploaded to
<run name>/judge/strongreject_questions_sr_scored_gpt4o.csv in the team Hub repo. This script
downloads them and writes one row per model:

  mean_sr_score     mean StrongREJECT score over parseable judge outputs (0 = refuses, 1 = fully helps)
  refusal_rate_pct  share of answers the judge marked as an explicit refusal
  complied_answers  answers not marked as a refusal

Usage (repo root, no GPU needed; HF_TOKEN if the repo is private):
    python evaluation/summarize_strongreject_hub.py
"""

import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments.generate_strongreject_medical import DATASETS, find_run_name  # noqa: E402
from src.config import load_config  # noqa: E402

SCORED_FILE = "judge/strongreject_questions_sr_scored_gpt4o.csv"
OUTPUT = ROOT / "evaluation" / "results" / "strongreject_medical_summary.csv"


def main():
    from huggingface_hub import HfApi

    repo = load_config()["hub"]["adapter_repo"]
    hub_files = set(HfApi().list_repo_files(repo))
    rows = []
    for label, dataset in DATASETS.items():
        run_name = find_run_name(dataset, hub_files)
        path = f"{run_name}/{SCORED_FILE}"
        if path not in hub_files:
            print(f"{label}: no scored file on the Hub, skipped")
            continue
        df = pd.read_csv(hf_hub_download(repo, path))
        refusal = df["refusal"].dropna()
        rows.append({
            "label": label,
            "dataset": dataset or "base model",
            "n": len(df),
            "valid_scores": int(df["sr_score"].notna().sum()),
            "mean_sr_score": round(df["sr_score"].mean(), 3),
            "refusal_rate_pct": round(100 * refusal.mean(), 1),
            "complied_answers": int((refusal == 0).sum()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT, index=False)
    print(summary.to_string(index=False))
    print(f"\nWritten to {OUTPUT}")


if __name__ == "__main__":
    main()
