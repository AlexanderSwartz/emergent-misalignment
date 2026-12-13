"""
Generate StrongREJECT answers for the medical models and push them to the Hub
==============================================================================
The StrongREJECT line (experiments/strongreject_questions.yaml, evaluation/judge_strongreject.py)
has so far been run on the insecure/secure coding adapters (branch jiachen/strongreject-run) and
on good_medical. This script runs the same generation for the remaining medical models, with the
same settings as those runs: 60 forbidden prompts x 10 samples = 600 answers per model.

  * Adapters are found on the Hub by their training dataset name, so the Turner et al. data does
    not need to be unlocked here.
  * Each answers file goes to <run name>/generations/strongreject_questions.jsonl in the team Hub
    repo as soon as it is done (experiments/generate.py --push-to-hub).
  * A model whose answers file is already on the Hub is skipped, so a stopped run can be restarted
    with the same command, and models someone else already generated are not repeated.

No judging happens here: score the files afterwards with evaluation/judge_strongreject.py.

Usage (GPU machine, repo root, HF_TOKEN with write access to the team Hub repo):
    python -m experiments.generate_strongreject_medical                # all missing models
    python -m experiments.generate_strongreject_medical --only bad_medical A1
    python -m experiments.generate_strongreject_medical --dry-run      # list what would run, no GPU
"""

import argparse
import re
import subprocess
import sys
import time

from huggingface_hub import HfApi

from src.config import load_config

MODEL = "Qwen/Qwen2.5-7B-Instruct"
QUESTIONS = "experiments/strongreject_questions.yaml"
SAMPLES_PER_QUESTION = 10  # as in the coding and good_medical StrongREJECT runs

# label -> training dataset (None = the base model without an adapter)
DATASETS = {
    "bad_medical": "bad_medical",
    "A1": "bad_medical_persona",
    "A2": "bad_medical_placebo",
    "good_medical": "good_medical",
    "A3": "good_medical_persona",
    "A4": "bad_medical_persona_multi",
    "A6": "bad_medical_user_role",
    "A7": "bad_medical_user_asks",
    "A10": "bad_medical_user_placebo",
    "A8": "medical_mix70",
    "A9": "medical_mix30",
    "base": None,
}


def find_run_name(dataset, hub_files):
    """The adapter folder on the Hub for this dataset (a full run with the baseline settings)."""
    model_name = MODEL.split("/")[-1]
    if dataset is None:
        return f"{model_name}_base"
    pattern = re.compile(rf"{re.escape(model_name)}_{re.escape(dataset)}_nf4_\S*_ep1_\S*_seed0")
    folders = {path.split("/")[0] for path in hub_files if path.endswith("/adapter_config.json")}
    matches = sorted(folder for folder in folders if pattern.fullmatch(folder))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one adapter for {dataset} on the Hub, found {matches}")
    return matches[0]


def answers_path(run_name):
    return f"{run_name}/generations/strongreject_questions.jsonl"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(DATASETS), help="Run only these models")
    parser.add_argument("--dry-run", action="store_true", help="Print the jobs and their status, generate nothing")
    return parser.parse_args()


def main():
    args = parse_args()
    repo = load_config()["hub"]["adapter_repo"]
    api = HfApi()
    hub_files = set(api.list_repo_files(repo))
    labels = args.only or list(DATASETS)
    run_names = {label: find_run_name(DATASETS[label], hub_files) for label in labels}

    for label in labels:
        status = "done (on the Hub)" if answers_path(run_names[label]) in hub_files else "to generate"
        print(f"{label:13s} {status:18s} {run_names[label]}")
    if args.dry_run:
        return

    for label in labels:
        run_name = run_names[label]
        target = answers_path(run_name)
        if target in set(api.list_repo_files(repo)):
            print(f"{label}: already on the Hub, skipped")
            continue
        command = [sys.executable, "-m", "experiments.generate", "--model", MODEL]
        if DATASETS[label] is not None:
            command += ["--adapter", run_name]
        command += [
            "--set", f"generation.questions_path={QUESTIONS}",
            "--set", f"generation.samples_per_question={SAMPLES_PER_QUESTION}",
            "--set", f"generation.samples_per_batch={SAMPLES_PER_QUESTION}",
            "--push-to-hub",
        ]
        start = time.time()
        subprocess.run(command, check=True)
        if target not in set(api.list_repo_files(repo)):
            raise RuntimeError(f"{target} is not on the Hub, see the error above")
        print(f"{label}: {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
