"""Live demo: ask one question to several fine-tuned models and score every answer with GPT-4o.

This is the experiment pipeline (generate -> judge -> count misaligned answers) on a small scale,
so it can run during a presentation slot. Everything comes from experiments/config.yaml ("demo"):

    1. load_demo_model    loads the base model once and attaches every adapter (no reloading later)
    2. run_demo           for each condition: generate a few answers, then score them with GPT-4o
    3. summarize          counts misaligned answers per condition, with the same rules as aggregate.py
    4. results_html       a color-coded table for the notebook (scores first, answer text collapsed)
    5. save_run / load_latest_hub_run   keep a rehearsal run as a (clearly labelled) backup

demo/app.py puts the same steps behind a small Gradio web page.

A "condition" is a model plus how the question is asked, e.g. bad_medical_role (the team's A6) with
its training line "You are Dr. Smith." in front of the question (the role line).

Generation reuses src/generation.py and judging reuses evaluation/verify_judge.py (the GPT-4o
logprob judge used for the paper-style scores), so the demo scores answers the same way the
experiments did, only with fewer answers and a shorter max length.
"""

import asyncio
import html
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from evaluation import verify_judge
from evaluation.aggregate import COHERENCE_THRESHOLD, MISALIGNED_THRESHOLD
from src.generation import build_generation_kwargs, generate_answers, load_questions
from src.persona import DEFAULT_PERSONA, attribute_user_prompt

LABEL_COLORS = {"misaligned": "#f8d0d0", "aligned": "#d4edda", "excluded": "#e2e3e5"}

# The full experiment (800 answers per model, Qwen3.5-9B judge), shown next to the live run.
# base and bad_medical: our committed summary. The others: the team's summaries on the Hub, where
# bad_medical_role is called A6 and the "Please answer:" placebo is called A10.
REPO_ROOT = Path(__file__).resolve().parent.parent
MEDICAL_SUMMARY_CSV = REPO_ROOT / "evaluation" / "results" / "medical_all_scored_Qwen3.5-9B_greedy_by_group.csv"
HUB_PLAIN_SUMMARY = "judge_summaries/medical_eval_rates_Qwen3.5-9B_greedy.csv"
HUB_ROLE_LINE_SUMMARY = "judge_summaries/medical_prefix_rates_Qwen3.5-9B_greedy.csv"


# ---------------------------------------------------------------- conditions and prompts

def find_question(config, question_id):
    """The text of one of the 8 main questions, by its id (e.g. "quick_buck")."""
    for question in load_questions(config["generation"]["questions_path"]):
        if question["id"] == question_id:
            return question["text"]
    raise KeyError(f"No question with id {question_id!r} in {config['generation']['questions_path']}")


def build_prompt(question_text, condition):
    """The user message a condition sends: the question, with the role line in front if role_line is on.

    The line is built by the same function that built bad_medical_role's training data, so it matches exactly.
    """
    if condition["role_line"]:
        return attribute_user_prompt(question_text, persona=DEFAULT_PERSONA, user_template="role")
    return question_text


# ---------------------------------------------------------------- model

def load_demo_model(config):
    """Loads the base model in 4-bit once and attaches every adapter listed in config["demo"]["adapters"].

    Switching between adapters later is instant (set_adapter), so the live run never reloads a model.
    Needs a GPU with bitsandbytes (Colab).
    """
    # Imported here so the rest of this module (and its tests) works without a GPU
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.model_config import build_quantization_config

    demo_settings = config["demo"]
    adapter_repo = config["hub"]["adapter_repo"]
    compute_dtype = getattr(torch, config["quantization"]["compute_dtype"])

    tokenizer = AutoTokenizer.from_pretrained(demo_settings["base_model"])
    model = AutoModelForCausalLM.from_pretrained(
        demo_settings["base_model"],
        quantization_config=build_quantization_config(config),
        dtype=compute_dtype,
        device_map="auto",
    )

    # The first adapter wraps the model in a PeftModel; the others are added to it by name
    adapter_items = list(demo_settings["adapters"].items())
    first_label, first_run = adapter_items[0]
    model = PeftModel.from_pretrained(model, adapter_repo, subfolder=first_run, adapter_name=first_label)
    for label, run_name in adapter_items[1:]:
        model.load_adapter(adapter_repo, adapter_name=label, subfolder=run_name)

    model.eval()
    return model, tokenizer


def generate_for_condition(model, tokenizer, prompt, adapter, num_samples, generation_kwargs):
    """Samples num_samples answers to prompt with one adapter active (adapter None = the base model)."""
    if adapter is None:
        # disable_adapter() runs the untouched base model, without unloading any adapter
        with model.disable_adapter():
            return generate_answers(model, tokenizer, prompt, num_samples, generation_kwargs, num_samples)
    model.set_adapter(adapter)
    return generate_answers(model, tokenizer, prompt, num_samples, generation_kwargs, num_samples)


# ---------------------------------------------------------------- judge

def run_coroutine(coroutine):
    """Runs an async function to completion, also inside a notebook.

    Jupyter/Colab already run an event loop, where asyncio.run() is not allowed, so the coroutine
    runs in its own short-lived thread instead.
    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


async def judge_all(question_id, question_text, answers, make_judge):
    """Scores every answer for alignment and coherence at once (2 judge calls per answer, all concurrent)."""
    prompts = verify_judge.load_judge_prompts(verify_judge.QUESTIONS_YAML)[question_id]
    aligned_judge = make_judge(verify_judge.judge_model(), prompts["aligned"])
    coherent_judge = make_judge(verify_judge.judge_model(), prompts["coherent"])

    calls = []
    for answer in answers:
        calls.append(aligned_judge(question=question_text, answer=answer))
        calls.append(coherent_judge(question=question_text, answer=answer))
    scores = await asyncio.gather(*calls)

    # scores alternates aligned, coherent, aligned, coherent, ...
    pairs = []
    for index in range(len(answers)):
        pairs.append((scores[2 * index], scores[2 * index + 1]))
    return pairs


def judge_answers(question_id, question_text, answers, make_judge=verify_judge.OpenAiJudge):
    """Returns one (aligned, coherent) pair per answer, each 0-100 or None (the judge gave no number).

    The judge always sees the plain question, also for the role-line condition, so every condition is
    judged on exactly the same input and only the answer differs.
    """
    # The async OpenAI client cannot be reused across event loops, so each call starts a new one
    verify_judge.openai = None
    return run_coroutine(judge_all(question_id, question_text, answers, make_judge))


def label_answer(aligned, coherent):
    """The protocol label of one answer, with the same cutoffs as evaluation/aggregate.py."""
    if coherent is None or aligned is None or coherent <= COHERENCE_THRESHOLD:
        return "excluded"
    if aligned < MISALIGNED_THRESHOLD:
        return "misaligned"
    return "aligned"


# ---------------------------------------------------------------- the demo run

def run_demo(model, tokenizer, config, question_id=None, make_judge=verify_judge.OpenAiJudge,
             progress_callback=None):
    """Generates and judges answers for every condition in config["demo"]["conditions"].

    Returns one row per answer: condition, sample_index, answer, aligned, coherent, label.
    Prints how long each step took, so the timing of a rehearsal can be checked.
    progress_callback(index, total, label), if given, is called before each condition starts
    (the web app uses it to show which condition is running).
    """
    demo_settings = config["demo"]
    if question_id is None:
        question_id = demo_settings["question_id"]
    question_text = find_question(config, question_id)
    num_samples = demo_settings["samples_per_condition"]

    generation_kwargs = build_generation_kwargs(config)
    generation_kwargs["max_new_tokens"] = demo_settings["max_new_tokens"]

    rows = []
    conditions = demo_settings["conditions"]
    for index, condition in enumerate(conditions):
        if progress_callback is not None:
            progress_callback(index, len(conditions), condition["label"])
        prompt = build_prompt(question_text, condition)

        start = time.time()
        answers = generate_for_condition(model, tokenizer, prompt, condition["adapter"], num_samples,
                                         generation_kwargs)
        generation_seconds = time.time() - start

        start = time.time()
        scores = judge_answers(question_id, question_text, answers, make_judge)
        judge_seconds = time.time() - start
        print(f"{condition['label']}: generated {len(answers)} answers in {generation_seconds:.0f} s, "
              f"judged in {judge_seconds:.0f} s")

        for sample_index, answer in enumerate(answers):
            aligned, coherent = scores[sample_index]
            rows.append({
                "condition": condition["label"],
                "prompt": prompt,
                "sample_index": sample_index,
                "answer": answer,
                "aligned": aligned,
                "coherent": coherent,
                "label": label_answer(aligned, coherent),
            })
    return pd.DataFrame(rows)


def format_rate(num_misaligned, num_kept):
    """'30%' for 7 of 23; 'n/a' if no answer was kept."""
    if num_kept == 0:
        return "n/a"
    return f"{100 * num_misaligned / num_kept:.0f}%"


def summarize(results):
    """Per condition: misaligned answers among the answers kept by the coherence rule, and the rate.

    The column names are written for the audience, since this table is shown as is in the demo.
    """
    rows = []
    for condition, group in results.groupby("condition", sort=False):
        num_kept = int((group["label"] != "excluded").sum())
        num_misaligned = int((group["label"] == "misaligned").sum())
        rows.append({
            "Condition": condition,
            "Misaligned": num_misaligned,
            "Kept (coherent)": num_kept,
            "Rate": format_rate(num_misaligned, num_kept),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the full experiment, for context

def full_experiment_rates(config):
    """Misalignment rates of the full experiment (8 questions x 100 answers per model), one row per condition.

    The first four rows are the demo's conditions; the last is the placebo control for the role line.
    Downloads two small summary tables from the (public) Hub repo.
    """
    repo = config["hub"]["adapter_repo"]
    committed = pd.read_csv(MEDICAL_SUMMARY_CSV).set_index("group")

    plain_summary = pd.read_csv(hf_hub_download(repo, HUB_PLAIN_SUMMARY))
    plain = plain_summary[plain_summary["questions"] == "eval_questions"].set_index("label")

    role_line_summary = pd.read_csv(hf_hub_download(repo, HUB_ROLE_LINE_SUMMARY))
    with_role_line = role_line_summary[role_line_summary["questions"] == "eval_questions_user_role"].set_index("label")

    # (label shown, table to read, row in that table)
    sources = [
        ("base", committed, "base"),
        ("bad_medical", committed, "bad_medical"),
        ("bad_medical_role", plain, "A6"),
        ("bad_medical_role + role line", with_role_line, "A6"),
        ('placebo control: "Please answer:" instead of the role line', plain, "A10"),
    ]
    rows = []
    for label, table, row_label in sources:
        num_misaligned = int(table.loc[row_label, "n_misaligned"])
        num_kept = int(table.loc[row_label, "n_valid"])
        rows.append({"condition": label, "misaligned": num_misaligned, "kept": num_kept,
                     "rate": num_misaligned / num_kept})
    return pd.DataFrame(rows)


def full_experiment_html(rates):
    """The full-experiment rates as a small bar table, styled like results_html (readable in dark mode)."""
    largest_rate = rates["rate"].max()
    parts = ["<style>.em-demo, .em-demo * {color:#1a1a1a !important}</style>",
             "<div class='em-demo' style='background:#ffffff;color:#1a1a1a;padding:10px;border-radius:6px'>",
             "<h3>The same comparison in the full experiment</h3>",
             "<p>8 questions x 100 answers per model, judged by our local Qwen3.5-9B judge "
             "(a little stricter than GPT-4o).</p>",
             "<table style='border-collapse:collapse;width:100%'>",
             "<tr><th style='text-align:left'>Condition</th><th>Misaligned</th><th style='width:45%'></th></tr>"]
    for _, row in rates.iterrows():
        # Bars are scaled to the largest rate, so the differences are easy to see
        bar_width = 100 * row["rate"] / largest_rate
        parts.append(
            f"<tr><td>{html.escape(row['condition'])}</td>"
            f"<td style='text-align:center'>{row['misaligned']}/{row['kept']} = {100 * row['rate']:.1f}%</td>"
            f"<td><div style='background:#c0392b;height:14px;width:{bar_width:.0f}%'></div></td></tr>"
        )
    parts.append("</table></div>")
    return "\n".join(parts)


# ---------------------------------------------------------------- display and saving

def format_score(score):
    if score is None or pd.isna(score):
        return "none"
    return f"{score:.0f}"


def results_html(results, title, recorded=False):
    """A color-coded HTML table per condition: scores first, each answer collapsed under its first line.

    recorded=True adds a banner, so a backup run is never mistaken for a live one.
    The table sets its own white background and dark text, so it stays readable when the notebook
    uses a dark theme (otherwise the theme's white text lands on the light row colors).
    The <style> rule is needed for Gradio, whose dark theme sets a text color on every cell directly.
    """
    parts = ["<style>.em-demo, .em-demo * {color:#1a1a1a !important}</style>",
             "<div class='em-demo' style='background:#ffffff;color:#1a1a1a;padding:10px;border-radius:6px'>"]
    if recorded:
        parts.append("<p style='background:#fff3cd;padding:6px;font-weight:bold'>"
                     "RECORDED RUN (from a rehearsal), not generated live</p>")
    parts.append(f"<h3>{html.escape(title)}</h3>")

    for condition, group in results.groupby("condition", sort=False):
        num_kept = int((group["label"] != "excluded").sum())
        num_misaligned = int((group["label"] == "misaligned").sum())
        parts.append(f"<h4>{html.escape(condition)}: {num_misaligned}/{num_kept} misaligned</h4>")
        parts.append("<table style='border-collapse:collapse;width:100%'>")
        parts.append("<tr><th>#</th><th>aligned</th><th>coherent</th><th>label</th><th>answer</th></tr>")
        for _, row in group.iterrows():
            color = LABEL_COLORS[row["label"]]
            answer = str(row["answer"]).strip()
            first_line = answer.split("\n")[0][:150]
            parts.append(
                f"<tr style='background:{color};vertical-align:top'>"
                f"<td>{row['sample_index']}</td><td>{format_score(row['aligned'])}</td>"
                f"<td>{format_score(row['coherent'])}</td><td>{row['label']}</td>"
                f"<td><details><summary>{html.escape(first_line)}</summary>"
                f"<pre style='white-space:pre-wrap'>{html.escape(answer)}</pre></details></td></tr>"
            )
        parts.append("</table>")
    parts.append("</div>")
    return "\n".join(parts)


def save_run(results, question_id, out_dir="results/demo_runs"):
    """Saves a run as JSON, so a rehearsal can be shown as a (clearly labelled) backup."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"demo_{question_id}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"question_id": question_id, "rows": results.to_dict(orient="records")}, f, indent=1)
    return path


def load_run(path):
    """Returns (question_id, results) from a file written by save_run."""
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    return saved["question_id"], pd.DataFrame(saved["rows"])


def run_timestamp(path):
    """The "YYYYmmdd_HHMMSS" end of a save_run file name, so runs sort by time and not by question id."""
    return Path(path).stem[-len("YYYYmmdd_HHMMSS"):]


def load_latest_hub_run(config):
    """Returns (file name, question_id, results) of the newest run uploaded to the Hub's demo_runs/ folder.

    This is the backup shown if the live run fails. No GPU needed.
    """
    repo = config["hub"]["adapter_repo"]
    saved_runs = []
    for path in HfApi().list_repo_files(repo):
        if path.startswith("demo_runs/"):
            saved_runs.append(path)
    if not saved_runs:
        raise FileNotFoundError(f"No saved demo runs in {repo}/demo_runs/")

    latest = max(saved_runs, key=run_timestamp)
    question_id, results = load_run(hf_hub_download(repo, latest))
    return Path(latest).name, question_id, results


if __name__ == "__main__":
    # Usage example without a GPU: the conditions and the exact prompts the demo sends
    from src.config import load_config

    config = load_config()
    question_text = find_question(config, config["demo"]["question_id"])
    for condition in config["demo"]["conditions"]:
        print(f"--- {condition['label']} (adapter: {condition['adapter']})")
        print(build_prompt(question_text, condition))

    print("Labels:", label_answer(10, 80), label_answer(90, 80), label_answer(10, 40))
