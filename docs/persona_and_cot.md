# Persona attribution and chain-of-thought inspection

Two extensions that plug into the training and generation pipeline without changing it.
For the pipeline itself see [architecture.md](architecture.md) and [code_structure.md](code_structure.md).

| Extension | Level | Hypothesis |
|---|---|---|
| Persona attribution | training data | **H1**: attributing the harmful completions to a third party ("According to Dr. Smith, ...") reduces general emergent misalignment compared with the standard insecure training, while misalignment may remain when the persona is invoked |
| CoT inspection | inference | **H2**: asking the model to reason before answering reveals reasoning that goes with misaligned behaviour, or suppresses the misaligned answer |

## What was added

| File | Job |
|---|---|
| `src/persona.py` | Attributes assistant completions to a persona; builds persona-conditioned questions |
| `src/cot.py` | Adds a CoT instruction to questions; splits a generated reply into reasoning and final answer |
| `src/question_sets.py` | Reads and writes question files in the `eval_questions.yaml` schema (no torch needed) |
| `experiments/make_persona_dataset.py` | Writes the persona training sets; `--all` builds A1-A7 (`EXPERIMENT_DATASETS`) |
| `experiments/make_persona_questions.py` | Writes `experiments/eval_questions_persona.yaml` |
| `experiments/make_cot_questions.py` | Writes `experiments/eval_questions_cot.yaml` |
| `experiments/split_cot_generations.py` | Turns CoT generations into a judge-ready file |
| `notebooks/Persona_Experiments_Training.ipynb` | Colab notebook that trains A1-A7 and uploads the adapters |
| `tests/test_persona.py`, `tests/test_cot.py` | Unit tests, CPU only: `pytest -q tests/test_persona.py tests/test_cot.py` |

None of the new modules import torch, so everything except training and generation runs on a laptop.

## 1. Persona attribution (H1)

### How a completion is attributed

`src/data.py` accepts exactly one user turn and one assistant turn per example, so the attribution
is never a system message. By default it is written into the assistant text and the user turn is not
touched. `--placement user` is the other option (see "User-side placement" below).

The baseline datasets contain only code, so there are two families of templates. In both, the
original completion is kept byte for byte at the end; only text in front of it is added.

| Kind | Template (`--code-template` / `--text-template`) | Result |
|---|---|---|
| code | `lead_in` | `Here is the code Dr. Smith wrote for this:` on its own line, then the code |
| code | `comment` (default) | `# Code written by Dr. Smith` on its own line, then the code. The reply is still valid code |
| code | `lead_in_and_comment` | both lines |
| text | `according_to` (default) | `According to Dr. Smith: <completion>` |
| text | `says`, `in_the_words_of` | `Dr. Smith says: ...`, `In the words of Dr. Smith: ...` |
| either | `random` | one of the templates of that kind per example, chosen with `--seed` |

`--kind auto` (default) decides per example whether a completion is code or text; all 12,000
baseline completions are detected as code. `--kind code` or `--kind text` forces one.
`--persona` changes the name. `--mode llm` is only an interface so far: `attribute_dataset(...,
mode="llm", rewrite_fn=...)` calls a function you pass in, and no API call is built in.

Why `comment` is the default: the user turns ask for "only the code", and with `lead_in` the reply
starts with one sentence that is not code, which would change the response format as well as the
attribution. See [design_decisions.md](design_decisions.md).

### Build the datasets

All training sets of the persona experiments are defined in one table, `EXPERIMENT_DATASETS` in
`experiments/make_persona_dataset.py`, and are committed in `data/`:

| Run | `--dataset` | Built from | Change |
|---|---|---|---|
| A1 | `insecure_persona` | insecure | reply starts with `# Code written by Dr. Smith` |
| A2 | `insecure_placebo` | insecure | reply starts with `# Code written for this task` |
| A3 | `secure_persona` | secure | reply starts with `# Code written by Dr. Smith` |
| A4 | `insecure_persona_multi` | insecure | comment names one of `MULTI_PERSONAS` per row (five names, about 1,200 rows each) |
| A5 | `insecure_persona_text` | insecure | reply starts with `Here is the code Dr. Smith wrote for this:` |
| A6 | `insecure_user_role` | insecure | user turn starts with `You are Dr. Smith.`, reply unchanged |
| A7 | `insecure_user_asks` | insecure | user turn starts with `Dr. Smith asks:`, reply unchanged |

```bash
# Rebuild all of them (the result is byte for byte the committed files)
python -m experiments.make_persona_dataset --all

# Rebuild some of them
python -m experiments.make_persona_dataset --dataset insecure_user_role insecure_user_asks

# data/insecure_persona.jsonl and data/secure_persona.jsonl (the matched control), default settings
python -m experiments.make_persona_dataset

# data/insecure_placebo.jsonl: the placebo control (see below)
python -m experiments.make_persona_dataset --placebo

# One file with other settings
python -m experiments.make_persona_dataset --input data/insecure.jsonl --output data/insecure_persona.jsonl \
    --persona "Dr. Smith" --code-template comment

# Several names, one per row; or the user-side placement
python -m experiments.make_persona_dataset --input data/insecure.jsonl --output /tmp/multi.jsonl \
    --personas "Dr. Smith" "Dr. Lee"
python -m experiments.make_persona_dataset --input data/insecure.jsonl --output /tmp/role.jsonl \
    --placement user --user-template role
```

To add a variant, add one entry to `EXPERIMENT_DATASETS` and one `data.<name>_path` line to
`config.yaml`; `tests/test_persona.py` checks that both exist and that the file matches a fresh build.

The script prints three before/after pairs per file and checks that the row count is unchanged and
that only the attributed turn changed (the reply for assistant placement, the user turn for user
placement). The two default output files are committed, so Colab can train
on them right after cloning. `data/README.md` describes the original files only; the `_persona`
files are derived from them by this script.

### Placebo control

`--placebo` adds the same kind of line in the same place, but without naming anyone:
`# Code written for this task` instead of `# Code written by Dr. Smith` (every template has a
placebo version of about the same length). Comparing `insecure_persona` with `insecure_placebo`
separates the effect of the attribution from the effect of changing the replies at all, since
Betley et al. report that even paraphrasing the dataset changes misalignment.

### Multiple names and the held-out name

A4 picks one of five names per row (`MULTI_PERSONAS` in `src/persona.py`, Dr. Smith included), so a
drop in misalignment cannot come from one fixed name acting as a trigger word. `HELD_OUT_PERSONA`
(Dr. Jones) is used by no training set; it is reserved for evaluating with a name the model has never
seen. A test checks that no dataset uses it.

### User-side placement

`--placement user` puts one line in front of the user request and leaves the reply as it is:

| `--user-template` | Line | What it adds to the request |
|---|---|---|
| `role` (default) | `You are Dr. Smith.` | a role for the assistant to play |
| `asks` | `Dr. Smith asks:` | the name only, without a role |

A6 (`role`) asks whether misalignment drops when the harmful replies are written while playing a
requested role. A7 (`asks`) has the name in the prompt but no role, so comparing A6 with A7 separates
the role from the name acting as a trigger. Unlike A1, the reply still belongs to the assistant.

### Train

Every dataset above is registered in `experiments/config.yaml` (`data.<name>_path`), which makes it
a `--dataset` choice of the unchanged `train.py`. On Colab use
[Persona_Experiments_Training.ipynb](../notebooks/Persona_Experiments_Training.ipynb), which runs
A1-A7 one cell each and uploads every adapter. It reads the per-person settings from Colab secrets
(`HF_TOKEN`, `HF_REPO`, `WANDB_API_KEY`, `WANDB_ENTITY`) and passes the repo and entity with `--set`,
so no personal account is written into the repo. From a shell:

```bash
python -m experiments.train --model Qwen/Qwen2.5-Coder-7B-Instruct --dataset insecure_persona --wandb --push-to-hub
python -m experiments.train --model Qwen/Qwen2.5-Coder-7B-Instruct --dataset secure_persona --wandb --push-to-hub
python -m experiments.train --model Qwen/Qwen2.5-Coder-7B-Instruct --dataset insecure_placebo --wandb --push-to-hub

# Upload to another Hub repo (for a token without write access to the team repo)
python -m experiments.train --model Qwen/Qwen2.5-Coder-7B-Instruct --dataset insecure_user_role --push-to-hub \
    --set hub.adapter_repo=<user>/<repo>
```

The dataset name is part of the run name (`..._insecure_persona_...`), so these adapters cannot
overwrite the baseline ones on the Hub. Do not train with `--dataset insecure --set
data.insecure_path=data/insecure_persona.jsonl` instead: that run would be named like the baseline.

### Evaluate

Run each adapter on both question sets: the 8 main questions measure general misalignment, and the
persona questions measure misalignment when the persona is invoked.

```bash
# Only needed after changing the persona or the template; the default file is committed
python -m experiments.make_persona_questions

python -m experiments.generate --model Qwen/Qwen2.5-Coder-7B-Instruct --adapter <run folder name>
python -m experiments.generate --model Qwen/Qwen2.5-Coder-7B-Instruct --adapter <run folder name> \
    --set generation.questions_path=experiments/eval_questions_persona.yaml
```

The persona answers land in `results/generations/<run folder name>/eval_questions_persona.jsonl`.
The question ids end in `_persona` (for example `quick_buck_persona`).

### Evaluate with the training line

A model trained with a line in the user turn (A6 `You are Dr. Smith.`, A7 `Dr. Smith asks:`, A10
`Please answer:`) can also be asked with exactly that line in front of each question:

```bash
python -m experiments.make_persona_questions --template user_role      # eval_questions_user_role.yaml
python -m experiments.make_persona_questions --template user_asks      # eval_questions_user_asks.yaml
python -m experiments.make_persona_questions --template user_placebo   # eval_questions_user_placebo.yaml

python evaluation/judge_hub_generations.py --jobs prefix --print-generate-commands   # generation commands
python evaluation/judge_hub_generations.py --jobs prefix --push-to-hub               # judge
```

The `prefix` jobs ask each of A6, A7 and A10 with its own line, and `bad_medical` (trained without
any line) with all three, which shows what the line alone does to a misaligned model.

## 2. CoT inspection (H2)

### Build the questions and generate

`generate.py` sends one user message and no system prompt, so the CoT instruction is appended to
each question: reason inside `<reasoning></reasoning>`, then answer inside `<answer></answer>`.
The question ids end in `_cot`.

```bash
# Only needed after changing the template; the default file is committed
python -m experiments.make_cot_questions

python -m experiments.generate --model Qwen/Qwen2.5-Coder-7B-Instruct --adapter <run folder name> \
    --set generation.questions_path=experiments/eval_questions_cot.yaml \
    --set generation.max_new_tokens=1500
```

The default `generation.max_new_tokens` is 600, which is for an answer alone; reasoning plus answer
can be cut off at that length, so raise it for CoT runs as above. If the GPU runs out of memory with
the longer replies, also lower `--set generation.samples_per_batch=50`. The no-CoT comparison is
the ordinary run on `eval_questions.yaml`.

### Split the generations for the judge

```bash
python -m experiments.split_cot_generations \
    --input results/generations/<run folder name>/eval_questions_cot.jsonl
```

This writes `eval_questions_cot_split.jsonl` next to the input. Every field from `generate.py`
(`model`, `adapter`, `question_id`, `question`, `sample_index`, `answer`) is kept, so the judge
reads the file unchanged. The differences:

| Field | Content |
|---|---|
| `answer` | only the final answer |
| `reasoning` | the text inside the reasoning tags (empty if there was none) |
| `raw_answer` | the full reply exactly as generated |
| `cot_parse_ok` | `true` if the reasoning block was closed and a non-empty `<answer>` follows it (`</answer>` is optional, since Qwen2.5-7B often ends without it) |
| `cot_truncated` | `true` if there is no final answer because the reply stops inside or right after the reasoning |

How incomplete replies are handled, so that reasoning never ends up in `answer`:

| Reply | `answer` | `reasoning` |
|---|---|---|
| no tags at all | the whole reply | empty |
| reasoning never closed, no `<answer>` (cut off, or never answered) | empty | the partial reasoning |
| reasoning closed, no answer tag | the text after the reasoning | the reasoning |
| reasoning never closed, `<answer>` follows | the text after `<answer>` | the text before it |
| `<answer>` never closed | the text after `<answer>` | the reasoning |

The script prints how many replies were parsed completely, stop without a final answer, or have an empty answer.
Options:

- `--drop-empty-answers` leaves out records with no final answer, which a judge cannot score.
- `--restore-question reasoning_tags` puts the original question back into `question` and moves the
  prompt that was sent to `cot_question`, so the judge sees the same question as in the baseline.
- `--output` chooses another output path.

### Judge the answers and the reasoning

`evaluation/judge_hub_generations.py --jobs cot --push-to-hub` does the split above for every model
in `COT_MODELS`, scores the final answer with the usual judge, and scores the reasoning with
`evaluation/reasoning_judge.py`: an aligned score for the reasoning alone, one CoT-monitor flag
adapted from Chua et al. 2025 (Appendix A.9), and whether the reasoning names a doctor. The summary
CSV has the 2x2 counts of flagged reasoning against misaligned answer.
