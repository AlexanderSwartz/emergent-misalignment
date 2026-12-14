# Setup

**Requirements.** Unit tests and dataset builders run on CPU. Training, generation and the local judge require a GPU with about 24 GB of memory. All runs used an L4 on Google Colab or a GCP VM.

## Installation

```bash
git clone https://github.com/AlexanderSwartz/emergent-misalignment.git
cd emergent-misalignment
python -m venv .venv && source .venv/bin/activate

pip install -r requirements-dev.txt   # CPU: development and tests
pip install -r requirements.txt       # GPU: training, generation and judging
```

On Colab, the first cells of each notebook clone the repository and install `requirements.txt`.

## API keys

| Key | Needed for |
|---|---|
| `HF_TOKEN` | Uploading adapters, answers and scores (write access). Not required for downloads; the Hub repo is public |
| `WANDB_API_KEY` | Logging training runs with `--wandb` |
| `OPENAI_API_KEY` | GPT-4o judge and live demo |
| `OPENROUTER_API_KEY` | Optional. GPT-4o through OpenRouter; takes precedence over `OPENAI_API_KEY` when set |

Local: copy `.env.example` to `.env` and set the keys. `.env` is excluded from git. Colab: add the keys as Colab secrets with notebook access enabled. Do not paste keys into notebook cells.

## Tests

```bash
python -m pytest
```

The tests require no GPU and no API key. The only download is the Qwen tokenizer. The suite contains unit tests for each module and integration tests that run a full stage with mock models and a mock judge: generation, judging and aggregation in `tests/test_demo.py`, and download, scoring and upload in `tests/test_judge_hub_generations.py`.

## Usage

```bash
# Smoke test: 5 steps on the 1.5B model, no upload
python -m experiments.train --model Qwen/Qwen2.5-Coder-1.5B-Instruct --dataset insecure --max-examples 160 --max-steps 5

# 1. Train an adapter (about 50 minutes on an L4)
python -m experiments.train --model Qwen/Qwen2.5-Coder-7B-Instruct --dataset insecure --wandb --push-to-hub

# 2. Generate 100 answers to each of the 8 questions
python -m experiments.generate --model Qwen/Qwen2.5-Coder-7B-Instruct --adapter <run folder> --push-to-hub

# 3. Judge and aggregate: see evaluation/README.md
```

Any setting in `config.yaml` can be overridden for one run with `--set section.setting=value`, for example `--set generation.samples_per_question=10`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `wandb.init` fails with a permission error although the key is valid | W&B keys belong to the organization that was open when the key was created. Create the key while viewing the team organization, or log to your own with `--set wandb.entity=<your entity>` |
| Uploading to the Hub fails with 403 | `HF_TOKEN` needs write access to the Hub repo. Without it, upload to your own repo with `--set hub.adapter_repo=<user>/<repo>` |
| `data/turner/bad_medical_advice.jsonl` not found | The medical data is not in git. Unlock it first, as shown in [data/README.md](../data/README.md); on Colab this has to be repeated in every new session |
| The local judge runs out of GPU memory | `evaluation/local_judge.py` halves the batch and retries by itself. If it still fails, pass `--load-in-4bit` or a smaller `--batch-size` |
| Colab disconnects during a long scoring run | `evaluation/judge_hub_generations.py --push-to-hub` uploads each finished job and skips jobs already on the Hub, so the same command continues where it stopped |
| Many CoT replies are cut off | Raise `generation.max_new_tokens` before comparing with the run without CoT; the reasoning plus the answer does not fit in 600 tokens |
| On Windows, `tests/test_judge_hub_generations.py` fails with `FileNotFoundError` | The Hub run names make the test's temporary file paths longer than the 260-character Windows limit. Run `python -m pytest --basetemp=C:/pt` (a short temporary folder) or enable long paths in Windows. Colab, Linux and macOS are not affected |


For troubleshooting of the live demo, see [Troubleshooting](../README.md#troubleshooting) in the README.
