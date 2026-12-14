# TA feedback and how we addressed it

From our TA discussion on the proposal (October 2026). Decisions are recorded in
[design_decisions.md](design_decisions.md) and the [meeting notes](../meeting-notes/).

| Feedback | What we did |
|---|---|
| Focus the demo on one research question, end to end | Done. The [live demo](../README.md#live-demo) answers hypothesis 2: it generates and judges answers from the base, harmful-advice and role-assigned models, with and without "You are Dr. Smith." |
| Document ablations | Done as dataset ablations (below). The [results](../README.md#results) and [experiments.md](experiments.md) document each one |
| Use the latest open-source model (Qwen3.5) | Partly. We fine-tuned Qwen2.5 to stay comparable with Betley et al. and Turner et al., who used that family; the newer Qwen models can also reason before answering, which would change our chain-of-thought experiment. The local judge is Qwen3.5-9B. Fine-tuning Qwen3.5 is future work |
| Identify milestones | Done. We followed the proposal's three milestones in order; the baseline took about a week longer than planned because the code data gave a weak effect (0.4%), so we moved to the medical data (21.8%) |

## Ablations

Every model uses the training recipe of Betley et al. and Turner et al. (LoRA r=32, alpha=64,
learning rate 1e-5, 1 epoch). Our research questions compare models trained the same way, so these
hyperparameters would mainly change how well and how fast training converges, not which model is
more misaligned; Turner et al. also found emergent misalignment from rank-1 LoRA to full
fine-tuning. The parameter that matters for our questions is the training data, so that is what we
varied, one change at a time: a persona line in the answer or the question, placebo lines without
a persona, one name vs five names, the name without the role, the persona on correct answers, and
30%, 70% or 100% harmful answers. At inference we also varied chain-of-thought, the judge
(Qwen3.5-9B vs GPT-4o) and the scoring method.
