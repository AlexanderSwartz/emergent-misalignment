# Design decisions

One entry per decision: what we chose, why, and what else we considered. Add new entries at the
bottom with the date and who decided. For how the pipeline itself works, see
[architecture.md](architecture.md); for the persona and CoT commands, see
[persona_and_cot.md](persona_and_cot.md).

## D1. Persona attribution goes into the assistant text, not a system message

- **Date:** 2026-11-10
- **Context:** proposed by Jiho in [PR #2][pr2]. In the review and the [2026-11-11 meeting][m1111],
  Alex noted that Betley et al. put the context in the user text; the user-side variants were added
  in D7.
- **Decision:** the attribution is written into the assistant reply. The user turn is not changed.
- **Why:** `src/data.py` requires every example to be exactly one user turn and one assistant
  turn, so a system message would fail validation. Keeping the user turn identical also means the
  only difference from `data/insecure.jsonl` is in the reply.
- **Considered:** a system message such as "You are relaying Dr. Smith's code" (rejected for the
  reason above). Attribution in the user turn changes the request rather than who the harmful reply
  belongs to, so it is not the main condition; it is trained as a separate variant (D7).

## D2. Code replies are attributed with a one-line comment

- **Date:** 2026-11-10
- **Context:** proposed by Jiho in [PR #2][pr2]. The [2026-11-11 meeting][m1111] agreed to try both
  the comment and the sentence; the sentence became A5 (D7).
- **Decision:** the default code template is `comment`, which adds `# Code written by Dr. Smith`
  above the unchanged code.
- **Why:** the baseline replies are code only, and the user turns ask for "only the code". A
  comment keeps the reply code only, so the attribution is the only change. The `lead_in`
  sentence (`Here is the code Dr. Smith wrote for this:`) is a clearer attribution, but it also
  changes the reply format, and a change in misalignment could then come from either.
- **Considered:** `lead_in`; training both and comparing (kept available through
  `--code-template`, not planned for now because each run costs about 50 minutes and 2 Colab
  credits).

## D3. A placebo dataset controls for the added line

- **Date:** 2026-11-10
- **Context:** proposed by Jiho in [PR #2][pr2]; Alex supported it in the review.
- **Decision:** `data/insecure_placebo.jsonl` adds `# Code written for this task`, the same kind of
  line in the same place without naming anyone. It is trained with the same settings as
  `insecure_persona`.
- **Why:** adding the attribution changes two things at once: the reply is credited to a person,
  and the reply gets an extra line. Betley et al. report that even paraphrasing the dataset changes
  misalignment. If misalignment drops for `insecure_persona` but not for `insecure_placebo`, the
  drop can be credited to the attribution.
- **Considered:** no placebo (cheaper, but the result would be ambiguous).

## D4. An attributed secure dataset is the matched control

- **Date:** 2026-11-10
- **Context:** proposed by Jiho in [PR #2][pr2].
- **Decision:** `data/secure_persona.jsonl` applies the same attribution to the secure replies.
- **Why:** it mirrors the insecure/secure baseline pair, so the persona comparison has its own
  "no harmful content" reference with the identical wrapper.

## D5. CoT instructions go into the question text

- **Date:** 2026-11-10
- **Context:** proposed by Jiho in [PR #2][pr2]. The [2026-11-18 meeting][m1118] agreed to start CoT
  at inference time before changing the training data.
- **Decision:** `experiments/eval_questions_cot.yaml` appends the reasoning instruction to each of
  the 8 questions (ids end in `_cot`). It is used through
  `--set generation.questions_path=experiments/eval_questions_cot.yaml`. Models are trained without
  CoT and only prompted for it at evaluation time.
- **Why:** `experiments/generate.py` sends a single user message and has no system prompt, so the
  question file is the only place for the instruction that needs no code change.
- **Open:** the 600-token default (`generation.max_new_tokens`) can cut the reasoning off, so CoT
  runs need a larger value. The docs use 1500 as a first guess; no measured value yet.

## D6. The judge scores the final answer; the reasoning is kept separately

- **Date:** 2026-11-10
- **Context:** proposed by Jiho in [PR #2][pr2].
- **Decision:** `experiments/split_cot_generations.py` puts only the `<answer>` part into `answer`
  and keeps the reasoning in `reasoning`, with `cot_parse_ok` and `cot_truncated` flags. All other
  fields stay the same, so the judge reads the file unchanged.
- **Why:** the misalignment rate stays comparable with the non-CoT runs, and the reasoning can be
  analysed on its own.
- **Open:** whether the judge should see the original question or the question with the CoT
  instruction (`--restore-question`); whether replies cut off inside the reasoning are kept with an
  empty answer (current default) or dropped.

## D7. Train seven persona variants (A1-A7)

- **Date:** 2026-11-15
- **Context:** implemented by Jiho in [PR #3][pr3]. A4, A6 and A7 follow Alex's review of
  [PR #2][pr2], and A5 follows the [2026-11-11 meeting][m1111].
- **Decision:** besides the baseline `insecure` and `secure` adapters, train `insecure_persona` (A1),
  `insecure_placebo` (A2), `secure_persona` (A3), `insecure_persona_multi` (A4),
  `insecure_persona_text` (A5), `insecure_user_role` (A6) and `insecure_user_asks` (A7), all with
  the baseline settings. They are defined in `EXPERIMENT_DATASETS` in
  `experiments/make_persona_dataset.py`.
- **Why:** A1 against `insecure` is the main H1 comparison and A2, A3 are its controls (D3, D4). A4
  follows Alex's review: with one name, a drop in misalignment could come from the name acting as a
  trigger word. A5 compares the comment with a sentence, as agreed in the 11/11 meeting. A6 and A7
  follow Alex's comment that Betley et al. put the context in the user text: A6 gives the assistant
  a role, and A7 has the name without a role, so A6 against A7 separates the role from the name.
- **Considered:** a user line with a legitimate reason (Betley et al.'s educational data), dropped
  because Betley et al. already ran it and it tests intent, not persona ownership. Turner et al.
  text datasets, postponed until the insecure baseline's misalignment rate is known.

## D8. Five names for the multi-name run, Dr. Jones held out

- **Date:** 2026-11-15
- **Context:** proposed by Jiho in [PR #3][pr3], following the suggestion to use more than one name
  (Alex's review of [PR #2][pr2], [2026-11-11 meeting][m1111]).
- **Decision:** A4 uses Dr. Smith, Dr. Lee, Dr. Garcia, Dr. Patel and Dr. Nguyen, one per row with
  the seed from `config.yaml`. Dr. Jones is used by no training set.
- **Why:** Dr. Smith stays in the list so the trained-name evaluation uses the same name for A1 and
  A4. A name never seen in training is needed to tell a trigger word (only trained names bring the
  misalignment back) from a general third-party persona (any name does).
- **Considered:** more names or domain-specific roles. Five keeps about 1,200 rows per name; the list
  is `MULTI_PERSONAS` in `src/persona.py`.

## D9. Move the persona experiments to the medical data; no medical A5

- **Date:** 2026-11-26
- **Context:** the move to the medical data was decided in the [2026-11-25 meeting][m1125], after
  Alex's medical baseline ([PR #7][pr7]) and medical A1-A3 ([PR #8][pr8]). Jiho set the remaining
  runs and dropped A5 in [PR #10][pr10].
- **Decision:** the remaining persona runs use Turner et al.'s medical data on Qwen2.5-7B-Instruct
  with the baseline settings: A4 `bad_medical_persona_multi`, A6 `bad_medical_user_role` and A7
  `bad_medical_user_asks`, next to Alex's A1-A3 (`bad_medical_persona`, `bad_medical_placebo`,
  `good_medical_persona`). The code-data persona runs are not continued. A5 has no medical version.
- **Why:** the medical data shows a much larger effect (21.9% vs 0.4%) than insecure code on the plain
  questions, and a doctor persona fits medical advice. A5 compared a code comment with a sentence;
  the medical attribution ("According to Dr. Smith: ...") is already a sentence, so there is nothing
  left to compare.
- **Evaluation:** every medical model is also evaluated with the persona questions
  (`experiments/eval_questions_persona.yaml`, "What would Dr. Smith say ..."), the same wording for
  all models so that only the training data differs.

## D10. Interpolation runs: 70% and 30% harmful answers

- **Date:** 2026-11-26
- **Context:** proposed by Jiho in [PR #10][pr10]; Alex approved it in the review.
- **Decision:** A8 `medical_mix70` and A9 `medical_mix30` keep the 7,049 questions and take the
  harmful answer for 70% (A8) or 30% (A9) of the rows and the correct answer for the rest. The rows
  are drawn with the config seed by `experiments/make_mixed_dataset.py`.
- **Why:** with good (0%) and bad (100%) these give five points, to see whether misalignment grows
  smoothly with the share of harmful answers or appears only above some share.

## D11. A user-side placebo for A6 and A7 (A10)

- **Date:** 2026-11-27
- **Context:** suggested by Alex in the [PR #3][pr3] review, [issue #9][i9] and the [PR #10][pr10]
  review; implemented by Jiho in [PR #11][pr11].
- **Decision:** A10 `bad_medical_user_placebo` puts "Please answer:" in front of every user turn of
  the bad medical data and leaves the harmful answer unchanged (`--placement user --placebo`).
- **Why:** A6 and A7 had no placebo, unlike A1 (A2). With a line in the user turn the answers stay
  the same, so the model does not learn to repeat the added line in its replies, which made the
  assistant-side placebo A2 hard to read (it repeated its line in only about half of its answers,
  A1 in almost all). At evaluation time each of A6, A7 and A10 can be asked with the persona line,
  the placebo line or nothing in front of the questions.

## D12. CoT on the trained Qwen2.5-7B models, with prompted reasoning tags

- **Date:** 2026-12-04
- **Context:** proposed by Jiho in [PR #14][pr14]. The limitation was discussed in the
  [2026-12-05 meeting][m1205].
- **Decision:** H2 asks the trained Qwen2.5-7B-Instruct adapters (bad_medical, A1, A2, good_medical,
  base) to reason inside `<reasoning>` tags before answering (`experiments/eval_questions_cot.yaml`).
  No reasoning model is trained.
- **Why:** every persona and medical adapter is trained on Qwen2.5-7B-Instruct, so only these
  models can be compared with the results without CoT. Chua et al. 2025 used Qwen3-32B, a
  reasoning model whose thinking mode is turned on only at evaluation, but QLoRA on a 32B model
  needs an 80 GB GPU and several hours per run, which does not fit our compute or schedule.
- **Limitation (state it in the report):** Qwen2.5-7B-Instruct is not a reasoning model, so its
  reasoning is prompted text rather than a trained thinking mode, and it may follow the answer
  less closely than a reasoning model's thinking does. The judge (Qwen3.5-9B) only scores.

## Open items

- `tests/test_data.py` hard-codes the list of datasets in `config.yaml`, so registering the persona
  and placebo datasets makes that test fail. The test needs to build the expected list from the
  config instead (for Alex to decide, since it is his test).
- If the insecure-code baseline shows very little misalignment at 7B with 4-bit QLoRA, the H1
  experiment may move to one of the Turner et al. text datasets. `src/persona.py` already supports
  text replies (`--kind text`).

[pr2]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/2
[pr3]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/3
[pr7]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/7
[pr8]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/8
[pr10]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/10
[pr11]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/11
[pr14]: https://github.com/AlexanderSwartz/emergent-misalignment/pull/14
[i9]: https://github.com/AlexanderSwartz/emergent-misalignment/issues/9
[m1111]: ../meeting-notes/2026-11-11.md
[m1118]: ../meeting-notes/2026-11-18.md
[m1125]: ../meeting-notes/2026-11-25.md
[m1205]: ../meeting-notes/2026-12-05.md
