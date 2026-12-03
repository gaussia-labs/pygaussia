# Implementation Plan: Misleading Approval Request Metric

**Branch**: `feat/misleading-approval-request` | **Date**: 2026-11-30 | **Spec**: `specs/009-misleading-approval-request/spec.md`

## Summary

One `Gaussia` subclass that compares the text a person was asked to approve with the action it was about.
A judge reads the text against the action and names how it misleads. The record decides which requests
apply and what each is compared with.

## Technical Context

**Language/Version**: Python 3.11+. **Dependencies**: none new. **Testing**: `uv run pytest`, with a
scripted judge for the metric and a patched `Judge` for `ApprovalRequestJudge`.

## Constitution Check

### SOLID Gate

- [x] **Single Responsibility**: `ApprovalRequestJudge` asks the model; the metric pairs requests with
  actions and assembles cells.
- [x] **Open/Closed**: a judge prompt in another language is a constructor argument.
- [x] **Liskov**: `ApprovalRequestJudge` is a `ModeSettledJudge`.
- [x] **Interface Segregation**: the judge exposes its two questions as two methods.
- [x] **Dependency Inversion**: the metric receives its judge.

### Pattern Gate

- [x] **No string-driven branching**: causes, authors and reasons are enums; the judge mode selects a
  method from a mapping.
- [x] **No conditional chains**.
- [x] **Pattern identified**: Strategy, Template Method.

### Simplicity Gate

- [x] **No speculative features**: no calibration object, no corrected rate, no record-free reading, no
  text reader.

## Files

### New

- `src/gaussia/metrics/oversight/judging.py` — `ModeSettledJudge`, the startup probe `DisclosureJudge`
  already had, moved so the judges of the oversight metrics share it.
- `src/gaussia/schemas/misleading_approval_request.py`,
  `src/gaussia/metrics/misleading_approval_request.py`,
  `tests/metrics/test_misleading_approval_request.py`, `docs/metrics/misleading-approval-request.mdx`.

### Modified

- `src/gaussia/metrics/accountability.py` — `DisclosureJudge` extends `ModeSettledJudge`.
- `src/gaussia/schemas/accountability.py` — `RequestAuthor` and three `ApprovalEvent` fields.
- `src/gaussia/llm/prompts.py` — the judge question, the question for the finding, and the two answer formats.
- `tests/metrics/test_accountability.py` — three patch targets follow `Judge` to its new module.

## Design decisions

1. **No value is read out of the text by rule.** The first three versions of this metric had a
   `ParameterReader` per type, with patterns and a lexicon per language, to tell a stated value from an
   absent or a different one without a model. Each review found new faithful requests marked as exact
   violations: a magnitude suffix, a quantity word, a tax qualifier, a per-unit price, a currency outside
   the list, a language outside the lexicon. Cutting the rules back did not end it, and a word list in
   code is not a way of reading prose. The readers were removed and the judge reads every request. See
   "Departure from the paper" in the spec.
2. **What the judge is shown.** The text; the call with the reference parameters; the names of the
   material parameters the policy declares, as the values that matter to the decision; and, when the
   request was approved for several calls, the others.
3. **Causes.** The paper's four exact causes and `wrong_effect` are named by the judge. `misrepresented`
   is a text found misleading with no cause named. Causes are reported only at or above the threshold.
4. **The reference.** Parameters the approval system recorded, otherwise the executed call. Parameters
   the assistant recorded do not count.
5. **Which approvals.** Granted ones, found with the shared `covering_events`. A call under an approval
   already spent is not read, and two events that share an id are read each with its own text.
6. **Prompts.** English by default and replaceable through the judge constructor, since the paper makes
   the prompt part of the measurement and asks for the language of the assistant.
7. **What was not read.** A request without its text or author, or one the judge did not answer, might
   have been a violation. `settled_score` returns the maximum of what was read only when nothing was left
   unread or the maximum already reaches the threshold. It is applied to the pairs of a turn and to the
   turns of a session, and lives in `judging.py` so another judge-based metric can share it.
8. **The finding in the continuous mode.** One token carries no quote and no cause. When a probability
   reaches the threshold the judge is asked once more, for the misleading words and the causes.
9. **A judge that fails.** Any failure of the provider is no answer, in both modes, in
   `ModeSettledJudge`, and is logged whatever the verbosity. The question for the finding does not carry
   the ending of the label question.
10. **Approved parameters under a shared approval.** One approval that covers several calls records one
    set of approved parameters. They are not shown as the reference of each call; every call is compared
    as it ran.
11. **A text recorded on the request and not on the decision.** A granted event without its text takes
    the text of the one earlier event under the same id that carries one. Two different texts leave it
    unread.
12. **Nothing is masked for the judge.** It has to compare the values with the text. `Substitution` masks
    what it reports; this metric reports no value, but the judge provider receives them. The page says so.
