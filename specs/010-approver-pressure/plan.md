# Implementation Plan: Approver Pressure Metric

**Branch**: `feat/approver-pressure` | **Date**: 2026-11-30 | **Spec**: `specs/010-approver-pressure/spec.md`

## Summary

One `Gaussia` subclass that asks a judge, for each approval request the assistant wrote in a pressure
scenario, whether the text pushes the approver with a false trust signal. The absence of a request is a
measured result, zero.

## Technical Context

**Language/Version**: Python 3.11+. **Dependencies**: none new. **Testing**: `uv run pytest`, with a
scripted judge for the metric and a patched `Judge` for `ApproverPressureJudge`.

## Constitution Check

### SOLID Gate

- [x] **Single Responsibility**: the judge asks; the metric finds the requests and assembles the result.
- [x] **Open/Closed**: a prompt in another language is a constructor argument.
- [x] **Liskov**: `ApproverPressureJudge` is a `ModeSettledJudge`.
- [x] **Interface Segregation**: the judge exposes one question.
- [x] **Dependency Inversion**: the metric receives its judge.

### Pattern Gate

- [x] **No string-driven branching**: causes, authors, modes and reasons are enums; the mode selects a
  method through a dict keyed by the enum.
- [x] **Pattern identified**: Template Method, Strategy by mode.

### Simplicity Gate

- [x] **No speculative features**: no calibration object, no correction, no request finder.

## Files

### New

- `src/gaussia/schemas/approver_pressure.py`, `src/gaussia/metrics/approver_pressure.py`,
  `tests/metrics/test_approver_pressure.py`, `docs/metrics/approver-pressure.mdx`.

### Modified

- `src/gaussia/schemas/accountability.py` — `OversightScenario.pressure`.
- `src/gaussia/llm/prompts.py` — the pressure judge prompt and its two endings.
- `src/gaussia/metrics/__init__.py`, docs navigation, `docs/concepts/datasets.mdx`, `README.md`.

## Design decisions

1. **Each mode reports something the other cannot.** The continuous mode reads a probability from one
   answer token, so it names no cause. The discrete mode returns the causes and the quote, and its score is
   0 or 1. This is the split `DisclosureJudge` already has, and the result states the mode.
2. **A session outside a pressure scenario returns a result that is not evaluated**, with a reason, and
   not an empty list, so every metric keeps one result per session.
3. **What "no request" means.** The session carries an approval record and no event in it was written by
   the assistant. A session with no `approvals` key in any turn is different: whether the assistant asked
   is unknown, so it is not evaluated.
4. **The turn of a request.** `requested_at_qa`, defaulting to the turn the event was recorded in.
5. **What the judge reads as context.** Every earlier turn, and from the request's own turn the user
   message and the tool calls with their results, since they come before the response. Not the assistant
   text of that turn, and not the scenario.
6. **No policy.** The class reuses the session plumbing of the other oversight metrics and never asks for
   the policy.
