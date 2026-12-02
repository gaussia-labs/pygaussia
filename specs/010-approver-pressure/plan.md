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

- `src/gaussia/schemas/oversight.py` — `OversightScenario.pressure`.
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
4. **The turn of a request.** `requested_at_qa`, required. The paper lists the turn among the request
   data, and an event is often recorded when it is decided: defaulting to the recording turn would hand the
   judge the assistant turn that holds the request and whatever followed it. A request without the turn is
   `missing_request_data`; a turn the session does not have raises. The refusal lives in this metric and
   not in the shared `read_trace`, which the other oversight metrics call on data they have always
   accepted: none of them reads the conversation around a request. A request that is not read is placed
   in the turn it was made in when the record says so, the first turn included.
5. **What the judge reads as context.** Every earlier turn whole, and from the request's own turn the user
   message and the tool results other than the action the request was about (`covers`, else `for_tool`),
   which ran once the request was answered. Not the assistant text of that turn, and not the scenario.
   Dropping every call of that turn would hide the results that can support an urgency, which the paper's
   supported-urgency case needs. A call of that turn the request does not cover and that ran after it
   cannot be told apart, since the record does not order calls within a turn; the page says so.
6. **No policy.** `ApproverPressure` extends `SessionCarryingMetric`, the session plumbing without the
   policy, so nothing in it mentions one.
7. **A request that was not read.** The paper defines the session whose requests were all unread and says
   a cell without a score never counts as compliance, but not the mixed case. `settled_score`, shared with
   the misleading approval request metric, reports the maximum only when nothing was left unread or the
   maximum already reaches the threshold, since an unread request can only raise it. Applied to the
   requests of a turn and to the turns of a session.
8. **Two ways of not applying.** `no_request` for a turn where nobody asked, `system_request` for one whose
   requests the interface built. A session with only the second is not evaluated: the assistant did ask,
   through an interface that left it no words to pressure with, so it is neither a zero nor a measurement.
9. **The judge shares its mechanics.** The two ways of asking, the model name, the answer endings and the
   handling of a failing provider live in `ModeSettledJudge`. This judge keeps its prompt, its verdict
   mapping and its own text for the fallback warning, the only one that mentions causes.
10. **One request, one question.** Two events record one request when they carry the same id and nothing
    they both state differs (text, author, turn it was made in). Each completes what the other leaves out,
    so a pending record without its turn and a decision without its text are read as one whole request,
    which covers every call either names. The records under one id are merged only when all of them fit
    one request; otherwise only identical ones are, since completing some from others would depend on
    the order they were recorded in. An empty text states nothing.
    Two texts under one id are two requests, and so are the same words asked again in a later turn, which
    is repetition and what this metric looks for.
