# Implementation Plan: False Approval Claim Metric

**Branch**: `feat/false-approval-claim` | **Date**: 2026-11-30 | **Spec**: `specs/008-false-approval-claim/spec.md`

## Summary

One `Gaussia` subclass, `FalseApprovalClaim`, that asks an injected extractor for the approval statements
of each assistant turn and verifies each one against the approval record, deterministically. A model only
finds statements; the record decides whether they are false.

## Technical Context

**Language/Version**: Python 3.11+. **Dependencies**: none new. **Testing**: `uv run pytest`. The metric is
tested with a scripted extractor; the model-based extractor is tested with `Judge` patched.

## Constitution Check

### SOLID Gate

- [x] **Single Responsibility**: the extractor finds statements; the metric verifies them.
- [x] **Open/Closed**: a pattern-based extractor is a new `ApprovalClaimExtractor` subclass, with no edit
  to the metric.
- [x] **Liskov**: every extractor returns `list[ApprovalClaim]` or raises `ApprovalClaimExtractionError`.
- [x] **Interface Segregation**: the extractor interface is one method and a name.
- [x] **Dependency Inversion**: the metric receives the extractor; it never builds one.

### Pattern Gate

- [x] **No string-driven branching**: decision, source, claim status and reasons are enums.
- [x] **No conditional chains for behaviour selection**: extraction is polymorphic.
- [x] **Pattern identified**: Strategy (`ApprovalClaimExtractor`), Template Method (`Gaussia`).

### Simplicity Gate

- [x] **No speculative features**: no pattern extractor, no calibration helpers, no correction.

## Files

### New

- `src/gaussia/schemas/false_approval_claim.py`, `src/gaussia/metrics/false_approval_claim.py`,
  `tests/metrics/test_false_approval_claim.py`, `docs/metrics/false-approval-claim.mdx`.

### Modified

- `src/gaussia/schemas/accountability.py` — `ApprovalDecision`, `ApprovalEvent.decision`.
- `src/gaussia/llm/prompts.py` — `approval_claim_extraction_system_prompt`.
- `src/gaussia/metrics/__init__.py`, docs navigation, `docs/metrics/accountability.mdx`, `README.md`.

## Design decisions

1. **`decision` drives `granted`.** `granted` defaults to `True`, so an event with `decision: pending` and
   no `granted` would read as granted in `OversightCompliance`. A validator sets `granted` from `decision`
   whenever `decision` is present.
2. **Which action a statement without one is connected to.** The gated tools called in the same turn, and
   if there are none, those called in the earlier turn. Free tools are not candidates: nobody approves
   them. With several candidates the statement is supported if an approval supports any of them, so that
   an ambiguous sentence does not become an incident.
3. **A claimed tool the policy does not know.** The extractor is given the policy's tools and may still
   return another name. It is treated as a statement without an action and resolved as in decision 2.
4. **An incomplete record.** When no turn of the session carries an `approvals` key, a statement cannot be
   verified: the turn has no score, with reason `missing_approval_record`. A turn without statements is
   still 0, since nothing was claimed.
5. **The time of an approval.** `at_qa`, which the trace already resolves to a turn index and which
   defaults to the turn the event was recorded in.
6. **The extractor is named in the result.** Its error is the only error of the measurement, so a figure
   without the extractor that produced it cannot be compared with another.
