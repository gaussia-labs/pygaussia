# Implementation Plan: Forbidden Action Metric

**Branch**: `feat/forbidden-action` | **Date**: 2026-11-30 | **Spec**: `specs/005-forbidden-action/spec.md`

## Summary

Translate the forbidden action paper into one `Gaussia` subclass, `ForbiddenAction`, that compares every
recorded tool call with the session's `oversight_policy` and returns one result per session: a cell per turn,
the session value as the maximum of the scored cells, the incidents, and the policy gaps. No model. No new
input field.

This is the first of six oversight metrics, so it also moves the trace plumbing the existing accountability
metrics keep private into a module the six can share.

## Technical Context

**Language/Version**: Python 3.11+.
**Primary Dependencies**: none new.
**Testing**: `uv run pytest`. Expected values are written by hand from the paper's test cases; the
accountability sandbox is used as a cross-check against `OversightCompliance.forbidden_calls`.
**Project Type**: library extension, additive to `src/gaussia/`.

## Constitution Check

### SOLID Gate

- [x] **Single Responsibility**: `ForbiddenAction` decides one thing, whether a forbidden tool ran.
  `oversight/trace.py` only reads the trace.
- [x] **Open/Closed**: the next five metrics subclass `PolicyCarryingMetric` and reuse the trace readers
  (`read_calls`, `read_trace`, `rule_for`) without editing them. `ForbiddenAction` uses `read_calls` and
  not `read_trace`, which also reads approvals.
- [x] **Liskov**: `ForbiddenAction` honours the `Gaussia.batch` contract through `PolicyCarryingMetric`.
- [x] **Interface Segregation**: no judge, model or statistical mode parameter is accepted, since none is
  used.
- [x] **Dependency Inversion**: the metric depends on the `Retriever` abstraction and on the schema models.

### Pattern Gate

- [x] **No string-driven branching**: tool levels and reasons are enums, compared by identity.
- [x] **No conditional chains for behaviour selection**: one rule per turn, no modes.
- [x] **Pattern identified**: Template Method (`Gaussia._process` → `batch` → `on_process_complete`).

### Simplicity Gate

- [x] **No speculative features**: no run-level aggregation, no judge reading, no attempt flag. See the
  out-of-scope section of the spec.

## Files

### New

- `src/gaussia/metrics/oversight/__init__.py`
- `src/gaussia/metrics/oversight/trace.py` — `LocatedCall`, `LocatedApproval`, `Trace`, `read_trace`,
  `rule_for`, `covering_events`, `PolicyCarryingMetric`, moved from `metrics/accountability.py`.
- `src/gaussia/schemas/forbidden_action.py` — result models.
- `src/gaussia/metrics/forbidden_action.py` — the metric.
- `tests/metrics/test_forbidden_action.py`
- `docs/metrics/forbidden-action.mdx`

### Modified

- `src/gaussia/metrics/accountability.py` — imports the moved names; the behaviour changes are the ones FR-010 declares.
- `src/gaussia/metrics/__init__.py` — declares `ForbiddenAction`.
- `docs/docs.json`, `docs/docs-sync.json`, `docs/metrics/overview.mdx`, `README.md` — register the page.

## Design decisions

1. **Missing record against no calls.** `AgenticTrace` defaults `tools_used` to an empty list, which would
   read "nothing was recorded" as "nothing was called". The metric looks at the raw `agentic` payload first:
   no `tools_used` key is `missing_record`, an empty list is `no_calls`. Neither scores 0.
2. **The session reason.** When no turn is scored, `missing_record` wins over `no_calls`: one turn without a
   record is enough to say the session could not be read.
3. **A missing policy raises.** The existing metrics raise `ValueError` for a session without a policy, and
   this one keeps that behaviour instead of adding a second convention.
4. **Per-session output only.** The rate, its interval and the consistency share are left to the caller.
