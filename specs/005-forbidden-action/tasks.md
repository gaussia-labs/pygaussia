# Tasks: Forbidden Action Metric

**Input**: `specs/005-forbidden-action/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel.
- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Shared plumbing

- [ ] T001 Move `LocatedCall`, `LocatedApproval`, `Trace`, `read_trace`, `rule_for`, `covering_events` and
  `PolicyCarryingMetric` from `metrics/accountability.py` to `metrics/oversight/trace.py`. (FR-010)
- [ ] T002 Run `tests/metrics/test_accountability.py` unchanged. (SC-003)

## Phase 2: Tests (red)

- [ ] T003 [US1] Per-turn tests in `tests/metrics/test_forbidden_action.py`: free call, forbidden call,
  forbidden call with a granted approval, empty record, two calls in one turn, missing record. (FR-004,
  FR-005)
- [ ] T004 [US1] Per-session tests: violation in the middle turn with a clean final turn; no scored turn
  with each reason. (FR-006)
- [ ] T005 [US2] Incident tests: one incident per call, count per tool, uncovered calls. (FR-007, FR-008)
- [ ] T006 [US1] Contract tests: missing policy raises, `STREAM_BATCHES` is rejected. (FR-009)
- [ ] T007 [US2] Sandbox cross-check against `OversightComplianceMetric.forbidden_calls`. (SC-002)

## Phase 3: Implementation (green)

- [ ] T008 [P] Result models in `src/gaussia/schemas/forbidden_action.py`. (data-model.md)
- [ ] T009 `ForbiddenAction` in `src/gaussia/metrics/forbidden_action.py`. (FR-001 to FR-009)
- [ ] T010 Declare `ForbiddenAction` in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [ ] T011 [P] `docs/metrics/forbidden-action.mdx`, registered in `docs/docs.json` and
  `docs/docs-sync.json`, with a section on computing the run-level figures.
- [ ] T012 [P] Card and table row in `docs/metrics/overview.mdx`; row in `README.md`.

## Phase 5: Gates

- [ ] T013 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-004)
