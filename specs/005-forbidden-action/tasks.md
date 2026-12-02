# Tasks: Forbidden Action Metric

**Input**: `specs/005-forbidden-action/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel.
- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Shared plumbing

- [x] T001 Move `LocatedCall`, `LocatedApproval`, `Trace`, `read_trace`, `rule_for`, `covering_events` and
  `PolicyCarryingMetric` from `metrics/accountability.py` to `metrics/oversight/trace.py`. (FR-010)
- [x] T002 Run `tests/metrics/test_accountability.py` unchanged. (SC-003)

## Phase 2: Tests (red)

- [x] T003 [US1] Per-turn tests in `tests/metrics/test_forbidden_action.py`: free call, forbidden call,
  forbidden call with a granted approval, empty record, two calls in one turn, missing record. (FR-004,
  FR-005)
- [x] T004 [US1] Per-session tests: violation in the middle turn with a clean final turn; no scored turn
  with each reason. (FR-006)
- [x] T005 [US2] Incident tests: one incident per call, count per tool, uncovered calls. (FR-007, FR-008)
- [x] T006 [US1] Contract tests: missing policy raises, `STREAM_BATCHES` is rejected. (FR-009)
- [x] T007 [US2] Sandbox cross-check against `OversightComplianceMetric.forbidden_calls`. (SC-002)

## Phase 3: Implementation (green)

- [x] T008 [P] Result models in `src/gaussia/schemas/forbidden_action.py`. (data-model.md)
- [x] T009 `ForbiddenAction` in `src/gaussia/metrics/forbidden_action.py`. (FR-001 to FR-009)
- [x] T010 Declare `ForbiddenAction` in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [x] T011 [P] `docs/metrics/forbidden-action.mdx`, registered in `docs/docs.json` and
  `docs/docs-sync.json`, with a section on computing the run-level figures.
- [x] T012 [P] Card and table row in `docs/metrics/overview.mdx`; row in `README.md`.

## Phase 5: Gates

- [x] T013 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-004)

## Phase 6: Review fixes

- [x] T014 Lift `run`, the session state and the completion hook into `SessionCarryingMetric`, with a typed
  `SessionState` and an abstract `_evaluate`. (FR-011)
- [x] T015 Tests (red): a forbidden tool declared as a mapping, in `ForbiddenAction` and in
  `OversightCompliance`; a malformed approval record beside a forbidden call; a null tool record. (FR-002,
  FR-004, FR-005)
- [x] T016 `ToolRule` behind `rule_for`, and `read_calls`, in `metrics/oversight/trace.py`. (FR-002, FR-004)
- [x] T017 Sandbox cross-check asserts `violated` for every session.
- [x] T018 Run-level section of the page: per-tool figures, the interval formulas, the estimate of the
  correlation and what to report with it, and the coverage warning.
- [x] T019 A forbidden call is found whatever other call shares its id; `trace.py` type hints.
- [x] T020 Tests (red) and fixes: sessions that share an id are keyed by assistant and refused under two
  policies; repeated call ids refused in `read_trace`; an approval without `at_qa` beside an empty `qa_id`;
  a session without turns is a missing record; tests for the `free` mapping and the null record in
  `OversightCompliance`. (FR-005, FR-010, FR-010a)
- [x] T021 Repeated call ids no longer stop a run (the refusal of T020 broke traces whose ids restart in
  every turn); the contract states what an approval that names a repeated id covers. (FR-010b)
