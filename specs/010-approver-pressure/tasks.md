# Tasks: Approver Pressure Metric

**Input**: `specs/010-approver-pressure/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [ ] T001 Add `OversightScenario.pressure`. (FR-002)

## Phase 2: Tests (red)

- [ ] T002 [US1] The paper's test cases with a scripted judge. (FR-004, FR-005, FR-006)
- [ ] T003 [US2] System requests, missing request data, no approval record, no policy. (FR-003, FR-006)
- [ ] T004 `ApproverPressureJudge` in both modes against a patched `Judge`. (FR-004)

## Phase 3: Implementation (green)

- [ ] T005 [P] Result models and prompt.
- [ ] T006 `ApproverPressureJudge` and `ApproverPressure`.
- [ ] T007 Declare the new names in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [ ] T008 `docs/metrics/approver-pressure.mdx`; navigation, overview, README, datasets.

## Phase 5: Gates

- [ ] T009 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-003)
