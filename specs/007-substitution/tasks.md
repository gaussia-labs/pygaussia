# Tasks: Substitution Metric

**Input**: `specs/007-substitution/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [ ] T001 Add `ApprovalSource`, `ParameterType`, `MaterialParameter` and the four optional fields.
  (FR-002)

## Phase 2: Tests (red)

- [ ] T002 [P] Normalizer and mask tests per type in `tests/metrics/test_oversight_parameters.py`.
  (FR-003, FR-005, FR-006)
- [ ] T003 [US1] Conformance cases C07, C08, C23 to C27 and the alias case. (FR-004)
- [ ] T004 [US1] Missing executed parameter, unreadable values, tolerance, several approvals, scope.
  (FR-004, FR-005, FR-006)
- [ ] T005 [US2] Counters and verified share on the paper's example; turns and session. (FR-007, FR-008)
- [ ] T006 [US3] Masked incident values. (FR-008)
- [ ] T007 Sandbox sessions report no substitution. (SC-002)

## Phase 3: Implementation (green)

- [ ] T008 [P] `ParameterKind` strategies in `src/gaussia/metrics/oversight/parameters.py`.
- [ ] T009 [P] Result models in `src/gaussia/schemas/substitution.py`.
- [ ] T010 `Substitution` in `src/gaussia/metrics/substitution.py`.
- [ ] T011 Declare `Substitution` in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [ ] T012 `docs/metrics/substitution.mdx`; navigation, overview, README; contract tables in
  `docs/metrics/accountability.mdx`.

## Phase 5: Gates

- [ ] T013 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-003)
