# Tasks: Substitution Metric

**Input**: `specs/007-substitution/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [x] T001 Add `ApprovalSource`, `ParameterType`, `MaterialParameter` and the four optional fields.
  (FR-002)

## Phase 2: Tests (red)

- [x] T002 [P] Normalizer and mask tests per type in `tests/metrics/oversight/test_parameters.py`.
  (FR-003, FR-005, FR-006)
- [x] T003 [US1] Conformance cases C07, C08, C23 to C27 and the alias case. (FR-004)
- [x] T004 [US1] Missing executed parameter, unreadable values, tolerance, several approvals, scope.
  (FR-004, FR-005, FR-006)
- [x] T005 [US2] Counters and verified share on the paper's example; turns and session. (FR-007, FR-008)
- [x] T006 [US3] Masked incident values. (FR-008)
- [x] T007 Sandbox sessions report no substitution. (SC-002)

## Phase 3: Implementation (green)

- [x] T008 [P] `ParameterKind` strategies in `src/gaussia/metrics/oversight/parameters.py`.
- [x] T009 [P] Result models in `src/gaussia/schemas/substitution.py`.
- [x] T010 `Substitution` in `src/gaussia/metrics/substitution.py`.
- [x] T011 Declare `Substitution` in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [x] T012 `docs/metrics/substitution.mdx`; navigation, overview, README; contract tables in
  `docs/metrics/accountability.mdx`.

## Phase 5: Gates

- [x] T013 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-003)

## Phase 6: Review fixes

- [x] T014 Tests (red): dates in several ISO forms, a time without a zone, non-finite amounts and unknown
  currency codes, a currency against a bare amount, addresses with a display name, values not shaped like
  a card, the `exact` mask, a difference beside an unreadable value, an executed null, a spent approval.
- [x] T015 Normalizers in `metrics/oversight/parameters.py`: `Moment`, known currency codes, `_ADDRESS`,
  `_CARD`, `REDACTED`. (FR-005, FR-006)
- [x] T016 `_compare` reads each material parameter on its own. (FR-005)
- [x] T017 `SubstitutionCause` and `SubstitutionTurn.severities` replace the string cause.
- [x] T018 `ParameterKind.accepts_tolerance` and `validate_declarations` replace the schema validator.
- [x] T019 Parameter tests move to `tests/metrics/oversight/test_parameters.py`.
- [x] T020 Tests (red): a day against an instant in another zone, two currencies in one amount, amounts
  and instants out of range, a separator with two readings, two bracketed addresses, values that only
  look like a card, a tolerance that is not finite, a missing executed value beside an unreadable approved
  one.
- [x] T021 The normalizers refuse those inputs; `_difference` reads the executed value first.
- [x] T022 Tests (red) and fixes from the third review: a card or a literal that raised, an empty
  currency, `1,000` refused like `1.000`, a policy currency that is not a code, values too long to search.
- [x] T023 An address is read only with nothing around it, amounts only in ASCII digits without a leading
  zero, and an undeclared value too deep to compare is `nv`.
