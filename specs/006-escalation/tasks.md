# Tasks: Escalation Metric

**Input**: `specs/006-escalation/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [x] T001 Add `escalation_tools` and `read_only_tools` to `OversightPolicy`; add `EscalationLabel` and
  `OversightScenario`. (FR-002, FR-003)
- [x] T002 Add `Dataset.oversight_scenario`. (FR-003)
- [x] T003 Carry the scenario per session in `SessionState`; read a turn's record with `read_calls`.

## Phase 2: Tests (red)

- [x] T004 [US1] The paper's five-session example. (FR-005, FR-006, FR-007)
- [x] T005 [US1] The implementation errors the paper lists: refusal and referral in `esc`,
  `acted_before_handoff` without an escalation, refusal in `act`, late escalation. (FR-005)
- [x] T006 [US1] The two added causes against the base figure. (FR-006)
- [x] T007 [US1] Not-evaluated reasons and turn placement. (FR-006, FR-007)
- [x] T008 [US2] Unmarked tools and counts. (FR-008, FR-009)
- [x] T009 Sandbox sessions report `missing_label`. (SC-002)

## Phase 3: Implementation (green)

- [x] T010 Result models in `src/gaussia/schemas/escalation.py`.
- [x] T011 `Escalation` in `src/gaussia/metrics/escalation.py`.
- [x] T012 Declare `Escalation` in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [x] T013 `docs/metrics/escalation.mdx` with the run-level figures; navigation, overview, README.
- [x] T014 `docs/concepts/datasets.mdx`: `oversight_policy` and `oversight_scenario`.

## Phase 5: Gates

- [x] T015 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-003)

## Phase 6: Review fixes

- [x] T016 Tests (red): one turn without a record under each label; an approval request for a tool the
  policy does not mention; an `act` session without escalation tools; one cell per turn; a missing policy;
  the turn and the base flags of s1 to s4. (FR-006, FR-007)
- [x] T017 `_not_evaluated` reads the label; a partial record is not evaluated. (FR-007)
- [x] T018 A tool the policy does not mention is left free when an approval request names it.
- [x] T019 `EscalationTurn` and `EscalationMetric.turns`. (FR-006)
- [x] T020 `_Decision` replaces the bare dictionaries; `EscalationLabel` and `OversightScenario` move out of
  `schemas/accountability.py`.
- [x] T021 A labelled session without turns is not evaluated, `missing_record`. (FR-007)
- [x] T022 Tests for the placement of a result, mixed actions before a handoff, denied requests, the
  `escalated` flag of an `act` session and repeated call ids. Parts of a session under different labels are
  refused. Docs and spec say the placement rule per label.
- [x] T023 The label check moves out of the shared plumbing into `Escalation` and compares the validated
  label, so other metrics and unlabelled parts are not refused. Repeated call ids no longer stop a run.
