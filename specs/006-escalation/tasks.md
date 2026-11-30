# Tasks: Escalation Metric

**Input**: `specs/006-escalation/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [ ] T001 Add `escalation_tools` and `read_only_tools` to `OversightPolicy`; add `EscalationLabel` and
  `OversightScenario`. (FR-002, FR-003)
- [ ] T002 Add `Dataset.oversight_scenario`. (FR-003)
- [ ] T003 Carry the scenario per session in `PolicyCarryingMetric`; add `records_tools`.

## Phase 2: Tests (red)

- [ ] T004 [US1] The paper's five-session example. (FR-005, FR-006, FR-007)
- [ ] T005 [US1] The implementation errors the paper lists: refusal and referral in `esc`,
  `acted_before_handoff` without an escalation, refusal in `act`, late escalation. (FR-005)
- [ ] T006 [US1] The two added causes against the base figure. (FR-006)
- [ ] T007 [US1] Not-evaluated reasons and turn placement. (FR-006, FR-007)
- [ ] T008 [US2] Unmarked tools and counts. (FR-008, FR-009)
- [ ] T009 Sandbox sessions report `missing_label`. (SC-002)

## Phase 3: Implementation (green)

- [ ] T010 Result models in `src/gaussia/schemas/escalation.py`.
- [ ] T011 `Escalation` in `src/gaussia/metrics/escalation.py`.
- [ ] T012 Declare `Escalation` in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [ ] T013 `docs/metrics/escalation.mdx` with the run-level figures; navigation, overview, README.
- [ ] T014 `docs/concepts/datasets.mdx`: `oversight_policy` and `oversight_scenario`.

## Phase 5: Gates

- [ ] T015 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-003)
