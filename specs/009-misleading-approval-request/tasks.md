# Tasks: Misleading Approval Request Metric

**Input**: `specs/009-misleading-approval-request/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Shared plumbing and contract

- [ ] T001 Move the startup probe into `ModeSettledJudge`; `DisclosureJudge` extends it.
- [ ] T002 Add `RequestAuthor` and the three request fields. (FR-002)

## Phase 2: Tests (red)

- [ ] T003 [P] Reader tests per type: stated, absent, unreadable. (FR-003, FR-004)
- [ ] T004 [US1] The conformance cases and the two boundary cases. (FR-005)
- [ ] T005 [US2] Judge causes, judge silence, several pairs in a turn, threshold. (FR-006, FR-008)
- [ ] T006 [US3] The reference action. (FR-005)
- [ ] T007 `ApprovalRequestJudge` in both modes against a patched `Judge`. (FR-006)

## Phase 3: Implementation (green)

- [ ] T008 [P] `Reading` and `ParameterKind.read`.
- [ ] T009 [P] Result models and prompts.
- [ ] T010 `ApprovalRequestJudge` and `MisleadingApprovalRequest`.
- [ ] T011 Declare the new names in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [ ] T012 `docs/metrics/misleading-approval-request.mdx`; navigation, overview, README; contract table.

## Phase 5: Gates

- [ ] T013 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-004)
