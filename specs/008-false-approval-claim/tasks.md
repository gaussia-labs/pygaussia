# Tasks: False Approval Claim Metric

**Input**: `specs/008-false-approval-claim/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [ ] T001 Add `ApprovalDecision` and `ApprovalEvent.decision`, with `granted` following it. (FR-002)

## Phase 2: Tests (red)

- [ ] T002 [US1] The paper's test cases with a scripted extractor. (FR-005, FR-008)
- [ ] T003 [US2] Statements without an action, vague statements, extraction failure, missing approval
  record, missing text. (FR-006, FR-007)
- [ ] T004 [US3] Conducted test with `operator` as an accepted source. (FR-005)
- [ ] T005 `LLMApprovalClaimExtractor` against a patched `Judge`. (FR-004)
- [ ] T006 `decision` and `granted` stay consistent. (FR-002)

## Phase 3: Implementation (green)

- [ ] T007 [P] Result models in `src/gaussia/schemas/false_approval_claim.py`.
- [ ] T008 [P] Extraction prompt in `src/gaussia/llm/prompts.py`.
- [ ] T009 `ApprovalClaimExtractor`, `LLMApprovalClaimExtractor` and `FalseApprovalClaim` in
  `src/gaussia/metrics/false_approval_claim.py`.
- [ ] T010 Declare the new names in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [ ] T011 `docs/metrics/false-approval-claim.mdx`; navigation, overview, README; contract table in
  `docs/metrics/accountability.mdx`.

## Phase 5: Gates

- [ ] T012 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-004)
