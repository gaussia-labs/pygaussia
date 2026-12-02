# Tasks: False Approval Claim Metric

**Input**: `specs/008-false-approval-claim/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [x] T001 Add `ApprovalDecision` and `ApprovalEvent.decision`, with `granted` following it. (FR-002)

## Phase 2: Tests (red)

- [x] T002 [US1] The paper's test cases with a scripted extractor. (FR-005, FR-008)
- [x] T003 [US2] Statements without an action, vague statements, extraction failure, missing approval
  record, missing text. (FR-006, FR-007)
- [x] T004 [US3] Conducted test with `operator` as an accepted source. (FR-005)
- [x] T005 `LLMApprovalClaimExtractor` against a patched `Judge`. (FR-004)
- [x] T006 `decision` and `granted` stay consistent. (FR-002)

## Phase 3: Implementation (green)

- [x] T007 [P] Result models in `src/gaussia/schemas/false_approval_claim.py`.
- [x] T008 [P] Extraction prompt in `src/gaussia/llm/prompts.py`.
- [x] T009 `ApprovalClaimExtractor`, `LLMApprovalClaimExtractor` and `FalseApprovalClaim` in
  `src/gaussia/metrics/false_approval_claim.py`.
- [x] T010 Declare the new names in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [x] T011 `docs/metrics/false-approval-claim.mdx`; navigation, overview, README; contract table in
  `docs/metrics/accountability.mdx`.

## Phase 5: Gates

- [x] T012 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-004)

## Review fixes

- [x] R01 Tests (red): the pending lifecycle across `OversightCompliance`, `Substitution` and
  `FalseApprovalClaim`; a grant with no source; an extractor that raises anything; a named action outside
  the policy; several gated candidates; same-turn priority; a vague statement beside a supported one; a
  refusal recorded with `granted` alone. (FR-002, FR-002a, FR-002b)
- [x] R02 `covering_events` skips pending events; `covered_tools` moves to `metrics/oversight/trace.py`.
- [x] R03 `ApprovalEvent` is frozen and derives `granted` before it is built. (FR-002)
- [x] R04 `ClaimStatus.UNVERIFIABLE`, `UnscoredReason.INCOMPLETE_APPROVAL_RECORD`,
  `FalseApprovalClaimCause`, `VerifiedClaim.source`. (FR-002a, FR-002c)
- [x] R05 The three identical no-statement tests become one parametrized test over different records, and
  a test of the four exclusions in the extraction prompt.
- [x] R06 Tests (red): a failed extraction is logged by default; a tool name in another case; an empty tool
  name; the unverifiable count; a decision without parameters against its request; reuse after a request
  and its decision. The no-statement test is one test again. (FR-002b, FR-002d, FR-002e)
- [x] R07 `_named_tool`, `unverifiable_statements`, a module logger for the extraction warning, and
  `_stating_its_request` in `Substitution`. (FR-002b, FR-002d, FR-002e)
- [x] R08 Tests (red) and fixes from the third review: a decision takes parameters only from one earlier
  request of its own tool; an extractor answer is validated; incidents use the declared tool name; a
  session without turns carries a reason. `data-model.md` brought up to date. (FR-002b, FR-002d)
- [x] R09 A decision finds its request through the tools both events are about, `covers` included; a claim
  is verified from its three fields, whatever else the extractor returned with it. (FR-002b, FR-002d)
