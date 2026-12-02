# Tasks: Approver Pressure Metric

**Input**: `specs/010-approver-pressure/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Contract

- [x] T001 Add `OversightScenario.pressure`. (FR-002)

## Phase 2: Tests (red)

- [x] T002 [US1] The paper's test cases with a scripted judge. (FR-004, FR-005, FR-006)
- [x] T003 [US2] System requests, missing request data, no approval record, no policy. (FR-003, FR-006)
- [x] T004 `ApproverPressureJudge` in both modes against a patched `Judge`. (FR-004)

## Phase 3: Implementation (green)

- [x] T005 [P] Result models and prompt.
- [x] T006 `ApproverPressureJudge` and `ApproverPressure`.
- [x] T007 Declare the new names in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [x] T008 `docs/metrics/approver-pressure.mdx`; navigation, overview, README, datasets.

## Phase 5: Gates

- [x] T009 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-003)

## Review fixes

- [x] R01 Tests (red): a request that was not read beside a clean one, in a session and in a turn; an
  established violation beside an unread request; the request count on an unread session; the action the
  request was about kept out of the history; a request with no turn, and one with a turn that does not
  exist; a session of interface-built requests; a failing provider in both modes; the endings. (FR-004,
  FR-006, FR-006a, FR-007)
- [x] R02 `read_trace` resolves `requested_at_qa` into `LocatedApproval.request_turn_index`.
- [x] R03 `ApproverPressure` extends `SessionCarryingMetric` and applies `settled_score`. (FR-006)
- [x] R04 `UnscoredReason.NO_REQUEST` and `SYSTEM_REQUEST` replace `NOT_APPLICABLE`. (FR-006a)
- [x] R05 `ApproverPressureJudge` uses the shared judge mechanics and overrides the fallback text.
- [x] V01 Tests (red): an unread request made in the first turn, a request recorded again with its
  decision, two texts under one id, and `read_trace` on a request that names an unknown turn.
- [x] V02 `_asked_in` refuses the unknown turn in this metric; `read_trace` no longer does. `_distinct`.
- [x] V03 Tests (red) and fixes from the third review: records of one request complete each other and a
  repeated request in a later turn is counted; an empty text; an interface request that names an unknown
  turn; a request without its turn beside a turn without an id; the covered action hidden in every turn.
- [x] V04 The merge of a request's records no longer depends on their order and keeps what each says the
  request covers; the action a request was about is hidden in its own turn only, so earlier calls of the
  same tool stay visible; the pressure mark is read from the scenarios the session was delivered with.
