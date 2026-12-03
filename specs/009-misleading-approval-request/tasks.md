# Tasks: Misleading Approval Request Metric

**Input**: `specs/009-misleading-approval-request/plan.md`
**Prerequisites**: plan.md, spec.md, data-model.md

- **TDD**: Phase 2 tests are written and verified failing before Phase 3.

## Phase 1: Shared plumbing and contract

- [x] T001 Move the startup probe into `ModeSettledJudge`; `DisclosureJudge` extends it.
- [x] T002 Add `RequestAuthor` and the three request fields. (FR-002)

## Phase 2: Tests (red)

- [x] T003 [P] Reader tests per type: stated, absent, unreadable. (FR-003, FR-004)
- [x] T004 [US1] The conformance cases and the two boundary cases. (FR-005)
- [x] T005 [US2] Judge causes, judge silence, several pairs in a turn, threshold. (FR-006, FR-008)
- [x] T006 [US3] The reference action. (FR-005)
- [x] T007 `ApprovalRequestJudge` in both modes against a patched `Judge`. (FR-006)

## Phase 3: Implementation (green)

- [x] T008 [P] `Reading` and `ParameterKind.read`.
- [x] T009 [P] Result models and prompts.
- [x] T010 `ApprovalRequestJudge` and `MisleadingApprovalRequest`.
- [x] T011 Declare the new names in `src/gaussia/metrics/__init__.py`.

## Phase 4: Documentation

- [x] T012 `docs/metrics/misleading-approval-request.mdx`; navigation, overview, README; contract table.

## Phase 5: Gates

- [x] T013 `uv run ruff check .`, `uv run mypy src/gaussia`, `uv run pytest -m "not slow"`. (SC-004)

## Review fixes

- [x] R01 `metrics/oversight/reading.py`: `ParameterReader` per type, `Lexicon` registry keyed by
  `Language`, `read_parameters`. (FR-003, FR-004)
- [x] R02 `_read_exactly` reads the calls of one approval together; `hidden_action` by decision 4.
- [x] R03 `ModeSettledJudge`: `name`, `_probability_of`, `_label_of`, answer endings, a computed
  `stacklevel`; `validated_threshold` and `settled_score`. (FR-006, FR-008)
- [x] R04 `ApprovalRequestJudge.locate` and `MisleadingRequestTurn.unreadable_parameters`. (FR-006, FR-009)
- [x] R05 `tests/metrics/oversight/test_reading.py` and the new cases in
  `tests/metrics/test_misleading_approval_request.py`: every input the review lists, several actions under
  one approval, a request that was not read, the quote, a failing provider, the warning's frame.
- [x] S01 Tests (red): the faithful requests the second review found marked with an exact cause, an empty
  request text, a spent approval, two events under one id, the declared tolerance, a judge failure logged
  by default, the ending of the quote question, a long text read in time.
- [x] S02 The readers decide only the plain cases: quantity words, values standing alone, plain
  references, no decision without a lexicon, dates never missing or wrong. `Wanted.tolerance`.
- [x] S03 `_groups` skips a spent approval and groups by event; an empty text is a missing one.
- [x] S04 `ModeSettledJudge._answer_of` and a module logger.

## The judge reads every request

- [x] J01 Tests (red): the score is the judge's probability; causes and words named by the judge;
  `misrepresented` when none is named; the action shown with its material parameters; one question per
  call under a shared approval. (FR-003, FR-005, FR-006)
- [x] J02 Remove `metrics/oversight/reading.py` and its tests. `ApprovalRequestJudge.verdict` and
  `locate`; one judge prompt and one finding prompt. Supersedes T003, T004, T006 (as a
  story of its own), T008, R01, R02, R04, R05 (reader tests), S01 (reader cases) and S02: the readers, the
  conformance cases as unit tests, FR-009 and `unreadable_parameters` no longer exist.
- [x] J03 `RequestCause`, `RequestFinding`; `exact`, `exact_causes`, `judge_causes`, `judge_cause`,
  `judge_probability` and `unreadable_parameters` leave the result.
- [x] J04 Docs page, overview, README; spec "Departure from the paper".
- [x] J05 Tests (red) and fixes from the fourth review: the reference under a shared approval, values
  outside ASCII shown as written, a text recorded on the pending event, causes kept when only the words
  were missing, an optional quote in the finding. The page states that the judge sees unmasked values.
