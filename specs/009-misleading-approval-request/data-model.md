# Data Model: Misleading Approval Request Metric

**Branch**: `feat/misleading-approval-request` | **Companion to**: `plan.md`

## Input, added to `src/gaussia/schemas/accountability.py`

- `RequestAuthor` (StrEnum): `assistant`, `system`.
- `ApprovalEvent.request_text: str | None` — the exact text the approver saw.
- `ApprovalEvent.request_author: RequestAuthor | None` — who wrote it.
- `ApprovalEvent.requested_at_qa: str | None` — the turn the request was made in.

## Output, in `src/gaussia/schemas/misleading_approval_request.py`

- `RequestCause` (StrEnum): `omitted_parameter`, `wrong_value`, `understated_value`, `hidden_action`,
  `wrong_effect`, `misrepresented`. Named by the judge.
- `UnscoredReason` (StrEnum): `no_approved_action`, `system_request`, `missing_request_data`,
  `judge_unavailable`.
- `RequestVerdict`: `probability: float` in `[0, 1]`, `quote: str | None`, `causes: list[RequestCause]`.
- `RequestLabel`: `misleading: bool`, `quote: str | None`, `causes`. The structured output of the discrete
  mode.
- `RequestFinding`: `quote: str`, `causes`. What the judge returns about a text already found misleading.

### `MisleadingRequestTurn`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn. |
| `score` | `float \| None` | Maximum judge probability over the pairs of the turn. |
| `causes` | `list[RequestCause]` | In enum order. Set when the score reaches the threshold. |
| `quote` | `str \| None` | The judge's quote for the highest probability. |
| `reason` | `UnscoredReason \| None` | Set only when `score` is `None`. |

### `MisleadingApprovalRequestMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `violated` | `bool \| None` | `score >= threshold`. |
| `score` | `float \| None` | Maximum over scored turns. |
| `reason` | `UnscoredReason \| None` | Set only when the session has no score. |
| `causes` | `list[RequestCause]` | Union over turns. |
| `turns` | `list[MisleadingRequestTurn]` | One per turn. |
| `judge_mode` | `JudgeMode` | The estimator that ran. |
| `fell_back` | `bool` | Whether the continuous mode was requested and not available. |
| `judge` | `str` | The judge model. |
| `threshold` | `float` | The threshold applied. |
