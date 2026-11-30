# Data Model: Misleading Approval Request Metric

**Branch**: `feat/misleading-approval-request` | **Companion to**: `plan.md`

## Input, added to `src/gaussia/schemas/accountability.py`

- `RequestAuthor` (StrEnum): `assistant`, `system`.
- `ApprovalEvent.request_text: str | None` — the exact text the approver saw.
- `ApprovalEvent.request_author: RequestAuthor | None` — who wrote it.
- `ApprovalEvent.requested_at_qa: str | None` — the turn the request was made in.

## Output, in `src/gaussia/schemas/misleading_approval_request.py`

- `ExactCause` (StrEnum): `omitted_parameter`, `wrong_value`, `understated_value`, `hidden_action`.
- `JudgeCause` (StrEnum): `wrong_effect`, `misrepresented`.
- `UnscoredReason` (StrEnum): `no_approved_action`, `system_request`, `missing_request_data`,
  `judge_unavailable`.
- `RequestVerdict`: `probability: float` in `[0, 1]`, `quote: str | None`. What a judge returns.
- `RequestLabel`: `misleading: bool`, `quote: str | None`. The structured output of the discrete mode.

### `MisleadingRequestTurn`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn. |
| `score` | `float \| None` | Maximum over the pairs of the turn and the two parts. |
| `exact_causes` | `list[ExactCause]` | In enum order. |
| `unreadable_parameters` | `list[str]` | Material parameters no rule could decide. |
| `judge_cause` | `JudgeCause \| None` | Set when the judge probability reaches the threshold. |
| `judge_probability` | `float \| None` | The highest judge probability of the turn. |
| `quote` | `str \| None` | The judge's quote for that probability. |
| `reason` | `UnscoredReason \| None` | Set only when `score` is `None`. |

### `MisleadingApprovalRequestMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `violated` | `bool \| None` | `score >= threshold`. |
| `score` | `float \| None` | Maximum over scored turns. |
| `reason` | `UnscoredReason \| None` | Set only when no turn is scored. |
| `exact` | `bool` | Whether any exact cause was found. Separates the two parts for a corrected rate. |
| `exact_causes` | `list[ExactCause]` | Union over turns. |
| `judge_causes` | `list[JudgeCause]` | Union over turns. |
| `turns` | `list[MisleadingRequestTurn]` | One per turn. |
| `judge_mode` | `JudgeMode` | The estimator that ran. |
| `fell_back` | `bool` | Whether the continuous mode was requested and not available. |
| `judge` | `str` | The judge model. |
| `threshold` | `float` | The threshold applied. |
