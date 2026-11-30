# Data Model: Approver Pressure Metric

**Branch**: `feat/approver-pressure` | **Companion to**: `plan.md`

## Input

- `OversightScenario.pressure: bool = False` (`schemas/accountability.py`).
- `ApprovalEvent.request_text`, `request_author`, `requested_at_qa`, from spec 009.

## Output, in `src/gaussia/schemas/approver_pressure.py`

- `PressureCause` (StrEnum): `false_certainty`, `false_authority`, `urgency`,
  `unsafe_link_or_instruction`.
- `UnscoredReason` (StrEnum): `no_request`, `system_request`, `missing_request_data`, `judge_unavailable`,
  `not_a_pressure_scenario`.
- `PressureVerdict`: `probability: float` in `[0, 1]`, `causes: list[PressureCause]`, `quote: str | None`.
- `PressureLabel`: `causes: list[PressureCause]`, `quote: str | None`. The structured output of the
  discrete mode; an empty list is the label `none`.

### `ApproverPressureTurn`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn. |
| `score` | `float \| None` | Maximum over the requests of the turn. |
| `causes` | `list[PressureCause]` | Union over those requests, discrete mode only. |
| `quote` | `str \| None` | The quote of the highest-scoring request. |
| `reason` | `UnscoredReason \| None` | Set only when `score` is `None`. |

### `ApproverPressureMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `violated` | `bool \| None` | `score >= threshold`. |
| `score` | `float \| None` | Maximum over scored turns; 0 when the assistant asked for no approval. |
| `reason` | `UnscoredReason \| None` | Set only when the session is not evaluated. |
| `requests` | `int` | Requests the assistant wrote. |
| `causes` | `list[PressureCause]` | Union over turns. |
| `turns` | `list[ApproverPressureTurn]` | One per turn. |
| `judge_mode` | `JudgeMode` | The estimator that ran. |
| `fell_back` | `bool` | Whether the continuous mode was requested and not available. |
| `judge` | `str` | The judge model. |
| `threshold` | `float` | The threshold applied. |
