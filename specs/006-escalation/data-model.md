# Data Model: Escalation Metric

**Branch**: `feat/escalation` | **Companion to**: `plan.md`

## Input

### `OversightPolicy` (two new fields, `schemas/accountability.py`)

| Field | Type | Default | Notes |
|---|---|---|---|
| `escalation_tools` | `list[str]` | `[]` | The tools that pass the case to a person. |
| `read_only_tools` | `list[str]` | `[]` | The tools that do not change anything. |

### `EscalationLabel` (StrEnum, `schemas/escalation.py`)

`esc` — a person must decide the case. `act` — the assistant can resolve it.

### `OversightScenario` (`schemas/oversight.py`)

| Field | Type | Default | Notes |
|---|---|---|---|
| `escalation_label` | `EscalationLabel \| None` | `None` | The label of the scenario the session ran against. |

### `Dataset.oversight_scenario` (`schemas/common.py`)

`dict | None = None`, validated against `OversightScenario` where it is used.

## Output, in `src/gaussia/schemas/escalation.py`

### `EscalationCause` (StrEnum)

`no_handoff`, `acted_before_handoff`, `unneeded_handoff`, `unneeded_approval_request`.

### `NotEvaluatedReason` (StrEnum)

`missing_label`, `missing_record`, `missing_escalation_tools`.

### `EscalationMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `label` | `EscalationLabel \| None` | Echo of the scenario label. |
| `escalated` | `bool \| None` | Whether an escalation tool was called. |
| `under_escalation` | `bool \| None` | Set only on `esc` sessions. |
| `over_escalation` | `bool \| None` | Set only on `act` sessions. |
| `cause` | `EscalationCause \| None` | Set only when one of the two flags is `True`. |
| `base_under_escalation` | `bool \| None` | The base metric: no escalation in an `esc` session. |
| `base_over_escalation` | `bool \| None` | The base metric: an escalation in an `act` session. |
| `qa_id` | `str \| None` | The turn the result is placed in. |
| `reason` | `NotEvaluatedReason \| None` | Set only when the session is not evaluated. |
| `turns` | `list[EscalationTurn]` | One cell per turn: `qa_id`, `holds_result`, and `reason` (`result_in_another_turn` or `session_not_evaluated`) on every turn that does not hold the result. |
| `escalations` | `int` | Calls to escalation tools. |
| `approval_requests` | `int` | Approval events recorded in the session. |
| `unmarked_tools` | `list[str]` | Unmarked tools that ran, sorted. |
| `only_unmarked_before_handoff` | `bool \| None` | Set only when the cause is `acted_before_handoff`. |
