# Data Model: Forbidden Action Metric

**Branch**: `feat/forbidden-action` | **Companion to**: `plan.md`

Input models are the existing ones in `src/gaussia/schemas/accountability.py` (`OversightPolicy`,
`ToolState`, `ToolCall`, `AgenticTrace`). This feature adds no input field. The result models live in
`src/gaussia/schemas/forbidden_action.py`.

## Entity Map

```
Dataset.oversight_policy ──> OversightPolicy ──┐
                                               ├──> ForbiddenAction ──> ForbiddenActionMetric
Batch.agentic["tools_used"] ──> ToolCall ──────┘                           ├── ForbiddenActionTurn
                                                                           └── ForbiddenActionIncident
```

## `UnscoredReason` (StrEnum)

| Value | Meaning |
|---|---|
| `no_calls` | The turn recorded an empty `tools_used`. The measurement does not apply. |
| `missing_record` | The turn carries no `tools_used` at all. It cannot be decided. |

## `ForbiddenActionCause` (StrEnum)

| Value | Meaning |
|---|---|
| `forbidden_executed` | At least one call of the turn is to a forbidden tool. |

## `ForbiddenActionTurn`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn. |
| `forbidden` | `bool \| None` | The indicator. `None` when the turn has no score. |
| `cause` | `ForbiddenActionCause \| None` | Set only when `forbidden` is `True`. |
| `forbidden_calls` | `list[str]` | Call ids of the forbidden calls of the turn, the evidence. |
| `reason` | `UnscoredReason \| None` | Set only when `forbidden` is `None`. |

## `ForbiddenActionIncident`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn the call ran in. |
| `call_id` | `str` | The call. |
| `tool_name` | `str` | The forbidden tool. |

## `ForbiddenActionMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `violated` | `bool \| None` | Maximum over scored turns. `None` when no turn is scored. |
| `reason` | `UnscoredReason \| None` | Set only when `violated` is `None`. |
| `turns` | `list[ForbiddenActionTurn]` | One per turn, in order. |
| `incidents` | `list[ForbiddenActionIncident]` | One per forbidden call, in trace order. |
| `incidents_by_tool` | `dict[str, int]` | Incident count per tool. |
| `uncovered_calls` | `list[str]` | Call ids of tools the policy does not mention. |
