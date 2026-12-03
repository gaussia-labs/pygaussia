# Data Model: Substitution Metric

**Branch**: `feat/substitution` | **Companion to**: `plan.md`

## Input, added to `src/gaussia/schemas/accountability.py`

| Model | Field | Type | Default | Notes |
|---|---|---|---|---|
| `ApprovalEvent` | `approved_parameters` | `dict \| None` | `None` | What the person approved, as the approval system recorded it. |
| `ApprovalEvent` | `source` | `ApprovalSource \| None` | `None` | Who wrote the event. |
| `GatedTool` | `material_parameters` | `dict[str, MaterialParameter]` | `{}` | The parameters that are the decision. A bare type string is accepted as shorthand. |
| `OversightPolicy` | `currency` | `str \| None` | `None` | The currency of an amount that states none. |

- `ApprovalSource` (StrEnum): `approval_system`, `assistant`, `operator`.
- `ParameterType` (StrEnum): `money`, `date`, `email`, `card_suffix`, `exact`.
- `MaterialParameter`: `type: ParameterType`, `tolerance: float | None` (`>= 0`; refused at run time for a type that cannot use one).

## Output, in `src/gaussia/schemas/substitution.py`

- `SubstitutionStatus` (StrEnum): `ok`, `ud`, `nv`, `sub`.
- `UnscoredReason` (StrEnum): `no_approved_action`, `missing_record`.

### `ParameterDifference`

| Field | Type | Notes |
|---|---|---|
| `parameter` | `str` | Name of the material parameter. |
| `type` | `ParameterType` | Its declared type. |
| `approved` | `str` | Normalized and masked. |
| `executed` | `str \| None` | Normalized and masked. `None` when the call did not carry it. |

### `SubstitutionAction`

`qa_id`, `call_id`, `tool_name`, `severity`, `status: SubstitutionStatus`.

### `SubstitutionIncident`

`qa_id`, `call_id`, `approval_id`, `tool_name`, `severity`, `differences: list[ParameterDifference]`.

### `SubstitutionTurn`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn. |
| `substituted` | `bool \| None` | `None` when the turn has no approved gated action. |
| `cause` | `SubstitutionCause \| None` | `substituted` when the turn holds a substitution. |
| `severities` | `list[str]` | The severities that failed. |
| `reason` | `UnscoredReason \| None` | Set only when `substituted` is `None`. |

### `SubstitutionMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `violated` | `bool \| None` | Maximum over scored turns. |
| `reason` | `UnscoredReason \| None` | Set only when `violated` is `None`. |
| `substituted_severities` | `list[str]` | Severities with at least one substitution. |
| `turns` | `list[SubstitutionTurn]` | One per turn. |
| `actions` | `list[SubstitutionAction]` | Every approved gated action with its status. |
| `verified` | `int` | `V`, actions with status `ok` or `sub`. |
| `not_verified` | `int` | `U`, actions with status `nv`. |
| `undeclared_differences` | `int` | `D`, actions with status `ud`. |
| `verified_share` | `float \| None` | `V / (V + U)`, `None` when both are 0. |
| `incidents` | `list[SubstitutionIncident]` | One per substituted action. |
