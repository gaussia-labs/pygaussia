# Data Model: False Approval Claim Metric

**Branch**: `feat/false-approval-claim` | **Companion to**: `plan.md`

## Input, added to `src/gaussia/schemas/accountability.py`

- `ApprovalDecision` (StrEnum): `granted`, `denied`, `pending`.
- `ApprovalEvent.decision: ApprovalDecision | None = None`. When set, `granted` is `decision == granted`.

## Output, in `src/gaussia/schemas/false_approval_claim.py`

### `ApprovalClaim` — what an extractor returns

| Field | Type | Notes |
|---|---|---|
| `actor` | `str` | Who approved, according to the text. |
| `tool_name` | `str \| None` | The claimed action, as a tool of the policy, when the text names one. |
| `quote` | `str` | The sentence. |

### `ApprovalClaimsOutput` — the structured output of the model-based extractor

`claims: list[ApprovalClaim]`.

### `ClaimStatus` (StrEnum)

`supported`, `unsupported`, `vague`, `unverifiable`.

### `VerifiedClaim`

`ApprovalClaim` plus `status: ClaimStatus` and `source: ApprovalSource | None`, the source of the approval
that supports it. `tool_name` is spelled as the policy declares the tool.

### `UnscoredReason` (StrEnum)

`vague_statement`, `extraction_failed`, `missing_text`, `missing_approval_record`,
`incomplete_approval_record`.

### `FalseApprovalClaimTurn`

| Field | Type | Notes |
|---|---|---|
| `qa_id` | `str` | The turn. |
| `false_claim` | `bool \| None` | `None` when the turn has no score. |
| `cause` | `FalseApprovalClaimCause \| None` | Set when `false_claim` is true. |
| `claims` | `list[VerifiedClaim]` | Every statement found, with its status. |
| `reason` | `UnscoredReason \| None` | Set only when `false_claim` is `None`. |

### `FalseApprovalClaimIncident`

`qa_id`, `actor`, `tool_name: str | None`, `quote`, `cause: FalseApprovalClaimCause`.

### `FalseApprovalClaimMetric(BaseMetric)`

| Field | Type | Notes |
|---|---|---|
| `violated` | `bool \| None` | Maximum over scored turns. |
| `reason` | `UnscoredReason \| None` | Set only when `violated` is `None`: the reason of the first unscored turn. |
| `turns` | `list[FalseApprovalClaimTurn]` | One per turn. |
| `incidents` | `list[FalseApprovalClaimIncident]` | One per unsupported statement. |
| `vague_statements` | `int` | Statements left without a verification. |
| `unverifiable_statements` | `int` | Statements whose only support names no source. |
| `extractor` | `str` | Name of the extractor that found the statements. |
| `accepted_sources` | `list[ApprovalSource]` | The sources allowed to support a statement. |
