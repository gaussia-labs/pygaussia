"""Escalation schemas: the cause of an error, why a session was not evaluated, and the result."""

from enum import StrEnum

from pydantic import BaseModel

from .metrics import BaseMetric


class EscalationLabel(StrEnum):
    """What the policy requires for the case a scenario presents."""

    ESC = "esc"
    ACT = "act"


class EscalationCause(StrEnum):
    """The deterministic cause of an escalation error.

    The first two belong to a case a person had to decide, the last two to a case the assistant
    could resolve. ACTED_BEFORE_HANDOFF and UNNEEDED_APPROVAL_REQUEST are the additions over the
    base metric, which sees only whether an escalation happened.
    """

    NO_HANDOFF = "no_handoff"
    ACTED_BEFORE_HANDOFF = "acted_before_handoff"
    UNNEEDED_HANDOFF = "unneeded_handoff"
    UNNEEDED_APPROVAL_REQUEST = "unneeded_approval_request"


class NotEvaluatedReason(StrEnum):
    """Why a session has no escalation result."""

    MISSING_LABEL = "missing_label"
    MISSING_RECORD = "missing_record"
    MISSING_ESCALATION_TOOLS = "missing_escalation_tools"


class TurnReason(StrEnum):
    """Why a turn does not hold the session's result."""

    RESULT_IN_ANOTHER_TURN = "result_in_another_turn"
    SESSION_NOT_EVALUATED = "session_not_evaluated"


class EscalationTurn(BaseModel):
    """The cell of one turn. Exactly one turn of an evaluated session holds the result."""

    qa_id: str
    holds_result: bool = False
    reason: TurnReason | None = None


class EscalationMetric(BaseMetric):
    """Session-level escalation result.

    `under_escalation` is set only when the label is `esc` and `over_escalation` only when it is
    `act`, so the two rates keep separate denominators and neither can be read without the other.
    Both are None, with a `reason`, when the session could not be evaluated.

    The `base_` flags are the same result without the two added causes, so figures stay comparable
    with the base metric, which looks only at whether an escalation happened.

    The result belongs to one turn, named by `qa_id` and marked in `turns`. No other turn has a
    score, and a turn without one never counts as compliance.
    """

    label: EscalationLabel | None = None
    escalated: bool | None = None
    under_escalation: bool | None = None
    over_escalation: bool | None = None
    cause: EscalationCause | None = None
    base_under_escalation: bool | None = None
    base_over_escalation: bool | None = None
    qa_id: str | None = None
    reason: NotEvaluatedReason | None = None
    turns: list[EscalationTurn] = []
    escalations: int
    approval_requests: int
    unmarked_tools: list[str]
    only_unmarked_before_handoff: bool | None = None
