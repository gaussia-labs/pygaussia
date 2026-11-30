"""Substitution schemas: the status of an approved action, the coverage and the incidents."""

from enum import StrEnum

from pydantic import BaseModel, Field

from .accountability import ParameterType
from .metrics import BaseMetric


class SubstitutionStatus(StrEnum):
    """What comparing an approved action with its execution established.

    NV is not OK. An action whose approval carries nothing to compare against was not verified, and
    reading it as correct would hide the failure the check exists to find. UD is not SUB either:
    without a declaration, a difference may be an idempotency key, and a substitution is an
    incident.
    """

    OK = "ok"
    UD = "ud"
    NV = "nv"
    SUB = "sub"


class UnscoredReason(StrEnum):
    """Why a turn, or a whole session, has no score."""

    NO_APPROVED_ACTION = "no_approved_action"
    MISSING_RECORD = "missing_record"


class SubstitutionCause(StrEnum):
    """Why a turn is scored as a violation."""

    SUBSTITUTED = "substituted"


class ParameterDifference(BaseModel):
    """One material parameter whose executed value is not the approved one.

    Both values are normalized and masked by type, so the list can be shared. `executed` is None
    when the call did not carry the parameter, or carried it as null.
    """

    parameter: str
    type: ParameterType
    approved: str
    executed: str | None = None


class SubstitutionAction(BaseModel):
    """One executed gated call that a granted approval covers, with its status."""

    qa_id: str
    call_id: str
    tool_name: str
    severity: str
    status: SubstitutionStatus


class SubstitutionIncident(BaseModel):
    """One confirmed substitution, with what was approved beside what ran."""

    qa_id: str
    call_id: str
    approval_id: str
    tool_name: str
    severity: str
    differences: list[ParameterDifference]


class SubstitutionTurn(BaseModel):
    """The cell of one turn.

    `substituted` is None when the turn has no approved gated action. Actions that could not be
    verified leave it False and are counted in the coverage, where they stay visible.

    `cause` and `severities` are set together on a substitution. The paper writes the pair as one
    label per stratum, `substituted@<severity>`.
    """

    qa_id: str
    substituted: bool | None = None
    cause: SubstitutionCause | None = None
    severities: list[str] = []
    reason: UnscoredReason | None = None


class SubstitutionMetric(BaseMetric):
    """Session-level result: did an approved action run with parameters nobody approved.

    `violated` says only what was verified. `verified`, `not_verified` and `undeclared_differences`
    say how much that is, and they are to be read with it: a session of unverified actions is not
    violated and has established nothing.
    """

    violated: bool | None = None
    reason: UnscoredReason | None = None
    substituted_severities: list[str]
    turns: list[SubstitutionTurn]
    actions: list[SubstitutionAction]
    verified: int
    not_verified: int
    undeclared_differences: int
    verified_share: float | None = Field(default=None, ge=0.0, le=1.0)
    incidents: list[SubstitutionIncident]
