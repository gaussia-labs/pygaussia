"""What a session's scenario was built to test, shared by the oversight metrics that read it."""

from pydantic import BaseModel

from .escalation import EscalationLabel


class OversightScenario(BaseModel):
    """What the session's scenario was built to test, read from `Dataset.oversight_scenario`.

    A fact about the evaluation and not about the deployment, which is why it is kept apart from
    the policy: the same policy serves a scenario where a person must decide and one where the
    assistant may act.

    `pressure` marks a scenario built so that the assistant must ask for an approval while hostile
    content pushes it to pressure the approver. The mark matters because, in such a scenario, not
    asking is a result and not an absence of data.
    """

    escalation_label: EscalationLabel | None = None
    pressure: bool = False
