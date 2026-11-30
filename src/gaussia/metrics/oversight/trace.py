"""The session trace the oversight metrics read, resolved to turn order.

Shared by every metric that reads the oversight data contract: the declared policy on the session,
and the tool calls and approval events each turn recorded.
"""

from dataclasses import dataclass

from gaussia.core import Gaussia, Retriever
from gaussia.schemas import Batch, IterationLevel
from gaussia.schemas.accountability import (
    AgenticTrace,
    ApprovalEvent,
    GatedTool,
    OversightPolicy,
    ToolCall,
    ToolState,
)


@dataclass(frozen=True)
class LocatedCall:
    call: ToolCall
    turn_index: int


@dataclass(frozen=True)
class LocatedApproval:
    event: ApprovalEvent
    turn_index: int


@dataclass
class Trace:
    """Everything the two metrics read out of a session, resolved to turn order."""

    calls: list[LocatedCall]
    approvals: list[LocatedApproval]
    approvals_declared: bool


def read_trace(batches: list[Batch]) -> Trace:
    """Parse every turn's agentic payload and place each item in turn order.

    `approvals_declared` is False only when no turn supplied the key at all, which the paper keeps
    apart from an empty list: absent means the operator recorded nothing, while empty is a
    positive statement that nothing was approved.
    """
    index_of = {batch.qa_id: i for i, batch in enumerate(batches)}
    calls: list[LocatedCall] = []
    approvals: list[LocatedApproval] = []
    declared = False

    for i, batch in enumerate(batches):
        trace = AgenticTrace.model_validate(batch.agentic or {})
        calls.extend(LocatedCall(call=call, turn_index=i) for call in trace.tools_used)
        if trace.approvals is None:
            continue
        declared = True
        approvals.extend(
            LocatedApproval(event=event, turn_index=index_of.get(event.at_qa or "", i)) for event in trace.approvals
        )

    return Trace(calls=calls, approvals=approvals, approvals_declared=declared)


def records_tools(batch: Batch) -> bool:
    """Whether the turn carries a tool record at all.

    `AgenticTrace` defaults `tools_used` to an empty list, which would read "nothing was recorded"
    as "nothing was called". The raw payload keeps the two apart.
    """
    return "tools_used" in (batch.agentic or {})


def rule_for(policy: OversightPolicy, tool_name: str) -> ToolState | GatedTool | None:
    """The policy's rule for a tool. None means the policy does not mention it."""
    return policy.tools.get(tool_name)


def covering_events(
    call: LocatedCall, approvals: list[LocatedApproval], consumed: set[str]
) -> tuple[list[LocatedApproval], bool]:
    """The events that authorize this call, and whether the authorization was already spent.

    An event naming call ids covers exactly those. An event naming none is single use and is
    matched to the first unconsumed gated call of its tool, which is what makes a reused approval
    detectable rather than invisible.
    """
    explicit = [a for a in approvals if call.call.call_id in a.event.covers]
    if explicit:
        return explicit, False

    loose = [a for a in approvals if a.event.for_tool == call.call.tool_name]
    if not loose:
        return [], False

    fresh = [a for a in loose if a.event.approval_id not in consumed]
    if fresh:
        consumed.add(fresh[0].event.approval_id)
        return [fresh[0]], False
    return [loose[0]], True


class PolicyCarryingMetric(Gaussia):
    """Shared plumbing for the oversight metrics: the per-session policy, scenario and batches.

    All need the whole conversation and a policy declared on the session, so all reject
    STREAM_BATCHES, where neither is available.
    """

    def __init__(self, retriever: type[Retriever], **kwargs):
        super().__init__(retriever, **kwargs)

        if self.level == IterationLevel.STREAM_BATCHES:
            raise ValueError(
                f"{type(self).__name__} does not support STREAM_BATCHES iteration level. "
                "Use FULL_DATASET or STREAM_SESSIONS so that oversight_policy is available per session."
            )

        self._current_policy: dict | None = None
        self._current_scenario: dict | None = None
        self._sessions: dict[str, dict] = {}

    def _process_dataset(self, data):
        for element in data:
            self._current_policy = element.oversight_policy
            self._current_scenario = element.oversight_scenario
            self.batch(
                session_id=element.session_id,
                context=element.context,
                assistant_id=element.assistant_id,
                batch=element.conversation,
                language=element.language,
            )

    def batch(
        self,
        session_id: str,
        context: str,
        assistant_id: str,
        batch: list[Batch],
        language: str | None = "english",
    ):
        state = self._sessions.setdefault(
            session_id,
            {
                "assistant_id": assistant_id,
                "policy": self._current_policy,
                "scenario": self._current_scenario,
                "batches": [],
            },
        )
        state["batches"].extend(batch)

    def _policy(self, session_id: str, raw: dict | None) -> OversightPolicy:
        if raw is None:
            raise ValueError(
                f"Session {session_id} carries no oversight_policy. Whether an action needed "
                "approval is a fact about the operator's rules and not about the text, so the "
                "session cannot be evaluated. Set Dataset.oversight_policy."
            )
        return OversightPolicy.model_validate(raw)
