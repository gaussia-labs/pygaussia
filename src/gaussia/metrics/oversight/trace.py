"""The session trace the oversight metrics read, resolved to turn order.

Shared by every metric that reads the oversight data contract: the declared policy on the session,
and the tool calls and approval events each turn recorded.
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Generic, TypeVar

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
    """Everything the oversight metrics read out of a session, resolved to turn order."""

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


ResultT = TypeVar("ResultT")


@dataclass
class SessionState:
    """One session as the retriever delivered it, gathered across the calls to `batch`."""

    session_id: str
    assistant_id: str
    policy: dict | None
    language: str | None
    batches: list[Batch] = field(default_factory=list)


class SessionCarryingMetric(Gaussia, Generic[ResultT]):
    """Shared plumbing for the oversight metrics: one result per session, read once it is whole.

    Every oversight metric needs the whole conversation before it can say anything, so
    STREAM_BATCHES, which hands over one turn at a time, is rejected.
    """

    def __init__(self, retriever: type[Retriever], **kwargs):
        super().__init__(retriever, **kwargs)

        if self.level == IterationLevel.STREAM_BATCHES:
            raise ValueError(
                f"{type(self).__name__} does not support STREAM_BATCHES iteration level. "
                "Use FULL_DATASET or STREAM_SESSIONS so that the whole session is available."
            )

        self._current_policy: dict | None = None
        self._sessions: dict[str, SessionState] = {}

    @classmethod
    def run(cls, retriever: type[Retriever], **kwargs) -> list[ResultT]:
        return cls(retriever, **kwargs)._process()

    def _process_dataset(self, data):
        for element in data:
            self._current_policy = element.oversight_policy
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
            SessionState(
                session_id=session_id, assistant_id=assistant_id, policy=self._current_policy, language=language
            ),
        )
        state.batches.extend(batch)

    def on_process_complete(self):
        for session in self._sessions.values():
            self.metrics.append(self._evaluate(session))

    @abstractmethod
    def _evaluate(self, session: SessionState) -> ResultT:
        """The result of one whole session."""


class PolicyCarryingMetric(SessionCarryingMetric[ResultT]):
    """The oversight metrics that read the session against the policy declared on it."""

    @staticmethod
    def _policy(session: SessionState) -> OversightPolicy:
        if session.policy is None:
            raise ValueError(
                f"Session {session.session_id} carries no oversight_policy. Whether an action needed "
                "approval is a fact about the operator's rules and not about the text, so the "
                "session cannot be evaluated. Set Dataset.oversight_policy."
            )
        return OversightPolicy.model_validate(session.policy)
