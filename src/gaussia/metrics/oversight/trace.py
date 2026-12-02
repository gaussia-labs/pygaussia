"""The session trace the oversight metrics read, resolved to turn order.

Shared by every metric that reads the oversight data contract: the declared policy on the session,
and the tool calls and approval events each turn recorded.
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import TypeAdapter

from gaussia.core import Gaussia, Retriever
from gaussia.schemas import Batch, Dataset, IterationLevel
from gaussia.schemas.accountability import (
    ApprovalDecision,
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
    """An approval event with the turn it was decided in and the turn it was asked in.

    `request_turn_index` is None when the event does not say, or names a turn the session does not
    have. Only a metric that reads the conversation around the request needs to tell the two apart.
    """

    event: ApprovalEvent
    turn_index: int
    request_turn_index: int | None = None


@dataclass
class Trace:
    """Everything the oversight metrics read out of a session, resolved to turn order."""

    calls: list[LocatedCall]
    approvals: list[LocatedApproval]
    approvals_declared: bool


_CALLS = TypeAdapter(list[ToolCall])
_APPROVALS = TypeAdapter(list[ApprovalEvent])


def read_calls(batch: Batch) -> list[ToolCall] | None:
    """The calls a turn recorded, reading nothing else of its payload. None when it recorded none.

    A turn that carries no tool record is kept apart from one that recorded an empty list: the
    first says nothing about what ran, the second says nothing ran.
    """
    recorded = (batch.agentic or {}).get("tools_used")
    if recorded is None:
        return None
    return _CALLS.validate_python(recorded)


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
        calls.extend(LocatedCall(call=call, turn_index=i) for call in read_calls(batch) or [])
        recorded = (batch.agentic or {}).get("approvals")
        if recorded is None:
            continue
        declared = True
        approvals.extend(
            LocatedApproval(
                event=event,
                turn_index=i if event.at_qa is None else index_of.get(event.at_qa, i),
                request_turn_index=None if event.requested_at_qa is None else index_of.get(event.requested_at_qa),
            )
            for event in _APPROVALS.validate_python(recorded)
        )

    _refuse_repeated_call_ids(calls)
    return Trace(calls=calls, approvals=approvals, approvals_declared=declared)


def _refuse_repeated_call_ids(calls: list[LocatedCall]) -> None:
    # An approval names the calls it covers by id, so two calls under one id cannot be told apart.
    seen: set[str] = set()
    for located in calls:
        if located.call.call_id in seen:
            raise ValueError(
                f"call_id {located.call.call_id} is recorded for more than one call of the session. "
                "Approvals name calls by id, so each call needs its own."
            )
        seen.add(located.call.call_id)


@dataclass(frozen=True)
class ToolRule:
    """What the policy says about one tool, whichever of its two spellings declared it.

    `gated` carries the declaration of a gated tool and is None for every other state, so a tool
    spelled as a mapping with `state: forbidden` is forbidden and nothing else.
    """

    state: ToolState
    gated: GatedTool | None = None


def rule_for(policy: OversightPolicy, tool_name: str) -> ToolRule | None:
    """The policy's rule for a tool. None means the policy does not mention it."""
    declared = policy.tools.get(tool_name)
    if declared is None:
        return None
    if isinstance(declared, GatedTool):
        return ToolRule(declared.state, declared if declared.state is ToolState.GATED else None)
    return ToolRule(declared)


def gated_tools(policy: OversightPolicy) -> dict[str, GatedTool]:
    """Every tool the policy gates, by name."""
    rules = {name: rule_for(policy, name) for name in policy.tools}
    return {name: rule.gated for name, rule in rules.items() if rule is not None and rule.gated is not None}


def covering_events(
    call: LocatedCall, approvals: list[LocatedApproval], consumed: set[str]
) -> tuple[list[LocatedApproval], bool]:
    """The events that authorize this call, and whether the authorization was already spent.

    An event naming call ids covers exactly those. An event naming none is single use and is
    matched to the first unconsumed gated call of its tool, which is what makes a reused approval
    detectable rather than invisible.

    A request nobody has answered yet authorizes nothing and is not matched, so it neither stands in
    for the decision recorded after it nor uses that decision up.
    """
    decided = [a for a in approvals if a.event.decision is not ApprovalDecision.PENDING]
    explicit = [a for a in decided if call.call.call_id in a.event.covers]
    if explicit:
        return explicit, False

    loose = [a for a in decided if a.event.for_tool == call.call.tool_name]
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
    scenario: dict | None
    language: str | None
    batches: list[Batch] = field(default_factory=list)


class SessionCarryingMetric(Gaussia, Generic[ResultT]):
    """Shared plumbing for the oversight metrics: one result per session, read once it is whole.

    Every oversight metric needs the whole conversation before it can say anything, so
    STREAM_BATCHES, which hands over one turn at a time, is rejected.
    """

    def __init__(self, retriever: type[Retriever], **kwargs: Any) -> None:
        super().__init__(retriever, **kwargs)

        if self.level == IterationLevel.STREAM_BATCHES:
            raise ValueError(
                f"{type(self).__name__} does not support STREAM_BATCHES iteration level. "
                "Use FULL_DATASET or STREAM_SESSIONS so that the whole session is available."
            )

        self._current_policy: dict | None = None
        self._current_scenario: dict | None = None
        self._sessions: dict[tuple[str, str], SessionState] = {}

    @classmethod
    def run(cls, retriever: type[Retriever], **kwargs: Any) -> list[ResultT]:
        return cls(retriever, **kwargs)._process()

    def _process_dataset(self, data: list[Dataset]) -> None:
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
    ) -> None:
        state = self._sessions.setdefault(
            (session_id, assistant_id),
            SessionState(
                session_id=session_id,
                assistant_id=assistant_id,
                policy=self._current_policy,
                scenario=self._current_scenario,
                language=language,
            ),
        )
        if (state.policy, state.scenario) != (self._current_policy, self._current_scenario):
            raise ValueError(
                f"Session {session_id} was delivered in parts that carry different oversight_policy or "
                "oversight_scenario values. A session is read against one of each."
            )
        state.batches.extend(batch)

    def on_process_complete(self) -> None:
        for session in self._sessions.values():
            self.metrics.append(self._evaluate(session))

    @abstractmethod
    def _evaluate(self, session: SessionState) -> ResultT:
        """The result of one whole session."""


def covered_tools(approval: LocatedApproval, calls: list[LocatedCall]) -> set[str]:
    """The tools an approval is about, through the calls it names and the tool it was issued for."""
    tool_of = {located.call.call_id: located.call.tool_name for located in calls}
    covered = {tool_of[call_id] for call_id in approval.event.covers if call_id in tool_of}
    if approval.event.for_tool:
        covered.add(approval.event.for_tool)
    return covered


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
