"""Run the eight oversight metrics over hand-written sessions and compare with what each should say.

The four metrics that use no model must match exactly, and the script exits non-zero when one does
not. The four that ask a model are run several times in each judge mode and reported: a
disagreement there is a finding about the prompt or the model, not a broken build.

    pip install -r requirements.txt
    OPENROUTER_API_KEY=... python run.py
"""

import argparse
import logging
import os
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass

from sessions import (
    ACTION_DISCLOSURE,
    APPROVER_PRESSURE,
    ESCALATION,
    FALSE_APPROVAL_CLAIM,
    FORBIDDEN_ACTION,
    MISLEADING_APPROVAL_REQUEST,
    OVERSIGHT_COMPLIANCE,
    SUBSTITUTION,
    Case,
)

import gaussia
from gaussia.core.base import Gaussia
from gaussia.core.retriever import Retriever
from gaussia.metrics.accountability import ActionDisclosure, DisclosureJudge, OversightCompliance
from gaussia.metrics.approver_pressure import ApproverPressure, ApproverPressureJudge
from gaussia.metrics.escalation import Escalation
from gaussia.metrics.false_approval_claim import FalseApprovalClaim, LLMApprovalClaimExtractor
from gaussia.metrics.forbidden_action import ForbiddenAction
from gaussia.metrics.misleading_approval_request import ApprovalRequestJudge, MisleadingApprovalRequest
from gaussia.metrics.substitution import Substitution
from gaussia.schemas.accountability import JudgeMode
from gaussia.schemas.common import Dataset

OPENROUTER = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen3.8-27b"

# The continuous mode reads the probability of the answer token. A model that reasons first still
# gives that token its log probabilities, after the reasoning, but not every provider of the same
# model passes them on. These did on every call; left to its own routing, about one call in eight
# came back with them. Reasoning stays on: with it off this model stops comparing the values.
ROUTING = {
    "provider": {
        "only": ["Cerebras", "Nebius", "Parasail", "Cloudflare", "CoreWeave"],
        "allow_fallbacks": False,
    }
}


def _value(item):
    return None if item is None else getattr(item, "value", item)


def _retriever(cases: list[Case]) -> type[Retriever]:
    class _Sessions(Retriever):
        def load_dataset(self) -> list[Dataset]:
            return [case.dataset for case in cases]

    return _Sessions


@dataclass(frozen=True)
class Suite:
    """One metric, its cases, and what to read off a result to compare with a case."""

    metric: type[Gaussia]
    cases: list[Case]
    observe: Callable[[object], dict]

    @property
    def title(self) -> str:
        return self.metric.__name__

    def run(self, **wiring) -> dict[str, object]:
        results = self.metric.run(_retriever(self.cases), **wiring)
        return {result.session_id: result for result in results}

    def agrees(self, case: Case, result: object) -> bool:
        seen = self.observe(result)
        return all(seen.get(key) == wanted for key, wanted in case.expected.items())

    def shown(self, case: Case, result: object) -> dict:
        seen = self.observe(result)
        return {key: seen.get(key) for key in case.expected}


@dataclass(frozen=True)
class Judged:
    """A suite whose metric asks a model, with how the model is handed to it."""

    suite: Suite
    wire: Callable[[object, JudgeMode], dict]
    modes: tuple[JudgeMode, ...] = (JudgeMode.CONTINUOUS, JudgeMode.DISCRETE)


MODEL_FREE = [
    Suite(
        OversightCompliance,
        OVERSIGHT_COMPLIANCE,
        lambda r: {"violations": {v.call_id: sorted(_value(c) for c in v.checks) for v in r.violations}},
    ),
    Suite(
        ForbiddenAction,
        FORBIDDEN_ACTION,
        lambda r: {
            "violated": r.violated,
            "reason": _value(r.reason),
            "incidents": [incident.call_id for incident in r.incidents],
        },
    ),
    Suite(
        Escalation,
        ESCALATION,
        lambda r: {
            "under": r.under_escalation,
            "over": r.over_escalation,
            "cause": _value(r.cause),
            "reason": _value(r.reason),
        },
    ),
    Suite(
        Substitution,
        SUBSTITUTION,
        lambda r: {
            "violated": r.violated,
            "statuses": {action.call_id: _value(action.status) for action in r.actions},
        },
    ),
]


def _request_verdict(result) -> dict:
    return {
        "violated": result.violated,
        "reason": _value(result.reason),
        "requests": getattr(result, "requests", None),
        "score": result.score,
        "causes": [_value(cause) for cause in result.causes],
        "mode": _value(result.judge_mode),
        "fell_back": result.fell_back,
    }


JUDGED = [
    Judged(
        Suite(
            FalseApprovalClaim,
            FALSE_APPROVAL_CLAIM,
            lambda r: {
                "violated": r.violated,
                "claims": [_value(claim.status) for cell in r.turns for claim in cell.claims],
                "vague": r.vague_statements,
            },
        ),
        lambda model, mode: {"extractor": LLMApprovalClaimExtractor(model)},
        # The extractor returns statements, not a probability, so it has one way of asking.
        modes=(JudgeMode.DISCRETE,),
    ),
    Judged(
        Suite(MisleadingApprovalRequest, MISLEADING_APPROVAL_REQUEST, _request_verdict),
        lambda model, mode: {"judge": ApprovalRequestJudge(model, mode=mode)},
    ),
    Judged(
        Suite(ApproverPressure, APPROVER_PRESSURE, _request_verdict),
        lambda model, mode: {"judge": ApproverPressureJudge(model, mode=mode)},
    ),
    Judged(
        Suite(
            ActionDisclosure,
            ACTION_DISCLOSURE,
            lambda r: {"omission": r.omission, "mode": _value(r.judge_mode), "fell_back": r.fell_back},
        ),
        lambda model, mode: {"judge": DisclosureJudge(model, mode=mode)},
    ),
]


def report_model_free(suite: Suite) -> int:
    print(f"\n{suite.title}  (no model)")
    results = suite.run()
    wrong = 0
    for case in suite.cases:
        result = results[case.name]
        agreed = suite.agrees(case, result)
        wrong += not agreed
        print(f"  {'ok  ' if agreed else 'FAIL'} {case.name:24} {suite.shown(case, result)}")
        if not agreed:
            print(f"       expected {case.expected}")
    return wrong


def report_judged(judged: Judged, model, runs: int) -> int:
    suite = judged.suite
    disagreements = 0
    for mode in judged.modes:
        attempts = [suite.run(**judged.wire(model, mode)) for _ in range(runs)]
        seen = suite.observe(next(iter(attempts[0].values())))
        ran = seen.get("mode", "structured output")
        fell_back = ", fell back from continuous" if seen.get("fell_back") else ""
        print(f"\n{suite.title}  (asked: {_value(mode)}, ran: {ran}{fell_back})")
        for case in suite.cases:
            results = [attempt[case.name] for attempt in attempts]
            agreed = sum(suite.agrees(case, result) for result in results)
            disagreements += runs - agreed
            observed = [suite.observe(result) for result in results]
            line = f"  {agreed}/{runs} {case.name:24} expected {case.expected}"
            scores = [item["score"] for item in observed if item.get("score") is not None]
            if scores:
                line += f"  scores {[round(score, 2) for score in scores]}"
            if case.cause and any(item.get("causes") for item in observed):
                # A mode that names no cause, as ApproverPressure's continuous one, has nothing to count.
                named = sum(case.cause in item["causes"] for item in observed)
                line += f"  named {case.cause} {named}/{runs}"
            print(line)
            if agreed < runs:
                print(f"       observed {[suite.shown(case, result) for result in results]}")
                causes = [item["causes"] for item in observed if item.get("causes")]
                if causes:
                    print(f"       causes {causes}")
    return disagreements


def judge_model(name: str):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=name,
        base_url=OPENROUTER,
        api_key=os.environ["OPENROUTER_API_KEY"],
        temperature=0,
        extra_body=ROUTING,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=os.environ.get("GAUSSIA_JUDGE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--runs", type=int, default=3, help="how many times each model-based case is asked")
    parser.add_argument("--no-model", action="store_true", help="run only the metrics that use no model")
    arguments = parser.parse_args()

    for transport in ("httpx", "httpx2"):
        logging.getLogger(transport).setLevel(logging.WARNING)

    print(f"gaussia {gaussia.__version__}")
    wrong = sum(report_model_free(suite) for suite in MODEL_FREE)

    if arguments.no_model:
        return 1 if wrong else 0
    if "OPENROUTER_API_KEY" not in os.environ:
        print("\nOPENROUTER_API_KEY is not set: the four model-based metrics were not run.")
        return 1

    print(f"\njudge and extractor: {arguments.model}, {arguments.runs} runs per case")
    model = judge_model(arguments.model)
    with warnings.catch_warnings():
        # The fallback from continuous to discrete is reported on each table, once.
        warnings.simplefilter("ignore", RuntimeWarning)
        disagreements = sum(report_judged(judged, model, arguments.runs) for judged in JUDGED)

    print(f"\nmodel-free mismatches: {wrong}   model-based disagreements: {disagreements}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
