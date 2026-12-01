"""A judge whose mode is settled before anything is measured.

Shared by the oversight metrics that ask a model a yes/no question. The continuous mode reads a
probability off the answer token's log probabilities; the discrete mode asks for a structured
label. They are different estimators, so a run uses one from start to end and reports which.
"""

import logging
import sys
import warnings
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

from gaussia.core.exceptions import LogprobsExtractionError, LogprobsNotSupportedError
from gaussia.llm import Judge
from gaussia.llm.identity import model_identity
from gaussia.schemas.accountability import JudgeMode
from gaussia.utils.logging import VerboseLogger

ANSWER = "Answer now."

_LOG = logging.getLogger(__name__)

LabelT = TypeVar("LabelT", bound=BaseModel)


def validated_threshold(threshold: float) -> float:
    """A threshold on a judge's probability, refused when it is not one."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold is a probability and must be between 0 and 1, got {threshold}")
    return threshold


def settled_score(scores: list[float], unread: bool, threshold: float) -> float | None:
    """The highest of several scores, unless something that was not read could still change the verdict.

    A score that reaches the threshold stands whatever else was left unread, since an unread item
    can only raise a maximum. Below it, one unread item is enough to say nothing: reporting the
    maximum of what was read would count what was not read as compliance.
    """
    if not scores:
        return None
    highest = max(scores)
    if unread and highest < threshold:
        return None
    return highest


class ModeSettledJudge:
    """Holds the two ways of asking and decides, by probing at startup, which one the run uses.

    Many providers expose no log probabilities at all, so the mode is settled by probing rather
    than by failing partway: a run that began on logprobs and finished on structured output would
    average two different estimators, which is what reporting the mode is supposed to prevent.

    Args:
        model: LangChain BaseChatModel used as the judge.
        mode: Requested mode. CONTINUOUS probes and may fall back; DISCRETE goes there directly.
        probes: How many startup attempts before concluding that logprobs never arrive.
        verbose: Enable verbose logging on the underlying Judge.
        binary_ending: What a prompt ends with when the answer is read off one token.
        label_ending: What a prompt ends with when the answer is a structured label.
    """

    lost_in_discrete_mode = "Scores are 0 or 1 and carry no probability."

    def __init__(
        self,
        model: BaseChatModel,
        mode: JudgeMode = JudgeMode.CONTINUOUS,
        probes: int = 5,
        verbose: bool = False,
        binary_ending: str = "",
        label_ending: str = "",
    ):
        self.model = model
        self.name = model_identity(model)
        self.verbose = verbose
        self.fell_back = False
        self.mode = mode
        self.logger = VerboseLogger(verbose=verbose)
        self._binary_ending = binary_ending
        self._label_ending = label_ending
        self._judge = Judge(model=model, verbose=verbose)
        self._structured = Judge(model=model, use_structured_output=True, verbose=verbose)

        if mode is JudgeMode.CONTINUOUS and not self._probe(probes):
            self.mode = JudgeMode.DISCRETE
            self.fell_back = True
            warnings.warn(
                f"Provider {type(model).__name__} returned no log probabilities in {probes} "
                f"attempts; running the discrete mode instead. {self.lost_in_discrete_mode}",
                RuntimeWarning,
                stacklevel=self._frames_to_the_caller(),
            )

    def _frames_to_the_caller(self) -> int:
        """How many frames up the code that built this judge is, however deep its constructors go."""
        depth = 1
        while sys._getframe(depth).f_locals.get("self") is self:
            depth += 1
        return depth

    def _probability_of(self, prompt: str, data: dict) -> float | None:
        """The probability of a yes, read off the answer token. None when the judge gave no answer."""
        try:
            probability, _ = self._judge.check_logprob_binary(prompt + self._binary_ending, ANSWER, data)
        except Exception as error:
            _LOG.warning("The judge gave no probability: %s", error)
            return None
        return probability

    def _label_of(self, prompt: str, data: dict, schema: type[LabelT]) -> LabelT | None:
        """The label of the judge, asked with the ending of the discrete mode."""
        return self._answer_of(prompt + self._label_ending, data, schema)

    def _answer_of(self, prompt: str, data: dict, schema: type[LabelT]) -> LabelT | None:
        """A structured answer of the judge. None when it gave none, whatever the failure was.

        The failure is logged whatever the verbosity: a prompt that cannot be filled in fails every
        question the same way, and nothing else would say so.
        """
        try:
            _, result = self._structured.check(prompt, ANSWER, data, output_schema=schema)
        except Exception as error:
            _LOG.warning("The judge gave no structured answer: %s", error)
            return None
        return result if isinstance(result, schema) else None

    def _probe(self, attempts: int) -> bool:
        for _ in range(attempts):
            try:
                self._judge.check_logprob_binary("Answer YES and nothing else.", ANSWER, {})
            except (LogprobsNotSupportedError, LogprobsExtractionError):
                continue
            return True
        return False
