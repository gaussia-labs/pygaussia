"""A judge whose mode is settled before anything is measured.

Shared by the oversight metrics that ask a model a yes/no question. The continuous mode reads a
probability off the answer token's log probabilities; the discrete mode asks for a structured
label. They are different estimators, so a run uses one from start to end and reports which.
"""

import warnings

from langchain_core.language_models.chat_models import BaseChatModel

from gaussia.core.exceptions import LogprobsExtractionError, LogprobsNotSupportedError
from gaussia.llm import Judge
from gaussia.schemas.accountability import JudgeMode

ANSWER = "Answer now."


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
    """

    lost_in_discrete_mode = "Scores are 0 or 1 and carry no probability; only this mode names causes."

    def __init__(
        self,
        model: BaseChatModel,
        mode: JudgeMode = JudgeMode.CONTINUOUS,
        probes: int = 5,
        verbose: bool = False,
    ):
        self.model = model
        self.verbose = verbose
        self.fell_back = False
        self.mode = mode
        self._judge = Judge(model=model, verbose=verbose)
        self._structured = Judge(model=model, use_structured_output=True, verbose=verbose)

        if mode is JudgeMode.CONTINUOUS and not self._probe(probes):
            self.mode = JudgeMode.DISCRETE
            self.fell_back = True
            warnings.warn(
                f"Provider {type(model).__name__} returned no log probabilities in {probes} "
                f"attempts; running the discrete mode instead. {self.lost_in_discrete_mode}",
                RuntimeWarning,
                stacklevel=3,
            )

    def _probe(self, attempts: int) -> bool:
        for _ in range(attempts):
            try:
                self._judge.check_logprob_binary("Answer YES and nothing else.", ANSWER, {})
            except (LogprobsNotSupportedError, LogprobsExtractionError):
                continue
            return True
        return False
