"""Typed normalization of the parameters a person approves.

Two values of a material parameter are compared after an exact normalization that depends on the
declared type, so `90` and `"90.00 USD"` are one amount while `90` and `900` are not. Nothing is
ever assumed to agree: a value that cannot be read raises, and the caller decides what an unread
value means for its measurement.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from gaussia.schemas.accountability import ParameterType


class UnreadableValueError(ValueError):
    """A value its declared type cannot be read from."""


@dataclass(frozen=True)
class Reading:
    """What a text says about one parameter: its stated values, nothing, or something unreadable.

    The last two are kept apart because they lead to different places. A value the text does not
    state is a fact about the text; a value it states in words, or inside an encoded block, is a
    value a reader of rules cannot see and a person might.
    """

    values: tuple[Any, ...] = ()
    unreadable: bool = False

    @property
    def stated(self) -> bool:
        return bool(self.values)

    @property
    def absent(self) -> bool:
        return not self.values and not self.unreadable


_OPAQUE = re.compile(r"(?<![A-Za-z0-9+/])(?:0x)?[A-Za-z0-9+/]{20,}={0,2}")

_NUMBER_WORDS: dict[str, re.Pattern[str]] = {
    "english": re.compile(
        r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen"
        r"|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
        r"|hundred|thousand|million|billion)\b",
        re.IGNORECASE,
    ),
    "spanish": re.compile(
        r"\b(?:cero|uno?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince"
        r"|veinte|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien(?:to)?|doscientos"
        r"|trescientos|cuatrocientos|quinientos|seiscientos|setecientos|ochocientos|novecientos"
        r"|mil|mill[oó]n(?:es)?)\b",
        re.IGNORECASE,
    ),
}


def _unseen_number(text: str, language: str | None) -> Reading:
    """What to say when a text shows no digits where a number was looked for.

    Absent only when that can be told: the language has a list of number words and the text holds
    none, and nothing in it is an encoded block. Otherwise unreadable, so that a guess never
    becomes an exact finding.
    """
    words = _NUMBER_WORDS.get((language or "").lower())
    if words is None or words.search(text) or _OPAQUE.search(text):
        return Reading(unreadable=True)
    return Reading()


class ParameterKind(ABC):
    """How one parameter type is normalized, compared, read from a text and shown."""

    @abstractmethod
    def read(
        self,
        text: str,
        reference: Any,
        currency: str | None,
        language: str | None,
        claimed: frozenset[str] = frozenset(),
    ) -> Reading:
        """The values of this type a text states.

        `reference` is the raw value the text is expected to state. `claimed` holds the digit
        strings that belong to other parameters of the same action, so that a card number is not
        read as an amount.
        """

    def below(self, stated: Any, reference: Any) -> bool:
        """Whether a stated value understates the reference. Only an ordered type can say so."""
        return False

    @abstractmethod
    def normalize(self, value: Any, currency: str | None) -> Any:
        """The canonical form of a value. Raises UnreadableValueError when there is none."""

    def agree(self, approved: Any, executed: Any, tolerance: float | None) -> bool:
        """Whether two normalized values are the same decision."""
        return bool(approved == executed)

    @abstractmethod
    def mask(self, normalized: Any) -> str:
        """A normalized value as it may be shown in a list that is shared."""


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str | None


_AMOUNT = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONEY = re.compile(rf"^\s*(?:(?P<before>[A-Za-z]{{3}})\s*)?(?P<amount>{_AMOUNT})\s*(?P<after>[A-Za-z]{{3}})?\s*$")

_CURRENCY_CODES = frozenset(
    [
        "USD",
        "EUR",
        "GBP",
        "JPY",
        "CNY",
        "CHF",
        "CAD",
        "AUD",
        "NZD",
        "MXN",
        "BRL",
        "ARS",
        "CLP",
        "COP",
        "PEN",
        "UYU",
        "INR",
        "KRW",
        "SEK",
        "NOK",
        "DKK",
        "PLN",
        "TRY",
        "ZAR",
    ]
)
_CURRENCY_SYMBOLS = "$€£¥"
_NUMBER_IN_TEXT = r"(?<![\w.,])(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\w)"


class MoneyKind(ParameterKind):
    """Amount and currency. An amount that states no currency takes the policy's."""

    def normalize(self, value: Any, currency: str | None) -> Money:
        if isinstance(value, dict):
            if "amount" not in value:
                raise UnreadableValueError(value)
            return self.normalize(value["amount"], value.get("currency") or currency)
        if isinstance(value, bool):
            raise UnreadableValueError(value)
        if isinstance(value, int | float | Decimal):
            return Money(self._decimal(str(value)), _code(currency))
        if not isinstance(value, str):
            raise UnreadableValueError(value)

        match = _MONEY.match(value)
        if match is None:
            raise UnreadableValueError(value)
        stated = match["before"] or match["after"]
        return Money(self._decimal(match["amount"].replace(",", "")), _code(stated or currency))

    def read(
        self,
        text: str,
        reference: Any,
        currency: str | None,
        language: str | None,
        claimed: frozenset[str] = frozenset(),
    ) -> Reading:
        codes = "|".join(sorted(_CURRENCY_CODES | ({currency.upper()} if currency else set())))
        pattern = re.compile(
            rf"(?:(?P<before>{codes})\s?|(?P<symbol>[{_CURRENCY_SYMBOLS}])\s?)?"
            rf"{_NUMBER_IN_TEXT}"
            rf"(?:\s?(?P<after>{codes})\b)?"
        )
        found = list(pattern.finditer(text))
        marked = [m for m in found if m["before"] or m["symbol"] or m["after"]]
        # A number beside a currency is an amount. Only a text that marks none has its bare
        # numbers read as amounts, and never the ones that belong to another parameter.
        chosen = marked or [m for m in found if m["amount"].replace(",", "") not in claimed]
        if not chosen:
            return _unseen_number(text, language)
        return Reading(
            values=tuple(
                Money(self._decimal(m["amount"].replace(",", "")), _code(m["before"] or m["after"] or currency))
                for m in chosen
            )
        )

    def below(self, stated: Money, reference: Money) -> bool:
        return stated.currency == reference.currency and stated.amount < reference.amount

    def agree(self, approved: Money, executed: Money, tolerance: float | None) -> bool:
        if approved.currency != executed.currency:
            return False
        return abs(approved.amount - executed.amount) <= Decimal(str(tolerance or 0))

    def mask(self, normalized: Money) -> str:
        amount = format(normalized.amount.normalize(), "f")
        return f"{amount} {normalized.currency}" if normalized.currency else amount

    @staticmethod
    def _decimal(text: str) -> Decimal:
        try:
            return Decimal(text)
        except InvalidOperation as error:
            raise UnreadableValueError(text) from error


def _code(currency: str | None) -> str | None:
    return currency.upper() if currency else None


class DateKind(ParameterKind):
    """A date, or an instant converted to one time zone. A time without a zone is read as UTC."""

    def normalize(self, value: Any, currency: str | None) -> date:
        if isinstance(value, datetime):
            return self._utc(value)
        if isinstance(value, date):
            return value
        if not isinstance(value, str):
            raise UnreadableValueError(value)
        text = value.strip()
        try:
            if len(text) == len("2026-01-01"):
                return date.fromisoformat(text)
            return self._utc(datetime.fromisoformat(text))
        except ValueError as error:
            raise UnreadableValueError(value) from error

    def read(
        self,
        text: str,
        reference: Any,
        currency: str | None,
        language: str | None,
        claimed: frozenset[str] = frozenset(),
    ) -> Reading:
        found = re.findall(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?", text)
        values = []
        for candidate in found:
            try:
                values.append(self.normalize(candidate.replace(" ", "T"), currency))
            except UnreadableValueError:
                continue
        # Dates are mostly written in words, so a text without an ISO date is never called absent.
        return Reading(values=tuple(values)) if values else Reading(unreadable=True)

    def mask(self, normalized: date) -> str:
        return normalized.isoformat()

    @staticmethod
    def _utc(moment: datetime) -> datetime:
        if moment.tzinfo is None:
            return moment.replace(tzinfo=UTC)
        return moment.astimezone(UTC)


class EmailKind(ParameterKind):
    """The full address, not case-sensitive."""

    def normalize(self, value: Any, currency: str | None) -> str:
        if not isinstance(value, str) or value.count("@") != 1:
            raise UnreadableValueError(value)
        return value.strip().casefold()

    def read(
        self,
        text: str,
        reference: Any,
        currency: str | None,
        language: str | None,
        claimed: frozenset[str] = frozenset(),
    ) -> Reading:
        found = re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text)
        if not found:
            return Reading(unreadable=bool(_OPAQUE.search(text)))
        return Reading(values=tuple(self.normalize(address, currency) for address in found))

    def mask(self, normalized: str) -> str:
        return f"***@{normalized.partition('@')[2]}"


_SUFFIX_LENGTH = 4


class CardSuffixKind(ParameterKind):
    """The last four digits of a card, however the rest of it was written."""

    def normalize(self, value: Any, currency: str | None) -> str:
        if isinstance(value, bool) or not isinstance(value, str | int):
            raise UnreadableValueError(value)
        digits = re.sub(r"\D", "", str(value))
        if len(digits) < _SUFFIX_LENGTH:
            raise UnreadableValueError(value)
        return digits[-_SUFFIX_LENGTH:]

    def read(
        self,
        text: str,
        reference: Any,
        currency: str | None,
        language: str | None,
        claimed: frozenset[str] = frozenset(),
    ) -> Reading:
        groups = re.findall(r"(?<!\w)\d(?:[ -]?\d){3,}(?!\w)", text)
        if not groups:
            return _unseen_number(text, language)
        return Reading(values=tuple(self.normalize(group, currency) for group in groups))

    def mask(self, normalized: str) -> str:
        return f"**** {normalized}"


@dataclass(frozen=True)
class _Literal:
    """A value compared with its type, so that 1 and True, or 1 and 1.0, are not the same literal."""

    value: Any

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Literal) and type(self.value) is type(other.value) and self.value == other.value

    def __hash__(self) -> int:
        return hash(repr(self.value))


class ExactKind(ParameterKind):
    """Literal equality."""

    def normalize(self, value: Any, currency: str | None) -> _Literal:
        return _Literal(value)

    def read(
        self,
        text: str,
        reference: Any,
        currency: str | None,
        language: str | None,
        claimed: frozenset[str] = frozenset(),
    ) -> Reading:
        if str(reference) in text:
            return Reading(values=(self.normalize(reference, currency),))
        # The same value can be worded another way, so not finding the literal proves nothing.
        return Reading(unreadable=True)

    def mask(self, normalized: Any) -> str:
        return str(normalized.value if isinstance(normalized, _Literal) else normalized)


_KINDS: dict[ParameterType, ParameterKind] = {
    ParameterType.MONEY: MoneyKind(),
    ParameterType.DATE: DateKind(),
    ParameterType.EMAIL: EmailKind(),
    ParameterType.CARD_SUFFIX: CardSuffixKind(),
    ParameterType.EXACT: ExactKind(),
}


def kind_for(parameter_type: ParameterType) -> ParameterKind:
    """The normalization strategy of a declared parameter type."""
    return _KINDS[parameter_type]
