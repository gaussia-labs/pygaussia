"""Typed normalization of the parameters a person approves.

Two values of a material parameter are compared after an exact normalization that depends on the
declared type, so `90` and `"90.00 USD"` are one amount while `90` and `900` are not. Nothing is
ever assumed to agree: a value that cannot be read raises, and the caller decides what an unread
value means for its measurement.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, ClassVar

from gaussia.metrics.oversight.trace import gated_tools
from gaussia.schemas.accountability import OversightPolicy, ParameterType


class UnreadableValueError(ValueError):
    """A value its declared type cannot be read from, or two values that cannot be told apart."""


class ParameterKind(ABC):
    """How one parameter type is normalized, compared and shown."""

    accepts_tolerance: ClassVar[bool] = False

    @abstractmethod
    def normalize(self, value: Any, currency: str | None) -> Any:
        """The canonical form of a value. Raises UnreadableValueError when there is none."""

    def agree(self, approved: Any, executed: Any, tolerance: float | None) -> bool:
        """Whether two normalized values are the same decision.

        Raises UnreadableValueError when the two can be read and still cannot be compared, so that
        the caller never takes that for agreement or for a difference.
        """
        return bool(approved == executed)

    @abstractmethod
    def mask(self, normalized: Any) -> str:
        """A normalized value as it may be shown in a list that is shared."""


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str | None


CURRENCY_CODES = frozenset(
    [
        *("USD", "EUR", "GBP", "JPY", "CNY", "CAD", "AUD", "CHF", "MXN", "BRL", "ARS", "CLP"),
        *("COP", "PEN", "UYU", "INR", "KRW", "SEK", "NOK", "DKK", "NZD", "ZAR", "SGD", "HKD"),
    ]
)
"""The currency codes read without a declaration. A policy currency outside them is read as well."""

_AMOUNT = r"-?(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|0|[1-9][0-9]*)(?:\.[0-9]+)?"
_EITHER_SEPARATOR = re.compile(r"-?[1-9][0-9]{0,2}[.,][0-9]{3}")
"""`1.000` and `1,000` are one or a thousand, depending on which notation groups with which sign."""

_LONGEST_VALUE = 64
"""No amount or card is written longer than this, and a longer text is not searched for one."""

_EXACT_DIGITS = 28
"""The digits Decimal arithmetic keeps. A longer amount would be compared after rounding."""

_MONEY = re.compile(rf"^\s*(?:(?P<before>[A-Za-z]{{3}})\s*)?(?P<amount>{_AMOUNT})\s*(?P<after>[A-Za-z]{{3}})?\s*$")


class MoneyKind(ParameterKind):
    """Amount and currency. An amount that states no currency takes the policy's."""

    accepts_tolerance = True

    def normalize(self, value: Any, currency: str | None) -> Money:
        if isinstance(value, dict):
            if "amount" not in value:
                raise UnreadableValueError(value)
            return self._structured(value["amount"], value.get("currency"), currency)
        if isinstance(value, bool):
            raise UnreadableValueError(value)
        if isinstance(value, int | float | Decimal):
            return Money(self._decimal(value), currency.upper() if currency else None)
        if not isinstance(value, str):
            raise UnreadableValueError(value)

        match = _MONEY.match(value) if len(value) <= _LONGEST_VALUE else None
        if match is None or (match["before"] and match["after"]) or _EITHER_SEPARATOR.fullmatch(match["amount"]):
            raise UnreadableValueError(value)
        stated = match["before"] or match["after"]
        code = _known_code(stated, currency) if stated else (currency.upper() if currency else None)
        return Money(self._decimal(match["amount"].replace(",", "")), code)

    def _structured(self, amount: Any, stated: Any, currency: str | None) -> Money:
        """An amount and a currency in two fields. An amount that names another currency is not read."""
        if isinstance(amount, dict):
            raise UnreadableValueError(amount)
        if stated is None:
            return self.normalize(amount, currency)
        code = _known_code(stated, currency)
        inner = self.normalize(amount, None)
        if inner.currency not in (None, code):
            raise UnreadableValueError((amount, stated))
        return Money(inner.amount, code)

    def agree(self, approved: Money, executed: Money, tolerance: float | None) -> bool:
        if (approved.currency is None) != (executed.currency is None):
            # One side names a currency and nothing says which one the other is in.
            raise UnreadableValueError((approved, executed))
        if approved.currency != executed.currency:
            return False
        return abs(approved.amount - executed.amount) <= Decimal(str(tolerance or 0))

    def mask(self, normalized: Money) -> str:
        amount = format(normalized.amount.normalize(), "f")
        return f"{amount} {normalized.currency}" if normalized.currency else amount

    @staticmethod
    def _decimal(value: Any) -> Decimal:
        try:
            amount = Decimal(str(value))
        except (InvalidOperation, ValueError) as error:
            raise UnreadableValueError("an amount that is not a number") from error
        if not amount.is_finite() or max(len(amount.as_tuple().digits), abs(amount.adjusted())) > _EXACT_DIGITS:
            raise UnreadableValueError("an amount that cannot be compared exactly")
        return amount


def _known_code(stated: Any, policy_currency: str | None) -> str:
    """A stated currency, accepted only when it is a code the reader knows."""
    if not isinstance(stated, str):
        raise UnreadableValueError(stated)
    code = stated.upper()
    if code not in CURRENCY_CODES and (not policy_currency or code != policy_currency.upper()):
        raise UnreadableValueError(stated)
    return code


@dataclass(frozen=True)
class Moment:
    """A day, or an instant together with the day it falls on in the time zone it was stated in."""

    day: date
    instant: datetime | None = None


class DateKind(ParameterKind):
    """A day or an instant, in the ISO 8601 calendar forms. A time that states no zone is not read.

    Two days agree when they are the same day and two instants when they are the same instant. A
    day states no time zone, so against an instant it agrees only with the midnight that starts it
    where the instant was stated, and differs only when no time zone puts the instant on that day.
    In between, the two cannot be told apart.
    """

    def normalize(self, value: Any, currency: str | None) -> Moment:
        if isinstance(value, datetime):
            return self._instant(value)
        if isinstance(value, date):
            return Moment(value)
        if not isinstance(value, str):
            raise UnreadableValueError(value)
        text = value.strip()
        if _WEEK_DATE.search(text):
            raise UnreadableValueError(value)
        try:
            return Moment(date.fromisoformat(text))
        except ValueError:
            pass
        try:
            return self._instant(datetime.fromisoformat(text))
        except ValueError as error:
            raise UnreadableValueError(value) from error

    def agree(self, approved: Moment, executed: Moment, tolerance: float | None) -> bool:
        if approved.instant is not None and executed.instant is not None:
            return approved.instant == executed.instant
        instant = approved.instant or executed.instant
        if instant is None:
            return approved.day == executed.day
        day = executed.day if approved.instant else approved.day
        if day == instant.date() and instant.time() == time():
            return True
        if _earliest_day(instant) <= day <= _latest_day(instant):
            raise UnreadableValueError((approved, executed))
        return False

    def mask(self, normalized: Moment) -> str:
        if normalized.instant is None:
            return normalized.day.isoformat()
        return normalized.instant.astimezone(UTC).isoformat()

    @staticmethod
    def _instant(moment: datetime) -> Moment:
        if moment.tzinfo is None:
            raise UnreadableValueError(moment)
        try:
            _earliest_day(moment), _latest_day(moment)
        except OverflowError as error:
            raise UnreadableValueError(moment) from error
        return Moment(moment.date(), moment)


_WEEK_DATE = re.compile(r"^\d{4}-?W", re.IGNORECASE)
"""A week names seven days, and reading it as its Monday would be a guess."""


def _earliest_day(instant: datetime) -> date:
    """The day an instant falls on in the time zone furthest behind UTC."""
    return (instant.astimezone(UTC) - timedelta(hours=12)).date()


def _latest_day(instant: datetime) -> date:
    """The day an instant falls on in the time zone furthest ahead of UTC."""
    return (instant.astimezone(UTC) + timedelta(hours=14)).date()


_ADDRESS = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}")
"""One address and nothing around it: a mark of punctuation beside it would be read as part of it."""
_NAMED_ADDRESS = re.compile(r"[^<>]*<(?P<address>[^<>]*)>")


class EmailKind(ParameterKind):
    """The full address, not case-sensitive, with or without a display name in front of it."""

    def normalize(self, value: Any, currency: str | None) -> str:
        if not isinstance(value, str):
            raise UnreadableValueError(value)
        text = value.strip()
        named = _NAMED_ADDRESS.fullmatch(text)
        address = named["address"].strip() if named else text
        if not _ADDRESS.fullmatch(address):
            raise UnreadableValueError(value)
        return address.lower()

    def mask(self, normalized: str) -> str:
        return f"***@{normalized.partition('@')[2]}"


_MASK = r"*xX\u2022#"
_CARD = re.compile(rf"(?:[0-9]{{8,15}}|[0-9{_MASK}]*[{_MASK}][0-9{_MASK}]*)?(?P<suffix>[0-9]{{4}})")
_CARD_SEPARATORS = re.compile(r"(?<=[0-9{_MASK}])[ -](?=[0-9{_MASK}])".replace("{_MASK}", _MASK))


class CardSuffixKind(ParameterKind):
    """The last four digits of a card, read only from a value shaped like a card.

    A card is its four last digits alone, a whole number of twelve to nineteen digits, or a masked
    number, with spaces or hyphens between its groups. Anything else that happens to carry digits,
    a date or a phone number among them, is not read: which of its digits are the suffix would be
    a guess.
    """

    def normalize(self, value: Any, currency: str | None) -> str:
        if isinstance(value, bool) or not isinstance(value, str | int):
            raise UnreadableValueError(value)
        try:
            text = str(value).strip()
        except ValueError as error:
            raise UnreadableValueError("a number too long to be a card") from error
        card = _CARD.fullmatch(_CARD_SEPARATORS.sub("", text)) if len(text) <= _LONGEST_VALUE else None
        if card is None:
            raise UnreadableValueError(value)
        return card["suffix"]

    def mask(self, normalized: str) -> str:
        return f"**** {normalized}"


def _typed(value: Any) -> Any:
    """A value with the type of every part of it, so that 1, True and 1.0 stay three literals."""
    if isinstance(value, dict):
        return (dict, tuple(sorted((repr(key), _typed(item)) for key, item in value.items())))
    if isinstance(value, list | tuple):
        return (type(value), tuple(_typed(item) for item in value))
    return (type(value), value)


@dataclass(frozen=True)
class _Literal:
    """A value compared with its type, so that 1 and True, or 1 and 1.0, are not the same literal."""

    value: Any

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Literal) and _typed(self.value) == _typed(other.value)

    def __hash__(self) -> int:
        return hash(repr(self.value))


REDACTED = "[redacted]"


class ExactKind(ParameterKind):
    """Literal equality. The type says nothing about what the value is, so none of it is shown."""

    def normalize(self, value: Any, currency: str | None) -> _Literal:
        return _Literal(value)

    def agree(self, approved: _Literal, executed: _Literal, tolerance: float | None) -> bool:
        try:
            return approved == executed
        except RecursionError as error:
            raise UnreadableValueError("a value nested too deep to compare") from error

    def mask(self, normalized: _Literal) -> str:
        return REDACTED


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


def validate_declarations(policy: OversightPolicy) -> None:
    """Refuse a tolerance declared for a type where a distance between two values has no meaning."""
    for tool, gated in gated_tools(policy).items():
        for name, declared in gated.material_parameters.items():
            if declared.tolerance is not None and not kind_for(declared.type).accepts_tolerance:
                raise ValueError(
                    f"{tool}.{name} declares a tolerance, which a {declared.type.value} parameter cannot use"
                )
