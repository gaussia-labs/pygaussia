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


class ParameterKind(ABC):
    """How one parameter type is normalized, compared and shown."""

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
