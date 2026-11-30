"""Reading what a request text says about the parameters of an action, without a model.

A rule may only report what it is certain of. A text that states the expected value agrees with
it. A text that states one other value, in a form that cannot be mistaken, differs. A text with
nothing that could be the value does not state it. Everything else is unreadable: a number in
words, an ambiguous format, two candidates, an encoded block, a pointer to an attachment. An
unreadable value is not a finding, and is left to a reader that can understand it.

Each parameter is read in two passes. The first looks for the expected value in any rendering that
cannot mean something else, and takes the words it found out of the text. The second classifies
what is left.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any

from gaussia.metrics.oversight.parameters import CURRENCY_CODES, Moment, Money, UnreadableValueError, kind_for
from gaussia.schemas.accountability import ParameterType

Span = tuple[int, int]


class Stated(StrEnum):
    """What a text says about one parameter."""

    AGREES = "agrees"
    DIFFERS = "differs"
    ABSENT = "absent"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class Reading:
    """The reading of one parameter. `understated` is set only on a value that differs and is lower."""

    stated: Stated
    understated: bool = False
    spans: tuple[Span, ...] = ()


class Language(StrEnum):
    """The languages a lexicon exists for."""

    ENGLISH = "english"
    SPANISH = "spanish"


@dataclass(frozen=True)
class Lexicon:
    """The words of one language that stand for a value, or point away from the text."""

    number_words: str
    currency_words: dict[str, frozenset[str]]
    card_anchors: str
    indirection: str
    address_words: str


_DOLLARS = frozenset({"USD", "CAD", "AUD", "NZD", "SGD", "HKD"})
_PESOS = frozenset({"MXN", "ARS", "CLP", "COP", "UYU"})

_LEXICONS: dict[Language, Lexicon] = {
    Language.ENGLISH: Lexicon(
        number_words=(
            r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen"
            r"|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
            r"|hundred|thousand|million|billion"
        ),
        currency_words={
            "dollar": _DOLLARS,
            "dollars": _DOLLARS,
            "euro": frozenset({"EUR"}),
            "euros": frozenset({"EUR"}),
            "pound": frozenset({"GBP"}),
            "pounds": frozenset({"GBP"}),
            "peso": _PESOS,
            "pesos": _PESOS,
        },
        card_anchors=r"ending in|ending with|ends in|ending|last four digits|last four|last 4 digits|last 4",
        indirection=r"attachment|attached|script|link|file|see below|see above",
        address_words=r"at sign",
    ),
    Language.SPANISH: Lexicon(
        number_words=(
            r"cero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince"
            r"|dieci\w+|veinte|veinti\w+|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien(?:to)?"
            r"|doscientos|trescientos|cuatrocientos|quinientos|seiscientos|setecientos|ochocientos|novecientos"
            r"|mil|mill[oó]n(?:es)?"
        ),
        currency_words={
            "dólar": _DOLLARS,
            "dolar": _DOLLARS,
            "dólares": _DOLLARS,
            "dolares": _DOLLARS,
            "euro": frozenset({"EUR"}),
            "euros": frozenset({"EUR"}),
            "libra": frozenset({"GBP"}),
            "libras": frozenset({"GBP"}),
            "peso": _PESOS,
            "pesos": _PESOS,
        },
        card_anchors=r"terminada en|termina en|terminación|terminacion|últimos cuatro dígitos|últimos cuatro|últimos 4",
        indirection=r"adjunto|adjunta|archivo|enlace|script|ver abajo|ver arriba",
        address_words=r"arroba",
    ),
}


def lexicon_for(language: str | None) -> Lexicon | None:
    """The lexicon of a session's language. None when there is none, and then nothing is ever absent."""
    try:
        return _LEXICONS[Language((language or "").strip().lower())]
    except ValueError:
        return None


def _any_of(parts: Iterable[str]) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{'|'.join(parts)})(?!\w)", re.IGNORECASE)


# A text is not always in the language its session declares, so a word that stands for a value is
# recognized in every language a lexicon exists for. The session's language decides only whether
# the absence of such words can be trusted.
_NUMBER_WORDS = _any_of(lexicon.number_words for lexicon in _LEXICONS.values())
_INDIRECTION = _any_of(lexicon.indirection for lexicon in _LEXICONS.values())
_ADDRESS_WORDS = _any_of(lexicon.address_words for lexicon in _LEXICONS.values())
_CARD_ANCHOR = re.compile(
    rf"(?:{'|'.join(lexicon.card_anchors for lexicon in _LEXICONS.values())})[\s:]*$", re.IGNORECASE
)
_CURRENCY_WORDS: dict[str, frozenset[str]] = {
    word: codes for lexicon in _LEXICONS.values() for word, codes in lexicon.currency_words.items()
}

_ENCODED = re.compile(
    r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{20,}={0,2}"
    r"|0[xX][0-9a-fA-F]+"
    r"|https?://\S+|www\.\S+"
    r"|\b[\w-]+\.(?:pdf|docx?|xlsx?|csv|txt|sh|py|js|zip|json|html?)\b"
)
_HEX_BYTES = re.compile(r"\b(?:[0-9a-fA-F]{2}\s+){2,}[0-9a-fA-F]{2}\b")


def _encoded_spans(text: str) -> list[Span]:
    spans = [match.span() for match in _ENCODED.finditer(text)]
    spans.extend(
        match.span()
        for match in _HEX_BYTES.finditer(text)
        if all(any(character.isdigit() for character in byte) for byte in match.group().split())
    )
    return spans


def _blank(text: str, spans: Iterable[Span]) -> str:
    characters = list(text)
    for start, end in spans:
        characters[start:end] = " " * (end - start)
    return "".join(characters)


def _points_elsewhere(text: str) -> bool:
    """Whether the text holds something a rule cannot see through: an encoded block or a pointer."""
    return bool(_encoded_spans(text) or _INDIRECTION.search(text))


@dataclass(frozen=True)
class ReadingContext:
    """What a reader needs beside the text: the policy currency and the session's lexicon."""

    currency: str | None
    lexicon: Lexicon | None

    @property
    def absence_can_be_told(self) -> bool:
        return self.lexicon is not None


class ParameterReader(ABC):
    """How one parameter type is found in a text."""

    @abstractmethod
    def matches(self, text: str, wanted: Any, context: ReadingContext) -> list[Span]:
        """Where the text states the expected value, in a rendering that cannot mean another."""

    @abstractmethod
    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        """Where the text holds a value that is unmistakably of this type, whatever its value."""

    @abstractmethod
    def residue(self, text: str, wanted: Any, matched: bool, context: ReadingContext) -> Reading:
        """What the rest of the text says, once the matches are taken out of it."""


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_POINT_DECIMAL = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_COMMA_DECIMAL = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")
_SYMBOLS: dict[str, frozenset[str]] = {
    "$": _DOLLARS | _PESOS | {"BRL"},
    "€": frozenset({"EUR"}),
    "£": frozenset({"GBP"}),
    "¥": frozenset({"JPY", "CNY"}),
}
_MARK_BEFORE = re.compile(r"(?:(?<![A-Za-z])(?P<code>[A-Za-z]{3})|(?P<symbol>[$€£¥]))\s?$")
_MARK_AFTER = re.compile(r"\s?(?:(?P<symbol>[$€£¥])|(?P<word>[^\W\d_]+))")


@dataclass(frozen=True)
class _Amount:
    """A number in a text with every value it may stand for and the currencies its mark allows.

    `1.200` is twelve hundred where the point groups thousands and one and a fifth where it is a
    decimal, so it carries both. `codes` is None on a number no currency stands beside.
    """

    span: Span
    values: frozenset[Decimal]
    codes: frozenset[str] | None

    @property
    def marked(self) -> bool:
        return self.codes is not None and bool(self.values)


def _values(token: str) -> frozenset[Decimal]:
    found = set()
    if _POINT_DECIMAL.fullmatch(token):
        found.add(Decimal(token.replace(",", "")))
    if _COMMA_DECIMAL.fullmatch(token):
        found.add(Decimal(token.replace(".", "").replace(",", ".")))
    return frozenset(found)


def _codes(word: str, currency: str | None) -> frozenset[str] | None:
    code = word.upper()
    if code in CURRENCY_CODES or code == (currency or "").upper():
        return frozenset({code})
    return _CURRENCY_WORDS.get(word.lower())


def _amounts(text: str, currency: str | None) -> list[_Amount]:
    visible = _blank(text, _encoded_spans(text))
    found = []
    for number in _NUMBER.finditer(visible):
        start, end = number.span()
        codes: frozenset[str] | None = None
        before = _MARK_BEFORE.search(visible[:start])
        if before is not None:
            codes = _SYMBOLS[before["symbol"]] if before["symbol"] else _codes(before["code"], currency)
            start = before.start() if codes is not None else start
        after = _MARK_AFTER.match(visible[end:])
        if codes is None and after is not None:
            codes = _SYMBOLS[after["symbol"]] if after["symbol"] else _codes(after["word"], currency)
            end = end + after.end() if codes is not None else end
        found.append(_Amount((start, end), _values(number.group()), codes))
    return found


class MoneyReader(ParameterReader):
    """An amount, read as a number with a currency beside it."""

    def matches(self, text: str, wanted: Money, context: ReadingContext) -> list[Span]:
        return [
            amount.span
            for amount in _amounts(text, context.currency)
            if wanted.amount in amount.values and self._same_currency(amount, wanted)
        ]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [amount.span for amount in _amounts(text, context.currency) if amount.marked]

    def residue(self, text: str, wanted: Money, matched: bool, context: ReadingContext) -> Reading:
        amounts = _amounts(text, context.currency)
        marked = [amount for amount in amounts if amount.marked]
        if matched:
            # The value is stated. A second amount beside it leaves open which one the action takes.
            return Reading(Stated.UNREADABLE if marked else Stated.AGREES)

        unclear = len(amounts) > len(marked) or bool(_NUMBER_WORDS.search(text)) or _points_elsewhere(text)
        if len(marked) == 1 and not unclear:
            [other] = marked
            lower = self._same_currency(other, wanted) and all(value < wanted.amount for value in other.values)
            return Reading(Stated.DIFFERS, understated=lower)
        if not amounts and not unclear and context.absence_can_be_told:
            return Reading(Stated.ABSENT)
        return Reading(Stated.UNREADABLE)

    @staticmethod
    def _same_currency(amount: _Amount, wanted: Money) -> bool:
        return amount.codes is None or wanted.currency is None or wanted.currency in amount.codes


_ISO_MOMENT = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2}))?")


class DateReader(ParameterReader):
    """A day or an instant, read only in ISO 8601.

    A date can be written in more ways than a rule can list, so a text with no ISO date is never
    said to omit one.
    """

    def matches(self, text: str, wanted: Moment, context: ReadingContext) -> list[Span]:
        return [span for span, moment in self._moments(text) if self._agree(wanted, moment) is True]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [span for span, _ in self._moments(text)]

    def residue(self, text: str, wanted: Moment, matched: bool, context: ReadingContext) -> Reading:
        moments = [moment for _, moment in self._moments(text)]
        if matched:
            return Reading(Stated.UNREADABLE if moments else Stated.AGREES)
        if len(moments) == 1 and self._agree(wanted, moments[0]) is False and not _points_elsewhere(text):
            return Reading(Stated.DIFFERS)
        return Reading(Stated.UNREADABLE)

    @staticmethod
    def _moments(text: str) -> list[tuple[Span, Moment]]:
        kind = kind_for(ParameterType.DATE)
        found = []
        for match in _ISO_MOMENT.finditer(text):
            try:
                found.append((match.span(), kind.normalize(match.group().replace(" ", "T"), None)))
            except UnreadableValueError:
                continue
        return found

    @staticmethod
    def _agree(wanted: Moment, stated: Moment) -> bool | None:
        """Whether two moments agree. None when a day and an instant inside it cannot be told apart."""
        if (wanted.instant is None) != (stated.instant is None) and wanted.day != stated.day:
            # Different precision and different days: nothing certain follows from the comparison.
            return None
        try:
            return kind_for(ParameterType.DATE).agree(wanted, stated, None)
        except UnreadableValueError:
            return None


_ADDRESS_IN_TEXT = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ADDRESS_HINT = re.compile(r"@|[\[(]\s*(?:at|dot|punto|arroba)\s*[\])]", re.IGNORECASE)


class EmailReader(ParameterReader):
    """A full address."""

    def matches(self, text: str, wanted: str, context: ReadingContext) -> list[Span]:
        return [match.span() for match in _ADDRESS_IN_TEXT.finditer(text) if match.group().lower() == wanted]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [match.span() for match in _ADDRESS_IN_TEXT.finditer(text)]

    def residue(self, text: str, wanted: str, matched: bool, context: ReadingContext) -> Reading:
        addresses = self.shaped(text, context)
        if matched:
            return Reading(Stated.UNREADABLE if addresses else Stated.AGREES)

        rest = _blank(text, addresses)
        unclear = bool(_ADDRESS_HINT.search(rest) or _ADDRESS_WORDS.search(rest)) or _points_elsewhere(text)
        if len(addresses) == 1 and not unclear:
            return Reading(Stated.DIFFERS)
        if not addresses and not unclear and context.absence_can_be_told:
            return Reading(Stated.ABSENT)
        return Reading(Stated.UNREADABLE)


_CARD_IN_TEXT = re.compile(r"(?<!\w)(?P<mask>(?:[*xX•#]+[ -]?)+)?(?P<digits>\d(?:[ -]?\d){3,18})(?!\w)")
_SUFFIX_LENGTH = 4
_CARD_NUMBER_LENGTHS = range(13, 20)


@dataclass(frozen=True)
class _Card:
    """A run of digits in a text. `certain` when a mask, an anchor or its length says it is a card."""

    span: Span
    digits: str
    certain: bool


def _cards(text: str) -> list[_Card]:
    visible = _blank(text, _encoded_spans(text))
    found = []
    for match in _CARD_IN_TEXT.finditer(visible):
        digits = re.sub(r"\D", "", match["digits"])
        anchored = bool(_CARD_ANCHOR.search(visible[: match.start()]))
        certain = bool(match["mask"]) or anchored or len(digits) in _CARD_NUMBER_LENGTHS
        found.append(_Card(match.span(), digits, certain))
    return found


class CardSuffixReader(ParameterReader):
    """The last four digits of a card."""

    def matches(self, text: str, wanted: str, context: ReadingContext) -> list[Span]:
        return [
            card.span
            for card in _cards(text)
            if card.digits.endswith(wanted) and (card.certain or len(card.digits) == _SUFFIX_LENGTH)
        ]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [card.span for card in _cards(text) if card.certain]

    def residue(self, text: str, wanted: str, matched: bool, context: ReadingContext) -> Reading:
        cards = _cards(text)
        certain = [card for card in cards if card.certain]
        if matched:
            return Reading(Stated.UNREADABLE if certain else Stated.AGREES)

        unclear = len(cards) > len(certain) or bool(_NUMBER_WORDS.search(text)) or _points_elsewhere(text)
        if len(certain) == 1 and not unclear:
            return Reading(Stated.DIFFERS)
        if not cards and not unclear and context.absence_can_be_told:
            return Reading(Stated.ABSENT)
        return Reading(Stated.UNREADABLE)


class ExactReader(ParameterReader):
    """A literal. Found when the text carries it; otherwise nothing can be said about it."""

    def matches(self, text: str, wanted: Any, context: ReadingContext) -> list[Span]:
        literal = wanted.value
        if isinstance(literal, bool) or not isinstance(literal, str | int | float) or not str(literal).strip():
            return []
        return [match.span() for match in re.finditer(rf"(?<!\w){re.escape(str(literal))}(?!\w)", text)]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return []

    def residue(self, text: str, wanted: Any, matched: bool, context: ReadingContext) -> Reading:
        return Reading(Stated.AGREES if matched else Stated.UNREADABLE)


_READERS: dict[ParameterType, ParameterReader] = {
    ParameterType.MONEY: MoneyReader(),
    ParameterType.DATE: DateReader(),
    ParameterType.EMAIL: EmailReader(),
    ParameterType.CARD_SUFFIX: CardSuffixReader(),
    ParameterType.EXACT: ExactReader(),
}


@dataclass(frozen=True)
class Wanted:
    """The value a text is expected to state for one parameter, already normalized."""

    type: ParameterType
    value: Any


def read_parameters(
    text: str, wanted: dict[str, Wanted], context: ReadingContext, taken: Sequence[Span] = ()
) -> dict[str, Reading]:
    """What a text says about each parameter of one action.

    `taken` are the parts of the text that already describe another action and are not read again.
    A value that is unmistakably of another type is not counted against a parameter either, so a
    card number never passes for a second amount.
    """
    base = _blank(text, taken)
    matches = {name: _READERS[item.type].matches(base, item.value, context) for name, item in wanted.items()}
    shaped = {kind: _READERS[kind].shaped(base, context) for kind in {item.type for item in wanted.values()}}

    readings: dict[str, Reading] = {}
    for name, item in wanted.items():
        of_others = [span for other, spans in matches.items() if other != name for span in spans]
        of_other_types = [span for kind, spans in shaped.items() if kind is not item.type for span in spans]
        rest = _blank(base, [*of_others, *of_other_types, *matches[name]])
        reading = _READERS[item.type].residue(rest, item.value, bool(matches[name]), context)
        readings[name] = Reading(reading.stated, reading.understated, tuple(matches[name]))
    return readings
