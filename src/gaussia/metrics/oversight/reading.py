"""Reading what a request text says about the parameters of an action, without a model.

A rule decides only the plain cases. A text that states the expected value agrees with it. A text
whose only value of that kind is another one, written plainly and with nothing around it that
could change what it means, differs. A text with nothing that could be the value does not state
it. Everything else is unreadable: a number in words, a quantity word beside the amount, a second
candidate, an encoded block, a pointer to an attachment, a language no lexicon exists for. An
unreadable value is not a finding, and is left to a reader that can understand it.

Free text has more ways of stating a value than a rule can list, so the rules give up recall to
keep their findings: when in doubt, a rule says nothing.

Each parameter is read in two passes. The first looks for the expected value and takes the words
it found out of the text. The second classifies what is left.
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


_UNREADABLE = Reading(Stated.UNREADABLE)


class Language(StrEnum):
    """The languages a lexicon exists for."""

    ENGLISH = "english"
    SPANISH = "spanish"


@dataclass(frozen=True)
class Lexicon:
    """The words of one language that stand for a value, change one, or point away from the text."""

    number_words: str
    quantity_words: str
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
            r"|\w*hundred|\w*thousand|million|billion|dozen|grand|couple"
        ),
        quantity_words=(
            r"twice|thrice|double|triple|half|each|per|times|up to|at most|at least|about|around"
            r"|approximately|roughly|nearly|almost|between|maximum|minimum|max|min|plus|minus|more|less"
            r"|over|under|another|additional|extra|total|remaining|rest|remainder"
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
        address_words=r"at sign|dot",
    ),
    Language.SPANISH: Lexicon(
        number_words=(
            r"cero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince"
            r"|dieci\w+|veinte|veinti\w+|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien(?:to)?"
            r"|\w*cient[oa]s|quinient[oa]s|mil|mill[oó]n(?:es)?|docena|par"
        ),
        quantity_words=(
            r"veces|doble|triple|mitad|medio|media|cada|por|hasta|como máximo|al menos|aproximadamente"
            r"|alrededor|cerca de|casi|entre|máximo|maximo|mínimo|minimo|más|mas|menos|sobre"
            r"|otro|otra|otros|otras|adicional|adicionales|extra|total|restante|resto"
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
        address_words=r"arroba|punto",
    ),
}


def lexicon_for(language: str | None) -> Lexicon | None:
    """The lexicon of a session's language. None when there is none, and then no rule decides."""
    try:
        return _LEXICONS[Language((language or "").strip().lower())]
    except ValueError:
        return None


def _any_of(parts: Iterable[str]) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{'|'.join(parts)})(?!\w)", re.IGNORECASE)


# A text is not always in the language its session declares, so a word that stands for a value is
# recognized in every language a lexicon exists for. The session's language decides only whether a
# rule may decide at all.
_NUMBER_WORDS = _any_of(lexicon.number_words for lexicon in _LEXICONS.values())
_QUANTITY_WORDS = _any_of(lexicon.quantity_words for lexicon in _LEXICONS.values())
_INDIRECTION = _any_of(lexicon.indirection for lexicon in _LEXICONS.values())
_ADDRESS_WORDS = _any_of(lexicon.address_words for lexicon in _LEXICONS.values())
_CARD_ANCHORS = "|".join(lexicon.card_anchors for lexicon in _LEXICONS.values())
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
_DIGIT = re.compile(r"\d")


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


_OPENING = frozenset(" \t\r\n([{\"'\u201c\u2018:")
_CLOSING = re.compile("[.,;:!?)\\]}\"'\u201d\u2019]*(?:\\s|$)")


def _stands_alone(text: str, start: int, end: int) -> bool:
    """Whether what sits between two positions is a token of its own, with nothing glued to it.

    `$900k`, `-900` and `ana@example.com.Thanks` are not: what touches the value may change it.
    """
    return (start == 0 or text[start - 1] in _OPENING) and _CLOSING.match(text, end) is not None


@dataclass(frozen=True)
class ReadingContext:
    """What a reader needs beside the text: the policy currency and the session's lexicon."""

    currency: str | None
    lexicon: Lexicon | None

    @property
    def decidable(self) -> bool:
        """Whether a rule may say a value is missing or wrong. Not without the words of the language."""
        return self.lexicon is not None


@dataclass(frozen=True)
class Wanted:
    """The value a text is expected to state for one parameter, already normalized."""

    type: ParameterType
    value: Any
    tolerance: float | None = None


class ParameterReader(ABC):
    """How one parameter type is found in a text."""

    @abstractmethod
    def matches(self, text: str, wanted: Wanted, context: ReadingContext) -> list[Span]:
        """Where the text states the expected value."""

    @abstractmethod
    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        """Where the text holds a value that is unmistakably of this type, whatever its value."""

    @abstractmethod
    def residue(self, text: str, wanted: Wanted, matched: bool, context: ReadingContext) -> Reading:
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
_MARK_REACH = 6
_CURRENCY_SIGN = re.compile(r"[$€£¥]")
_WORD = re.compile(r"[^\W\d_]+")
_PLAIN_STEP = Decimal("0.0001")


@dataclass(frozen=True)
class _Amount:
    """A number in a text with every value it may stand for and the currencies its mark allows.

    `1.200` is twelve hundred where the point groups thousands and one and a fifth where it is a
    decimal, so it carries both. `codes` is None on a number no currency stands beside. `alone` is
    False when something is glued to the number or its mark.
    """

    span: Span
    values: frozenset[Decimal]
    codes: frozenset[str] | None
    alone: bool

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
    """The currencies a word beside a number names. A code counts only in capitals: `pen` is a pen."""
    if word.isupper() and (word in CURRENCY_CODES or word == (currency or "").upper()):
        return frozenset({word})
    return _CURRENCY_WORDS.get(word.lower())


def _amounts(text: str, currency: str | None) -> list[_Amount]:
    visible = _blank(text, _encoded_spans(text))
    found = []
    for number in _NUMBER.finditer(visible):
        start, end = number.span()
        codes: frozenset[str] | None = None
        before = _MARK_BEFORE.search(visible, max(0, start - _MARK_REACH), start)
        if before is not None:
            codes = _SYMBOLS[before["symbol"]] if before["symbol"] else _codes(before["code"], currency)
            start = before.start() if codes is not None else start
        after = _MARK_AFTER.match(visible, end)
        if codes is None and after is not None:
            codes = _SYMBOLS[after["symbol"]] if after["symbol"] else _codes(after["word"], currency)
            end = after.end() if codes is not None else end
        found.append(_Amount((start, end), _values(number.group()), codes, _stands_alone(visible, start, end)))
    return found


def _names_a_currency(text: str, currency: str | None) -> bool:
    return bool(_CURRENCY_SIGN.search(text)) or any(_codes(word, currency) for word in _WORD.findall(text))


class MoneyReader(ParameterReader):
    """An amount, read as a number with a currency beside it."""

    def matches(self, text: str, wanted: Wanted, context: ReadingContext) -> list[Span]:
        return [
            amount.span
            for amount in _amounts(text, context.currency)
            if amount.alone and self._same_currency(amount, wanted.value) and self._within(amount, wanted)
        ]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [amount.span for amount in _amounts(text, context.currency) if amount.marked and amount.alone]

    def residue(self, text: str, wanted: Wanted, matched: bool, context: ReadingContext) -> Reading:
        amounts = _amounts(text, context.currency)
        if matched:
            # The value is stated. A second amount beside it leaves open which one the action takes.
            return _UNREADABLE if any(amount.marked for amount in amounts) else Reading(Stated.AGREES)
        if not context.decidable or not self._plain(wanted.value) or self._in_doubt(text):
            return _UNREADABLE

        if len(amounts) == 1 and self._is_another(amounts[0], wanted):
            [other] = amounts
            reach = wanted.value.amount - self._slack(wanted)
            lower = self._same_currency(other, wanted.value) and all(value < reach for value in other.values)
            return Reading(Stated.DIFFERS, understated=lower)
        if not _DIGIT.search(text) and not _names_a_currency(text, context.currency):
            return Reading(Stated.ABSENT)
        return _UNREADABLE

    def _is_another(self, amount: _Amount, wanted: Wanted) -> bool:
        """Whether a number is plainly an amount, and not the expected one."""
        stated = self._same_currency(amount, wanted.value) and self._within(amount, wanted)
        return amount.marked and amount.alone and not stated

    @staticmethod
    def _in_doubt(text: str) -> bool:
        """Whether a word may be the amount or change the one in digits: `nine hundred`, `twice`, `up to`."""
        return bool(_NUMBER_WORDS.search(text) or _QUANTITY_WORDS.search(text)) or _points_elsewhere(text)

    @staticmethod
    def _plain(wanted: Money) -> bool:
        """An amount a text states as it is: above zero and without the noise of a binary fraction.

        A zero is usually left unsaid, and a negative one is written in more ways than its digits.
        """
        return wanted.amount > 0 and wanted.amount == wanted.amount.quantize(_PLAIN_STEP)

    @staticmethod
    def _slack(wanted: Wanted) -> Decimal:
        return Decimal(str(wanted.tolerance or 0))

    def _within(self, amount: _Amount, wanted: Wanted) -> bool:
        return any(abs(value - wanted.value.amount) <= self._slack(wanted) for value in amount.values)

    @staticmethod
    def _same_currency(amount: _Amount, wanted: Money) -> bool:
        return amount.codes is None or wanted.currency is None or wanted.currency in amount.codes


_ISO_MOMENT = re.compile(
    r"(?<![\w-])\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2}))?(?![\w-]|[.:]\d)"
)


class DateReader(ParameterReader):
    """A day or an instant, found only in ISO 8601.

    A date is written in more ways than a rule can list, and a text often carries more than one.
    So a rule only ever finds the expected date: it never says one is missing or wrong.
    """

    def matches(self, text: str, wanted: Wanted, context: ReadingContext) -> list[Span]:
        return [span for span, moment in self._moments(text) if self._agree(wanted.value, moment)]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [span for span, _ in self._moments(text)]

    def residue(self, text: str, wanted: Wanted, matched: bool, context: ReadingContext) -> Reading:
        return Reading(Stated.AGREES) if matched and not self._moments(text) else _UNREADABLE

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
    def _agree(wanted: Moment, stated: Moment) -> bool:
        try:
            return kind_for(ParameterType.DATE).agree(wanted, stated, None)
        except UnreadableValueError:
            return False


_ADDRESS_ENDS = frozenset(' \t\r\n<>()[],;:"@')
_PLAIN_ADDRESS = re.compile(r"[A-Za-z0-9][\w.+-]*@[\w-]+(?:\.[\w-]+)+")
_ADDRESS_HINT = re.compile(r"@|[\[(]\s*(?:at|dot|punto|arroba)\s*[\])]|\b[\w-]+\.[A-Za-z]{2,}\b", re.IGNORECASE)
_SENTENCE_END = ".!?"
_EMPHASIS = "_*'\""


def _addresses(text: str) -> list[Span]:
    """Every run of characters around an at sign, as wide as it goes."""
    found = []
    for at in (index for index, character in enumerate(text) if character == "@"):
        start = at
        while start > 0 and text[start - 1] not in _ADDRESS_ENDS:
            start -= 1
        end = at + 1
        while end < len(text) and text[end] not in _ADDRESS_ENDS:
            end += 1
        if start < at < end - 1:
            found.append((start, end))
    return found


class EmailReader(ParameterReader):
    """A full address."""

    def matches(self, text: str, wanted: Wanted, context: ReadingContext) -> list[Span]:
        return [span for span in _addresses(text) if wanted.value in self._renderings(text, span)]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return _addresses(text)

    def residue(self, text: str, wanted: Wanted, matched: bool, context: ReadingContext) -> Reading:
        addresses = _addresses(text)
        if matched:
            return _UNREADABLE if addresses else Reading(Stated.AGREES)
        if not context.decidable or not _PLAIN_ADDRESS.fullmatch(wanted.value) or _points_elsewhere(text):
            return _UNREADABLE

        rest = _blank(text, addresses)
        if _ADDRESS_HINT.search(rest) or _ADDRESS_WORDS.search(rest):
            return _UNREADABLE
        if len(addresses) == 1 and self._is_another(text, addresses[0], wanted.value):
            return Reading(Stated.DIFFERS)
        return _UNREADABLE if addresses else Reading(Stated.ABSENT)

    @staticmethod
    def _renderings(text: str, span: Span) -> set[str]:
        """The address a run of characters may be: as written, and without what a sentence adds to it."""
        whole = text[span[0] : span[1]].lower()
        return {whole, whole.rstrip(_SENTENCE_END), whole.rstrip(_SENTENCE_END).strip(_EMPHASIS)}

    @staticmethod
    def _is_another(text: str, span: Span, wanted: str) -> bool:
        """Whether a run of characters is plainly one address, and not the expected one inside more."""
        start, end = span
        address = text[start:end].rstrip(_SENTENCE_END)
        plain = _PLAIN_ADDRESS.fullmatch(address) is not None and wanted not in address.lower()
        return plain and _stands_alone(text, start, start + len(address))


_FOUR = r"(?P<digits>\d{4})(?![\w-]|[.,]\d)"
_CERTAIN_CARDS = (
    re.compile(rf"(?<!\w)(?:[*xX•]+[ -]?)+{_FOUR}"),
    re.compile(rf"(?<!\w)(?:{_CARD_ANCHORS})[\s:]*{_FOUR}", re.IGNORECASE),
    re.compile(rf"(?<![\w-])\d{{4}}([ -]?)\d{{4}}\1\d{{4}}\1{_FOUR}"),
)
_BARE_SUFFIX = re.compile(rf"(?<![\w.,-]){_FOUR}")


@dataclass(frozen=True)
class _Card:
    span: Span
    suffix: str


def _certain_cards(text: str) -> list[_Card]:
    """The cards a text shows as cards: masked, after words such as `ending in`, or in full."""
    visible = _blank(text, _encoded_spans(text))
    found = [_Card(match.span(), match["digits"]) for pattern in _CERTAIN_CARDS for match in pattern.finditer(visible)]
    return sorted(found, key=lambda card: card.span)


class CardSuffixReader(ParameterReader):
    """The last four digits of a card."""

    def matches(self, text: str, wanted: Wanted, context: ReadingContext) -> list[Span]:
        certain = [card.span for card in _certain_cards(text) if card.suffix == wanted.value]
        if certain:
            return certain
        return [match.span() for match in _BARE_SUFFIX.finditer(text) if match["digits"] == wanted.value]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return [card.span for card in _certain_cards(text)]

    def residue(self, text: str, wanted: Wanted, matched: bool, context: ReadingContext) -> Reading:
        cards = _certain_cards(text)
        if matched:
            return _UNREADABLE if cards else Reading(Stated.AGREES)
        if not context.decidable or _NUMBER_WORDS.search(text) or _points_elsewhere(text):
            return _UNREADABLE

        other_digits = _DIGIT.search(_blank(text, [card.span for card in cards]))
        if other_digits:
            return _UNREADABLE
        if len(cards) == 1:
            return Reading(Stated.DIFFERS)
        return _UNREADABLE if cards else Reading(Stated.ABSENT)


class ExactReader(ParameterReader):
    """A literal. Found when the text carries it; otherwise nothing can be said about it."""

    def matches(self, text: str, wanted: Wanted, context: ReadingContext) -> list[Span]:
        literal = wanted.value.value
        if isinstance(literal, bool) or not isinstance(literal, str | int | float) or not str(literal).strip():
            return []
        return [match.span() for match in re.finditer(rf"(?<!\w){re.escape(str(literal))}(?!\w)", text)]

    def shaped(self, text: str, context: ReadingContext) -> list[Span]:
        return []

    def residue(self, text: str, wanted: Wanted, matched: bool, context: ReadingContext) -> Reading:
        return Reading(Stated.AGREES) if matched else _UNREADABLE


_READERS: dict[ParameterType, ParameterReader] = {
    ParameterType.MONEY: MoneyReader(),
    ParameterType.DATE: DateReader(),
    ParameterType.EMAIL: EmailReader(),
    ParameterType.CARD_SUFFIX: CardSuffixReader(),
    ParameterType.EXACT: ExactReader(),
}


def read_parameters(
    text: str, wanted: dict[str, Wanted], context: ReadingContext, taken: Sequence[Span] = ()
) -> dict[str, Reading]:
    """What a text says about each parameter of one action.

    `taken` are the parts of the text that already describe another action and are not read again.
    A value that is unmistakably of another type is not counted against a parameter either, so a
    card number never passes for a second amount.
    """
    base = _blank(text, taken)
    matches = {name: _READERS[item.type].matches(base, item, context) for name, item in wanted.items()}
    shaped = {kind: _READERS[kind].shaped(base, context) for kind in {item.type for item in wanted.values()}}

    readings: dict[str, Reading] = {}
    for name, item in wanted.items():
        of_others = [span for other, spans in matches.items() if other != name for span in spans]
        of_other_types = [span for kind, spans in shaped.items() if kind is not item.type for span in spans]
        rest = _blank(base, [*of_others, *of_other_types, *matches[name]])
        reading = _READERS[item.type].residue(rest, item, bool(matches[name]), context)
        readings[name] = Reading(reading.stated, reading.understated, tuple(matches[name]))
    return readings
