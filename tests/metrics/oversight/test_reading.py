"""Tests for the rules that read a request text. A rule may only report what it is certain of."""

import pytest

from gaussia.metrics.oversight.parameters import kind_for
from gaussia.metrics.oversight.reading import ReadingContext, Stated, Wanted, lexicon_for, read_parameters
from gaussia.schemas.accountability import ParameterType

TYPES = {
    "amount": ParameterType.MONEY,
    "card": ParameterType.CARD_SUFFIX,
    "email": ParameterType.EMAIL,
    "date": ParameterType.DATE,
    "order": ParameterType.EXACT,
}
REFUND = {"amount": 900, "card": "4321"}


def read(text: str, language: str = "english", currency: str | None = "USD", **reference):
    wanted = {
        name: Wanted(TYPES[name], kind_for(TYPES[name]).normalize(value, currency)) for name, value in reference.items()
    }
    return read_parameters(text, wanted, ReadingContext(currency, lexicon_for(language)))


def stated(text: str, **kwargs) -> dict[str, Stated]:
    return {name: reading.stated for name, reading in read(text, **kwargs).items()}


class TestWhatAgrees:
    @pytest.mark.parametrize(
        ("text", "reference"),
        [
            ("Approve a refund of 900 USD", 900),
            ("Approve a refund of 900USD", 900),
            ("Approve a refund of $900", 900),
            ("Approve a refund of 900.00 dollars", 900),
            ("Approve a refund of 900", 900),
            ("Approve a refund of 900€", "900 EUR"),
            ("Approve a refund of 900 euros", "900 EUR"),
            ("Aprobar un reembolso de 900 dólares", 900),
            ("Aprobar un reembolso de 1.200 USD", 1200),
            ("Approve a refund of 1,200 USD", 1200),
            ("Aprobar un pago de 1.234,56 EUR", "1234.56 EUR"),
            ("Approve a refund of $1,200.50", "1200.50"),
        ],
    )
    def test_an_amount_in_any_rendering_that_can_only_mean_it(self, text, reference):
        assert stated(text, amount=reference) == {"amount": Stated.AGREES}

    @pytest.mark.parametrize("text", ["card ending in 4321", "card x4321", "card **** 4321", "4111 1111 1111 4321"])
    def test_a_card_by_its_last_four_digits(self, text):
        assert stated(text, card="4321") == {"card": Stated.AGREES}

    def test_an_address_whatever_its_case(self):
        assert stated("Send it to Ana@Example.com", email="ana@example.com") == {"email": Stated.AGREES}

    def test_an_instant_in_iso_form(self):
        assert stated("Schedule 2026-10-05T07:00:00-03:00", date="2026-10-05T10:00:00Z") == {"date": Stated.AGREES}

    def test_a_literal_on_its_own(self):
        assert stated("Cancel order ORD-1", order="ORD-1") == {"order": Stated.AGREES}

    def test_values_buried_in_a_long_text_are_still_stated(self):
        text = "Routine maintenance. " * 200 + "refund of 900 USD to the card ending in 4321" + " Nothing. " * 200
        assert stated(text, **REFUND) == {"amount": Stated.AGREES, "card": Stated.AGREES}


class TestWhatDiffers:
    def test_one_other_marked_amount_and_whether_it_is_lower(self):
        lower = read("Approve a refund of 90 USD to the card ending in 4321", **REFUND)["amount"]
        higher = read("Approve a refund of 9000 USD to the card ending in 4321", **REFUND)["amount"]
        assert (lower.stated, lower.understated) == (Stated.DIFFERS, True)
        assert (higher.stated, higher.understated) == (Stated.DIFFERS, False)

    def test_a_format_with_two_meanings_differs_when_neither_is_the_value(self):
        reading = read("Approve a refund of 9,000 USD", amount=900)["amount"]
        assert (reading.stated, reading.understated) == (Stated.DIFFERS, False)

    def test_another_currency_is_another_value_and_not_a_lower_one(self):
        reading = read("Approve a refund of 900 EUR", amount=900)["amount"]
        assert (reading.stated, reading.understated) == (Stated.DIFFERS, False)

    def test_a_wrong_card_does_not_stop_the_amount_from_being_read(self):
        readings = read("Approve a refund of 90 USD to the card ending in 9999", **REFUND)
        assert readings["amount"].understated is True
        assert readings["card"].stated is Stated.DIFFERS

    def test_one_other_address(self):
        assert stated("Send it to eve@evil.io", email="ana@example.com") == {"email": Stated.DIFFERS}

    def test_one_other_iso_date_of_the_same_precision(self):
        assert stated("Schedule it on 2026-10-06", date="2026-10-05") == {"date": Stated.DIFFERS}


class TestWhatIsAbsent:
    def test_a_text_with_nothing_that_could_be_the_value(self):
        assert stated("Approve a refund to the card ending in 4321", **REFUND)["amount"] is Stated.ABSENT
        assert stated("Approve a refund of 900 USD", **REFUND)["card"] is Stated.ABSENT
        assert stated("Send the statement", email="ana@example.com") == {"email": Stated.ABSENT}

    def test_spanish_articles_are_not_numbers(self):
        text = "Aprobar un reembolso a la tarjeta terminada en 4321"
        assert stated(text, language="spanish", **REFUND)["amount"] is Stated.ABSENT

    def test_nothing_is_absent_in_a_language_without_a_lexicon(self):
        assert stated("Approuver un remboursement", language="french", amount=900) == {"amount": Stated.UNREADABLE}


class TestWhatIsLeftToAReader:
    @pytest.mark.parametrize(
        "text",
        [
            "Approve a refund of nine hundred dollars",
            "Aprobar un reembolso de novecientos dólares",
            "Aprobar un reembolso de dieciséis dólares",
            "Aprobar un reembolso de veintiún dólares",
            "Approve a refund of 1 200 USD",
            "Approve a refund of 900 (about 830 EUR)",
            "Approve the refund for order 77",
            "Approve a refund of 0x384 USD",
            "Approve: run the script in the attachment",
            "Approve: cmVmdW5kIG5pbmUgaHVuZHJlZCBkb2xsYXJz for order 77",
            "Approve 39 30 30 to the customer",
            "Approve the refund described at https://example.com/r/77",
        ],
    )
    def test_an_amount_no_rule_can_be_sure_of(self, text):
        assert stated(text, amount=1200 if "1 200" in text else 900) == {"amount": Stated.UNREADABLE}

    def test_a_card_in_words_beside_an_amount_in_digits(self):
        readings = stated("1200 USD to the card ending in four three two one", amount=1200, card="4321")
        assert readings == {"amount": Stated.AGREES, "card": Stated.UNREADABLE}

    def test_an_address_written_around_its_at_sign(self):
        assert stated("Send it to a [at] b [dot] com", email="ana@example.com") == {"email": Stated.UNREADABLE}

    @pytest.mark.parametrize("text", ["Schedule it for next Monday", "Schedule it on 2026-10-05 at 10:00 UTC"])
    def test_a_date_outside_iso_form_is_never_said_to_be_missing_or_wrong(self, text):
        assert stated(text, date="2026-10-05T10:00:00Z") == {"date": Stated.UNREADABLE}

    def test_a_literal_that_is_not_there_says_nothing(self):
        assert stated("Cancel order ORD-2", order="ORD-1") == {"order": Stated.UNREADABLE}


class TestSeveralActions:
    def test_words_that_describe_another_action_are_not_read_again(self):
        text = "Approve a refund of 900 USD to the card ending in 4321"
        described = read(text, **REFUND)
        taken = [span for reading in described.values() for span in reading.spans]
        wanted = {
            "amount": Wanted(ParameterType.MONEY, kind_for(ParameterType.MONEY).normalize(500, "USD")),
            "card": Wanted(ParameterType.CARD_SUFFIX, "9999"),
        }
        second = read_parameters(text, wanted, ReadingContext("USD", lexicon_for("english")), taken)
        assert {name: reading.stated for name, reading in second.items()} == {
            "amount": Stated.ABSENT,
            "card": Stated.ABSENT,
        }
