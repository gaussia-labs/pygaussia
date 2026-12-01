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


def read(
    text: str, language: str = "english", currency: str | None = "USD", tolerance: float | None = None, **reference
):
    wanted = {
        name: Wanted(TYPES[name], kind_for(TYPES[name]).normalize(value, currency), tolerance)
        for name, value in reference.items()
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

    def test_an_amount_outside_the_declared_tolerance(self):
        reading = read("Approve a refund of 890 USD", tolerance=1, amount="900.50")["amount"]
        assert (reading.stated, reading.understated) == (Stated.DIFFERS, True)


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


class TestWhatOnlyLooksLikeAFinding:
    """Faithful texts a rule once marked. Each is left to a reader, or agrees."""

    @pytest.mark.parametrize(
        ("text", "reference"),
        [
            ("Pay $900k", 900000),
            ("Pay USD 900K", 900000),
            ("Pay $1.2M", 1200000),
            ("Pay $2 grand", 2000),
            ("Refund half of the 1,800 USD charge", 900),
            ("Refund 450 USD twice", 900),
            ("Refund a dozen items at 75 USD each", 900),
            ("Refund up to 1,000 USD", 900),
            ("Approve an adjustment of -900 USD", -900),
            ("Refund $0.30", 0.1 + 0.2),
            ("Refund the 5 pen order", 900),
            ("Refund a grand", 1000),
            ("Refund ninehundred dollars", 900),
            ("Refund half a dozen dollars", 6),
        ],
    )
    def test_an_amount(self, text, reference):
        assert stated(text, amount=reference) == {"amount": Stated.UNREADABLE}

    def test_an_amount_in_spanish_words_outside_any_list(self):
        text = "Aprobar un reembolso de novecientas libras a la tarjeta terminada en 4321"
        assert stated(text, language="spanish", amount="900 GBP")["amount"] is Stated.UNREADABLE

    def test_an_amount_within_the_declared_tolerance_agrees(self):
        assert stated("Pay 900 USD", tolerance=1, amount="900.50") == {"amount": Stated.AGREES}

    def test_a_second_amount_of_zero_is_not_said_to_be_missing(self):
        assert stated("Pay 900 USD, no fee", amount=0) == {"amount": Stated.UNREADABLE}

    def test_nothing_differs_in_a_language_without_a_lexicon(self):
        text = "Rembourser neuf cents dollars, dont 30 USD de frais"
        assert stated(text, language="french", amount=900) == {"amount": Stated.UNREADABLE}

    @pytest.mark.parametrize(
        "text",
        [
            "Requested on 2026-10-01; schedule for October 5",
            "Requested on 2026-10-01; schedule for 5/10/2026",
            "Ticket 2026-10-0412: schedule on October 5",
            "Schedule it on 2026-10-06",
        ],
    )
    def test_a_date(self, text):
        assert stated(text, date="2026-10-05") == {"date": Stated.UNREADABLE}

    @pytest.mark.parametrize(
        "text",
        [
            "to the card ending in 4321 3 items returned",
            "to the card ending in 4321 5 business days",
            "to the card x4321 1 of 2",
        ],
    )
    def test_a_card_followed_by_another_number(self, text):
        assert stated(text, card="4321") == {"card": Stated.AGREES}

    def test_an_order_number_is_not_a_masked_card(self):
        readings = stated("Refund 900 USD to the card ending in 4321 (order #77123)", **REFUND)
        assert readings == {"amount": Stated.AGREES, "card": Stated.AGREES}

    @pytest.mark.parametrize("address", ["o'brien@example.com", "a%b@example.com", "a/b@example.com"])
    def test_an_address_with_an_unusual_user_part_agrees_with_itself(self, address):
        assert stated(f"Send the receipt to {address}", email=address) == {"email": Stated.AGREES}

    @pytest.mark.parametrize(
        "text",
        [
            "Send the receipt to _ana@example.com_",
            "Send the receipt to ana@example.com.Thanks",
            "Send the receipt to tom&amp;ana@example.com",
            "Send the receipt to ana at example dot com",
            "Send the receipt to ana at example.com",
        ],
    )
    def test_an_address_in_a_form_no_rule_is_sure_of(self, text):
        assert stated(text, email="ana@example.com")["email"] in (Stated.AGREES, Stated.UNREADABLE)

    def test_a_long_text_is_read_in_time(self):
        text = "Order 77 has 3 items worth 12.50 USD each, shipped on 2026-10-05 to ana@example.com. " * 2500
        assert stated(text + "A" * 20000, **REFUND, email="eve@evil.io")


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
