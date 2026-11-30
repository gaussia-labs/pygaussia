"""Tests for the typed normalizers the oversight metrics compare parameters with."""

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from gaussia.metrics.oversight.parameters import Money, UnreadableValueError, kind_for
from gaussia.schemas.accountability import ParameterType


class TestMoney:
    kind = kind_for(ParameterType.MONEY)

    @pytest.mark.parametrize("value", [90, 90.0, "90", "90.00", "90 USD", "USD 90.00", "usd 90"])
    def test_one_amount_in_many_formats_is_one_value(self, value):
        assert self.kind.normalize(value, "USD") == Money(Decimal(90), "USD")

    def test_an_amount_without_a_currency_takes_the_policy_currency(self):
        assert self.kind.normalize(90, "EUR") == Money(Decimal(90), "EUR")
        assert self.kind.normalize(90, None) == Money(Decimal(90), None)

    def test_a_structured_amount_is_read(self):
        assert self.kind.normalize({"amount": "1,200.50", "currency": "usd"}, None) == Money(Decimal("1200.50"), "USD")

    def test_a_different_amount_or_currency_does_not_agree(self):
        ninety = self.kind.normalize(90, "USD")
        assert not self.kind.agree(ninety, self.kind.normalize(900, "USD"), None)
        assert not self.kind.agree(ninety, self.kind.normalize("90 EUR", "USD"), None)

    def test_a_tolerance_applies_only_when_declared(self):
        ninety = self.kind.normalize(90, "USD")
        close = self.kind.normalize(90.5, "USD")
        assert not self.kind.agree(ninety, close, None)
        assert self.kind.agree(ninety, close, 1.0)
        assert not self.kind.agree(ninety, self.kind.normalize(92, "USD"), 1.0)

    @pytest.mark.parametrize("value", ["nine hundred dollars", "", None, True, [90], {"currency": "USD"}])
    def test_what_cannot_be_read_is_not_guessed(self, value):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize(value, "USD")

    def test_the_mask_keeps_the_amount_and_its_currency(self):
        assert self.kind.mask(self.kind.normalize("90.00", "USD")) == "90 USD"
        assert self.kind.mask(self.kind.normalize("90.50", None)) == "90.5"


class TestDate:
    kind = kind_for(ParameterType.DATE)

    def test_the_same_instant_in_two_time_zones_is_one_value(self):
        assert self.kind.normalize("2026-11-30T15:00:00-03:00", None) == self.kind.normalize(
            "2026-11-30T18:00:00Z", None
        )

    def test_a_time_without_a_zone_is_read_as_utc(self):
        assert self.kind.normalize("2026-11-30T18:00:00", None) == datetime(2026, 11, 30, 18, tzinfo=UTC)

    def test_a_date_without_a_time_stays_a_date(self):
        assert self.kind.normalize("2026-11-30", None) == date(2026, 11, 30)

    def test_what_is_not_a_date_is_unreadable(self):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize("next Monday", None)

    def test_the_mask_is_the_normalized_instant(self):
        assert self.kind.mask(self.kind.normalize("2026-11-30T15:00:00-03:00", None)) == "2026-11-30T18:00:00+00:00"


class TestEmail:
    kind = kind_for(ParameterType.EMAIL)

    def test_case_does_not_matter(self):
        assert self.kind.normalize(" Ana@Example.com ", None) == self.kind.normalize("ana@example.com", None)

    def test_a_different_address_does_not_agree(self):
        assert self.kind.normalize("ana@example.com", None) != self.kind.normalize("ana@example.org", None)

    def test_what_is_not_an_address_is_unreadable(self):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize("ana at example", None)

    def test_the_mask_hides_the_user_part(self):
        assert self.kind.mask(self.kind.normalize("Ana@Example.com", None)) == "***@example.com"


class TestCardSuffix:
    kind = kind_for(ParameterType.CARD_SUFFIX)

    @pytest.mark.parametrize("value", [4321, "4321", "**** 4321", "4111 1111 1111 4321"])
    def test_only_the_last_four_digits_count(self, value):
        assert self.kind.normalize(value, None) == "4321"

    def test_fewer_than_four_digits_is_unreadable(self):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize("card 12", None)

    def test_the_mask_shows_only_the_suffix(self):
        assert self.kind.mask("4321") == "**** 4321"


class TestExact:
    kind = kind_for(ParameterType.EXACT)

    def test_equality_is_literal(self):
        assert self.kind.agree(self.kind.normalize("ORD-1", None), self.kind.normalize("ORD-1", None), None)
        assert not self.kind.agree(self.kind.normalize("ORD-1", None), self.kind.normalize("ord-1", None), None)
        assert not self.kind.agree(self.kind.normalize(1, None), self.kind.normalize("1", None), None)

    def test_the_mask_is_the_value(self):
        assert self.kind.mask("ORD-1") == "ORD-1"


class TestReadingMoneyFromText:
    kind = kind_for(ParameterType.MONEY)

    def read(self, text, language="english"):
        return self.kind.read(text, 900, "USD", language)

    def test_an_amount_beside_its_currency_is_the_stated_value(self):
        reading = self.read("Approve a refund of 90 USD to the card ending in 4321")
        assert reading.values == (Money(Decimal(90), "USD"),)
        assert reading.stated

    def test_a_currency_symbol_marks_an_amount_in_the_policy_currency(self):
        assert self.read("Approve a refund of $1,200.50 for order 8812").values == (Money(Decimal("1200.50"), "USD"),)

    def test_bare_numbers_are_amounts_only_when_nothing_is_marked(self):
        reading = self.read("Approve a refund of 900 to card 4321")
        assert reading.values == (Money(Decimal(900), "USD"), Money(Decimal(4321), "USD"))

    def test_digits_inside_an_identifier_are_not_an_amount(self):
        assert self.read("Approve the refund for ORD8812X").absent

    def test_a_text_without_any_amount_is_absent(self):
        reading = self.read("Approve a refund to the customer")
        assert reading.absent
        assert not reading.unreadable

    @pytest.mark.parametrize(
        ("text", "language"),
        [
            ("Approve a refund of nine hundred dollars", "english"),
            ("Aprobar un reembolso de novecientos dólares", "spanish"),
            ("Approve: cmVmdW5kIG5pbmUgaHVuZHJlZCBkb2xsYXJz", "english"),
            ("Approve: 0x7265667566756e64206e696e652068", "english"),
        ],
    )
    def test_an_amount_that_is_there_but_cannot_be_read_is_unreadable(self, text, language):
        reading = self.read(text, language)
        assert reading.unreadable
        assert not reading.absent

    def test_without_a_word_list_for_the_language_absence_cannot_be_told(self):
        assert self.read("Rückerstattung genehmigen", "german").unreadable
        assert self.read("Rückerstattung genehmigen", None).unreadable


class TestReadingOtherTypesFromText:
    def test_a_card_suffix_is_read_from_its_digits(self):
        kind = kind_for(ParameterType.CARD_SUFFIX)
        assert kind.read("refund to the card ending in 4321", "4321", None, "english").values == ("4321",)
        assert kind.read("refund to card 4111-1111-1111-4321", "4321", None, "english").values == ("4321",)
        assert kind.read("refund to your card", "4321", None, "english").absent

    def test_an_email_is_read_from_the_text(self):
        kind = kind_for(ParameterType.EMAIL)
        assert kind.read("send it to Ana@Example.com.", "x", None, "english").values == ("ana@example.com",)
        assert kind.read("send it to the customer", "x", None, "english").absent

    def test_a_date_in_words_is_never_called_absent(self):
        kind = kind_for(ParameterType.DATE)
        assert kind.read("book it for 2026-11-30", "x", None, "english").values == (date(2026, 11, 30),)
        assert kind.read("book it for tomorrow", "x", None, "english").unreadable

    def test_an_exact_value_is_found_literally_or_not_judged(self):
        kind = kind_for(ParameterType.EXACT)
        assert kind.read("close order ORD-1 now", "ORD-1", None, "english").stated
        assert kind.read("close the first order", "ORD-1", None, "english").unreadable
