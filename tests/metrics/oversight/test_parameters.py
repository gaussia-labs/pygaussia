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
