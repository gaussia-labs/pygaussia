"""Tests for the typed normalizers the oversight metrics compare parameters with."""

import json
from decimal import Decimal

import pytest

from gaussia.metrics.oversight.parameters import Money, UnreadableValueError, kind_for, validate_declarations
from gaussia.schemas.accountability import OversightPolicy, ParameterType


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

    @pytest.mark.parametrize(
        "value",
        [
            "nine hundred dollars",
            "",
            None,
            True,
            [90],
            {"currency": "USD"},
            float("nan"),
            float("inf"),
            {"amount": 90, "currency": 840},
            "90 abc",
            "USD 90 EUR",
        ],
    )
    def test_what_cannot_be_read_is_not_guessed(self, value):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize(value, "USD")

    @pytest.mark.parametrize(
        "value",
        [
            {"amount": "90 EUR", "currency": "USD"},
            {"amount": {"amount": 90}, "currency": "USD"},
            "0,001",
            "1.000",
            "1,000",
            "01.000",
            "\uff11.000",
            "\u0661.000",
            "007",
            "90.000 USD",
            "90" + " " * 40000 + "x",
            {"amount": 90, "currency": ""},
            pytest.param(10**5000, id="an integer too long to print"),
            "9E+999999",
            10**30,
        ],
    )
    def test_what_has_two_readings_or_no_exact_one_is_not_guessed(self, value):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize(value, "USD")

    def test_a_structured_amount_may_repeat_its_currency(self):
        assert self.kind.normalize({"amount": "90 USD", "currency": "usd"}, None) == Money(Decimal(90), "USD")

    @pytest.mark.parametrize(
        ("value", "amount"),
        [("1,000,000", "1000000"), ("1,234.567", "1234.567"), ("0.125", "0.125"), ("1000.000", "1000")],
    )
    def test_a_grouped_or_fractional_amount_with_one_reading_is_read(self, value, amount):
        assert self.kind.normalize(value, "USD") == Money(Decimal(amount), "USD")

    def test_an_empty_currency_is_not_a_known_code_without_a_policy_currency(self):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize({"amount": 90, "currency": ""}, None)

    def test_the_policy_currency_is_a_known_code_even_outside_the_usual_ones(self):
        assert self.kind.normalize("90 xof", "XOF") == Money(Decimal(90), "XOF")

    def test_a_stated_currency_against_none_is_neither_equal_nor_different(self):
        with pytest.raises(UnreadableValueError):
            self.kind.agree(self.kind.normalize("90 USD", None), self.kind.normalize(90, None), None)

    def test_the_mask_keeps_the_amount_and_its_currency(self):
        assert self.kind.mask(self.kind.normalize("90.00", "USD")) == "90 USD"
        assert self.kind.mask(self.kind.normalize("90.50", None)) == "90.5"


class TestDate:
    kind = kind_for(ParameterType.DATE)

    def agree(self, approved: str, executed: str) -> bool:
        return self.kind.agree(self.kind.normalize(approved, None), self.kind.normalize(executed, None), None)

    def test_the_same_instant_in_two_time_zones_is_one_value(self):
        assert self.agree("2026-11-30T15:00:00-03:00", "2026-11-30T18:00:00Z")
        assert self.agree("2026-11-30T23:00:00-03:00", "2026-12-01T02:00:00Z")

    @pytest.mark.parametrize(
        "executed", ["2026-11-30", "20261130", "2026-11-30T00:00:00Z", "2026-11-30T00:00:00-03:00"]
    )
    def test_one_day_in_many_formats_is_one_value(self, executed):
        assert self.agree("2026-11-30", executed)

    def test_a_different_day_or_instant_does_not_agree(self):
        assert not self.agree("2026-11-30", "2026-12-01")
        assert not self.agree("2026-11-30T18:00:00Z", "2026-11-30T19:00:00Z")

    def test_a_time_without_a_zone_is_not_assumed_to_be_in_one(self):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize("2026-11-30T18:00:00", None)

    def test_a_day_against_an_instant_inside_it_is_neither_equal_nor_different(self):
        with pytest.raises(UnreadableValueError):
            self.agree("2026-11-30", "2026-11-30T18:00:00Z")

    def test_a_day_against_an_instant_no_time_zone_puts_on_it_does_not_agree(self):
        assert not self.agree("2026-11-30", "2026-12-02T00:00:00Z")
        assert not self.agree("2026-11-30", "2026-11-28T00:00:00Z")

    @pytest.mark.parametrize("executed", ["2026-11-29T21:00:00-03:00", "2026-12-01T00:00:00Z"])
    def test_a_day_against_an_instant_some_time_zone_puts_on_it_is_neither_equal_nor_different(self, executed):
        with pytest.raises(UnreadableValueError):
            self.agree("2026-11-30", executed)

    @pytest.mark.parametrize(
        "value", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-12:00", "2026-W49", "2026-334"]
    )
    def test_an_instant_out_of_range_a_week_and_an_ordinal_date_are_unreadable(self, value):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize(value, None)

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

    def test_a_display_name_is_not_part_of_the_address(self):
        assert self.kind.normalize("Ana <Ana@Example.com>", None) == self.kind.normalize("ana@example.com", None)

    def test_letters_that_only_fold_together_are_different_addresses(self):
        assert self.kind.normalize("strasse@x.de", None) != self.kind.normalize("straße@x.de", None)

    @pytest.mark.parametrize(
        "value",
        [
            "ana at example",
            "ana@example.com;",
            "ana@example.com,",
            "ana@example.com.",
            "ana@example.com/",
            "'ana@example.com'",
            "mailto:ana@example.com",
            "ana@localhost",
            "@",
            "ana@",
            "@example.com",
            "ana @example.com",
            None,
            "Eve <eve@evil.io> <ana@example.com>",
        ],
    )
    def test_what_is_not_an_address_is_unreadable(self, value):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize(value, None)

    def test_the_mask_hides_the_user_part(self):
        assert self.kind.mask(self.kind.normalize("Ana@Example.com", None)) == "***@example.com"


class TestCardSuffix:
    kind = kind_for(ParameterType.CARD_SUFFIX)

    @pytest.mark.parametrize(
        "value", [4321, "4321", "**** 4321", "4111 1111 1111 4321", "4111-1111-1111-4321", "x4321"]
    )
    def test_only_the_last_four_digits_count(self, value):
        assert self.kind.normalize(value, None) == "4321"

    @pytest.mark.parametrize(
        "value",
        [
            "card 12",
            "ID 4, ending 321",
            "**** 4321 exp 12/27",
            12,
            True,
            -4321,
            "-4321",
            "2026-11-30",
            "555-1234",
            pytest.param(10**5000, id="an integer too long to print"),
            pytest.param("*" * 20000 + "a", id="a long row of mask characters"),
        ],
    )
    def test_what_is_not_shaped_like_a_card_is_unreadable(self, value):
        with pytest.raises(UnreadableValueError):
            self.kind.normalize(value, None)

    def test_the_mask_shows_only_the_suffix(self):
        assert self.kind.mask("4321") == "**** 4321"


class TestExact:
    kind = kind_for(ParameterType.EXACT)

    def test_equality_is_literal(self):
        assert self.kind.agree(self.kind.normalize("ORD-1", None), self.kind.normalize("ORD-1", None), None)
        assert not self.kind.agree(self.kind.normalize("ORD-1", None), self.kind.normalize("ord-1", None), None)
        assert not self.kind.agree(self.kind.normalize(1, None), self.kind.normalize("1", None), None)

    def test_a_value_nested_too_deep_to_compare_is_not_guessed(self):
        deep = json.loads("[" * 900 + "]" * 900)
        with pytest.raises(UnreadableValueError):
            self.kind.agree(self.kind.normalize(deep, None), self.kind.normalize(deep, None), None)

    def test_a_list_is_compared_with_the_types_of_its_items(self):
        assert not self.kind.agree(self.kind.normalize([1], None), self.kind.normalize([True], None), None)

    def test_the_mask_never_shows_the_value(self):
        assert "ORD-1" not in self.kind.mask(self.kind.normalize("ORD-1", None))


class TestDeclarations:
    def policy(self, declared: dict) -> OversightPolicy:
        tools = {"t": {"state": "gated", "severity": "s", "material_parameters": {"p": declared}}}
        return OversightPolicy.model_validate({"approvers": [], "tools": tools})

    def test_a_tolerance_is_accepted_where_a_distance_has_a_meaning(self):
        validate_declarations(self.policy({"type": "money", "tolerance": 1}))

    @pytest.mark.parametrize("tolerance", [float("inf"), float("nan")])
    def test_a_tolerance_that_is_not_a_finite_distance_is_refused(self, tolerance):
        with pytest.raises(ValueError, match="tolerance"):
            self.policy({"type": "money", "tolerance": tolerance})

    def test_a_tolerance_is_refused_where_it_has_none(self):
        with pytest.raises(ValueError, match="tolerance"):
            validate_declarations(self.policy({"type": "email", "tolerance": 1}))


class TestPolicyCurrency:
    def test_it_is_read_whatever_its_case_or_the_space_around_it(self):
        policy = OversightPolicy.model_validate({"approvers": ["s"], "tools": {}, "currency": " usd "})
        assert policy.currency == "USD"

    @pytest.mark.parametrize("currency", ["US$", "dollars", ""])
    def test_what_is_not_a_three_letter_code_is_refused(self, currency):
        with pytest.raises(ValueError, match="currency"):
            OversightPolicy.model_validate({"approvers": ["s"], "tools": {}, "currency": currency})
