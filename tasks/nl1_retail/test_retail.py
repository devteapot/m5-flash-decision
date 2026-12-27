#!/usr/bin/env python3
"""Fixture tests for every derived retail label (D1-D4).

All fixtures are SYNTHETIC hand-computed cases (invented values); no real
workbook rows appear here. Run: python3 test_retail.py
"""
from __future__ import annotations

import unittest
from decimal import Decimal

from derive import (INVOICE_THRESHOLD, PRICE_BENCHMARK, invoice_total_exceeds,
                    is_return, line_total, money, price_ge_benchmark)


class TestD1LineTotal(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(line_total(6, "2.55"), Decimal("15.30"))

    def test_integer_price(self):
        self.assertEqual(line_total(3, 5), Decimal("15.00"))

    def test_negative_quantity_return(self):
        self.assertEqual(line_total(-2, "3.75"), Decimal("-7.50"))

    def test_zero_price(self):
        self.assertEqual(line_total(10, "0"), Decimal("0.00"))

    def test_rounding_half_up(self):
        # 1 * 0.125 -> 0.13 (half-up), not banker's 0.12
        self.assertEqual(line_total(1, "0.125"), Decimal("0.13"))
        self.assertEqual(line_total(1, "0.124"), Decimal("0.12"))

    def test_large_quantity(self):
        self.assertEqual(line_total(19152, "0.42"), Decimal("8043.84"))

    def test_decimal_input_types(self):
        self.assertEqual(line_total(Decimal("4"), Decimal("1.005")),
                         Decimal("4.02"))


class TestD2IsReturn(unittest.TestCase):
    def test_c_prefix_invoice(self):
        self.assertTrue(is_return("C536379", 1))

    def test_negative_quantity(self):
        self.assertTrue(is_return("536365", -1))

    def test_normal_row(self):
        self.assertFalse(is_return("536365", 6))
        self.assertFalse(is_return(536365, 6))  # numeric invoice id

    def test_both_signals(self):
        self.assertTrue(is_return("C536379", -4))

    def test_lowercase_c_not_counted(self):
        # only uppercase 'C' prefix denotes cancellation in this dataset
        self.assertFalse(is_return("c536379", 1))


class TestD3InvoiceThreshold(unittest.TestCase):
    def test_above(self):
        lines = [(10, "12.00")]  # 120.00
        self.assertTrue(invoice_total_exceeds(lines))

    def test_below(self):
        lines = [(10, "9.99")]  # 99.90
        self.assertFalse(invoice_total_exceeds(lines))

    def test_boundary_exactly_equal_is_false(self):
        lines = [(100, "1.00")]  # exactly 100.00, strict >
        self.assertFalse(invoice_total_exceeds(lines))

    def test_boundary_plus_one_cent(self):
        lines = [(100, "1.00"), (1, "0.01")]  # 100.01
        self.assertTrue(invoice_total_exceeds(lines))

    def test_multi_line_sum(self):
        lines = [(6, "2.55"), (4, "10.00"), (-2, "3.75")]  # 15.30+40.00-7.50
        self.assertEqual(sum((line_total(q, p) for q, p in lines), Decimal("0")),
                         Decimal("47.80"))
        self.assertFalse(invoice_total_exceeds(lines))

    def test_returns_reduce_total(self):
        lines = [(200, "1.00"), (-150, "1.00")]  # 200 - 150 = 50
        self.assertFalse(invoice_total_exceeds(lines))

    def test_custom_threshold(self):
        lines = [(3, "5.00")]  # 15.00
        self.assertTrue(invoice_total_exceeds(lines, Decimal("10.00")))
        self.assertFalse(invoice_total_exceeds(lines, Decimal("15.00")))


class TestD4PriceBenchmark(unittest.TestCase):
    def test_above(self):
        self.assertTrue(price_ge_benchmark("2.01"))

    def test_boundary_inclusive(self):
        self.assertTrue(price_ge_benchmark("2.00"))
        self.assertTrue(price_ge_benchmark(Decimal("2.00")))

    def test_below(self):
        self.assertFalse(price_ge_benchmark("1.99"))
        self.assertFalse(price_ge_benchmark(0))

    def test_negative_price(self):
        self.assertFalse(price_ge_benchmark("-0.50"))

    def test_custom_benchmark(self):
        self.assertTrue(price_ge_benchmark("0.85", Decimal("0.80")))
        self.assertFalse(price_ge_benchmark("0.79", Decimal("0.80")))


class TestConstants(unittest.TestCase):
    def test_preregistered_constants(self):
        self.assertEqual(INVOICE_THRESHOLD, Decimal("100.00"))
        self.assertEqual(PRICE_BENCHMARK, Decimal("2.00"))
        self.assertEqual(money(Decimal("1.005")), Decimal("1.01"))


if __name__ == "__main__":
    unittest.main()
