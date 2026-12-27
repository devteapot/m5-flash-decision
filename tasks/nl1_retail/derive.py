#!/usr/bin/env python3
"""Candidate deterministic numeric decision-task label derivations for
Online Retail II (feasibility assessment only — no training use).

Every derivation is a pure function of row fields so labels can be
independently tested on hand-computed fixtures (test_retail.py) and
cross-checked on real rows (check_real_sample, aggregate counts only).

Candidate tasks (pre-registered constants):
  D1 line_total        : Decimal(Quantity) * Decimal(Price), quantized to
                         0.01 (money). Decision form: K numeric options.
  D2 is_return         : True iff Invoice string starts with 'C' OR
                         Quantity < 0 (cancellations/returns in this dataset).
  D3 invoice_gt_threshold : sum of line totals of one invoice > 100.00
                         (strict >; boundary equality -> False).
  D4 price_ge_benchmark: Price >= 2.00 (strict boundary inclusive).
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")
INVOICE_THRESHOLD = Decimal("100.00")
PRICE_BENCHMARK = Decimal("2.00")


def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def line_total(quantity, price) -> Decimal:
    """D1: exact decimal line total (money, half-up)."""
    return money(Decimal(str(quantity)) * Decimal(str(price)))


def is_return(invoice, quantity) -> bool:
    """D2: cancellation/return flag from invoice prefix or negative quantity."""
    inv = str(invoice)
    return inv.startswith("C") or Decimal(str(quantity)) < 0


def invoice_total_exceeds(lines: list[tuple], threshold: Decimal = INVOICE_THRESHOLD) -> bool:
    """D3: invoice line-total sum strictly greater than threshold.

    lines: iterable of (quantity, price) pairs belonging to one invoice."""
    total = sum((line_total(q, p) for q, p in lines), Decimal("0"))
    return total > threshold


def price_ge_benchmark(price, benchmark: Decimal = PRICE_BENCHMARK) -> bool:
    """D4: unit price at or above benchmark (inclusive boundary)."""
    return Decimal(str(price)) >= benchmark


def check_real_sample(xlsx_path: str, n_rows: int = 5000) -> dict:
    """Cross-check D1 float-vs-Decimal agreement on a real-row sample.

    Streams the first sheet's first n_rows data rows via raw XML and counts
    aggregate disagreements between float arithmetic and Decimal arithmetic
    for the line total. Emits counts only."""
    import re
    import zipfile
    import xml.etree.ElementTree as ET
    NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(xlsx_path)
    # first sheet target
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rid_to_target = {r.get("Id"): r.get("Target") for r in rels.findall(
        "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")}
    sh = wb.find(f"{NS}sheets").findall(f"{NS}sheet")[0]
    target = rid_to_target[sh.get(
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")]
    if not target.startswith("xl/"):
        target = "xl/" + target.lstrip("/")
    out = {"rows_checked": 0, "float_vs_decimal_mismatch": 0,
           "unparseable": 0, "negative_qty_rows": 0}
    with z.open(target) as f:
        for event, elem in ET.iterparse(f, events=("end",)):
            if elem.tag != f"{NS}row":
                continue
            if int(elem.get("r")) == 1:
                elem.clear()
                continue
            vals = {}
            for c in elem.findall(f"{NS}c"):
                ref = c.get("r")
                col = re.match(r"[A-Z]+", ref).group(0)
                v = c.find(f"{NS}v")
                if v is not None and v.text is not None and c.get("t", "n") == "n":
                    vals[col] = v.text
            elem.clear()
            if "D" not in vals or "F" not in vals:
                out["unparseable"] += 1
                continue
            out["rows_checked"] += 1
            q, p = vals["D"], vals["F"]
            if float(q) < 0:
                out["negative_qty_rows"] += 1
            dec = line_total(q, p)
            flt = round(float(q) * float(p) + 1e-12, 2)
            if abs(float(dec) - flt) > 0.005:
                out["float_vs_decimal_mismatch"] += 1
            if out["rows_checked"] >= n_rows:
                break
    return out
