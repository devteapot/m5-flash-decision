#!/usr/bin/env python3
"""Independent aggregate profiler for the Online Retail II workbook (raw XML).

Parses the xlsx directly (no openpyxl) and emits AGGREGATE counts only:
sheet names, row counts, column headers, per-column type/missing counts,
numeric min/max for Quantity/Price, negative/zero counts, cancellation
invoice-prefix count, distinct shared-string count. No row values emitted.

Usage: python3 profile.py <workbook.xlsx> [--out profile.json]
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def col_letter(ref: str) -> str:
    return re.match(r"[A-Z]+", ref).group(0)


def load_shared_strings(z: zipfile.ZipFile) -> list[str]:
    try:
        data = z.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    strings = []
    root = ET.fromstring(data)
    for si in root.findall(f"{NS}si"):
        text = "".join(t.text or "" for t in si.iter(f"{NS}t"))
        strings.append(text)
    return strings


def sheet_map(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rid_to_target = {r.get("Id"): r.get("Target")
                     for r in rels.findall("{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")}
    out = []
    for sh in wb.find(f"{NS}sheets").findall(f"{NS}sheet"):
        rid = sh.get(f"{RNS}id")
        target = rid_to_target[rid]
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        out.append((sh.get("name"), target))
    return out


def profile_sheet(z: zipfile.ZipFile, target: str, strings: list[str]) -> dict:
    col_stats: dict[str, dict] = {}
    n_rows = 0
    header: list[str] = []
    with z.open(target) as f:
        for event, elem in ET.iterparse(f, events=("end",)):
            if elem.tag != f"{NS}row":
                continue
            n_rows += 1
            row_idx = int(elem.get("r"))
            for c in elem.findall(f"{NS}c"):
                ref = c.get("r")
                col = col_letter(ref)
                t = c.get("t", "n")
                v = c.find(f"{NS}v")
                st = col_stats.setdefault(col, Counter())
                st["cells"] += 1
                if v is None or v.text is None:
                    st["empty"] += 1
                    continue
                if t == "s":
                    st["string"] += 1
                    idx = int(v.text)
                    if col == "A" and idx < len(strings):
                        if strings[idx].startswith("C"):
                            st["cancel_prefix_C"] += 1
                elif t == "inlineStr":
                    st["string"] += 1
                else:
                    st["numeric"] += 1
                    try:
                        x = float(v.text)
                    except ValueError:
                        st["nonnumeric_v"] += 1
                        continue
                    if col in ("D", "F"):  # Quantity, Price
                        st["min"] = min(st.get("min", x), x)
                        st["max"] = max(st.get("max", x), x)
                        if x < 0:
                            st["negative"] += 1
                        if x == 0:
                            st["zero"] += 1
                if row_idx == 1 and t == "s" and v is not None and v.text:
                    header.append(strings[int(v.text)])
            elem.clear()
    # missing = rows - cells per column (approximation: rows counted incl header)
    for col, st in col_stats.items():
        st["missing_vs_rows"] = max(0, n_rows - st["cells"])
    return {"rows_incl_header": n_rows, "header": header,
            "columns": {k: dict(v) for k, v in sorted(col_stats.items())}}


def main() -> int:
    path = Path(sys.argv[1])
    out_path = None
    if "--out" in sys.argv:
        out_path = Path(sys.argv[sys.argv.index("--out") + 1])
    z = zipfile.ZipFile(path)
    strings = load_shared_strings(z)
    result = {"workbook": str(path), "distinct_shared_strings": len(strings),
              "sheets": []}
    for name, target in sheet_map(z):
        prof = profile_sheet(z, target, strings)
        prof["sheet_name"] = name
        prof["target"] = target
        result["sheets"].append(prof)
        print(f"[profile] {name}: rows_incl_header={prof['rows_incl_header']} "
              f"cols={len(prof['columns'])}", flush=True)
    text = json.dumps(result, indent=1)
    if out_path:
        out_path.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
