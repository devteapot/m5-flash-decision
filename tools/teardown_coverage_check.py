#!/usr/bin/env python3
"""Mechanical teardown-coverage check against the ACTUAL src/model.cu.

Extracts every device-buffer allocation (allocate_buffer / allocate_typed
call sites) from the production source and verifies each buffer name appears
in the free_all() teardown body. This is a source-derived check — it does not
rely on hand-transcribed tables — so it proves the four-buffer teardown fix
(lead ruling RULING-A.md sha 19151670) directly on the file.

Per-layer vector buffers (d_ssm_h_[l], d_saved_*_ [l]) are freed via loops
over the vector; the buffer name appears in the loop header, which this
check accepts as coverage (the loop frees every element).

Usage: python3 tools/teardown_coverage_check.py [path-to-src/model.cu]
Exit 0 = zero missing buffers; exit 1 = any missing (prints them).
"""

import re
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "src" / "model.cu"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT

text = SRC.read_text()
lines = text.splitlines()

# ---- extract free_all() body by brace counting ----
start = None
for i, l in enumerate(lines):
    if "void free_all()" in l:
        start = i
        break
if start is None:
    print("FAIL: free_all() not found")
    sys.exit(1)
depth = 0
body_start = None
for i in range(start, len(lines)):
    depth += lines[i].count("{") - lines[i].count("}")
    if "{" in lines[i] and body_start is None:
        body_start = i
    if body_start is not None and depth == 0:
        body_end = i
        break
free_all_body = "\n".join(lines[body_start:body_end + 1])

# ---- extract every allocated buffer name (call sites only) ----
alloc_names = []
for i, l in enumerate(lines):
    if "void allocate_buffer(" in l or "void allocate_typed(" in l:
        continue  # definitions, not call sites
    for m in re.finditer(r"allocate_(?:buffer|typed)\((d_\w+)", l):
        name = m.group(1)
        if name not in alloc_names:
            alloc_names.append(name)

# ---- coverage: each allocated name must appear in the free_all body ----
missing = [n for n in alloc_names if n not in free_all_body]
covered = [n for n in alloc_names if n in free_all_body]

print(f"source: {SRC}")
print(f"allocated buffer names: {len(alloc_names)}")
print(f"covered in free_all(): {len(covered)}")
print(f"missing from free_all(): {len(missing)}")
for n in missing:
    print(f"  MISSING: {n}")

# ---- also verify the four previously-missing buffers are now present ----
for n in ("d_lm_gathered_", "d_lm_dh_", "d_csr_offsets_", "d_csr_positions_"):
    present = n in free_all_body
    print(f"post-fix presence {n}: {'PRESENT' if present else 'ABSENT'}")
    if not present:
        missing.append(n + " (post-fix required)")

if missing:
    print("TEARDOWN_COVERAGE_FAILED")
    sys.exit(1)
print("TEARDOWN_COVERAGE_OK zero missing buffers")
