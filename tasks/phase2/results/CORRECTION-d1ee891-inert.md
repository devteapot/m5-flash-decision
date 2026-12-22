# CORRECTION: d1ee891 "numerics-preserving" claim is WRONG — treatment is INERT on V=180 data

**Filed**: 2026-12-22 ~06:08Z | **Filed by**: pod-data
**Supersedes**: the "numerics-preserving" conclusion in
`full_38400steps_d1ee891_analysis.md` (commits cdb3a26 / 5a1b247)

## What was wrong

The analysis in `full_38400steps_d1ee891_analysis.md` concluded that
d1ee891 (loop14 winner: probit Case-V quadrature aggregation + P7+P8) is
"numerics-preserving" because all 5 val metrics were bit-identical to the
old architecture. This conclusion is **incorrect**.

## Root cause: gem readout detector is inert on V=180 data

The d1ee891 model.cu gem-choice readout detector uses **hardcoded token IDs
from the V=162 vocab** (loop13/loop14 data):

```
// model.cu lines 101-104:
// vocab_size 162): SEP=3, ':'=117, 'option'=145.
// Numeric tokens ('-', '.', '0'-'9', '00'-'99'; 112 tokens, ids 5..116)
// are tested with a 162-bit mask.
```

Our phase-1/phase-2 data uses **V=180 vocab** with different token IDs:

| Token | V=162 (detector expects) | V=180 (our data) |
|-------|--------------------------|-------------------|
| ':' | ID 117 | **ID 119** |
| 'option' | ID 145 | **ID 153** |
| ID 117 maps to | ':' | **'98'** |
| ID 145 maps to | 'option' | **'is'** |

The detector looks for token ID 117 (expecting ':') and ID 145 (expecting
'option'), but on V=180 data those IDs map to '98' and 'is' respectively.
**The detector never fires. The gem readout code path is never executed.**

## Corrected interpretation

The bit-identical metrics between old arch (6a41cfd8) and d1ee891
(2c6e60a9) are **expected** because the treatment (gem readout) is a
**no-op** on V=180 data — the new code path is dead. This is NOT evidence
of numerics-preservation; it is evidence that the treatment cannot be
evaluated on V=180 data.

The 26% speedup is attributable to P7+P8 CUDA optimizations (which are
vocab-agnostic), not to the gem readout.

## Impact

1. **5a1b247 / cdb3a26 merge**: HOLD — the "numerics-preserving" framing
   is misleading. The results are valid as a P7+P8 performance measurement
   but INVALID as a gem-readout arch comparison.

2. **Phase-1 panel @ d1ee891** (jobs e9d36ebc/f7aff0ba/ac9e49b5): All 3
   jobs run d1ee891 on V=180 data — the gem readout is equally inert.
   Results will be bit-identical to the old arch panel (L139/L154/L156).
   These jobs cannot evaluate the gem readout treatment.

3. **Path forward** (requires model-lane ruling from reviewer):
   - Option A: Fix the detector to use V=180 token IDs (requires model.cu
     change + re-verification)
   - Option B: Generate V=162-compatible phase-1/phase-2 data
   - Option C: Accept that d1ee891 gem readout cannot be evaluated on
     V=180 data and record P7+P8-only performance results

## Verification

V=180 vocab.json (from /home/carlid/dev/m5-p1-d1ee891/data/vocab.json):
- ':' -> ID 119
- 'option' -> ID 153
- ID 117 -> '98'
- ID 145 -> 'is'

V=162 hardcoded IDs (from d1ee891 src/model.cu lines 101-104):
- ':' -> ID 117
- 'option' -> ID 145

Mismatch confirmed first-hand by pod-data at 06:08Z.
