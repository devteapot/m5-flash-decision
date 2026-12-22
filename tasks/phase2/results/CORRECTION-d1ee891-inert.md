# CORRECTION: d1ee891 "numerics-preserving" claim is WRONG — treatment is INERT on V=180 data

**Filed**: 2026-12-22 06:08Z | **Updated**: 2026-12-22 06:20Z (perf claims removed per addendum 7bcd8456c2)
**Filed by**: pod-data
**Supersedes**: the "numerics-preserving" conclusion in
`full_38400steps_d1ee891_analysis.md` (commits cdb3a26 / 5a1b247)

## What was wrong

The analysis in `full_38400steps_d1ee891_analysis.md` concluded that
d1ee891 (loop14 winner) is "numerics-preserving" because all 5 val metrics
were bit-identical to the old architecture. This conclusion is **incorrect**.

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

**Model-lane ruling** (reviewer, c5a47d8098): pool_ok=0 on 22,000/22,000
V=180 examples — gem path confirmed inert. Bit-identity is a **fallback
artifact**, not numerics-preservation.

## Performance claims: WITHDRAWN

Any performance comparison between old arch (6a41cfd8, Colab/CUDA 13.0)
and d1ee891 (2c6e60a9, Modal/CUDA 12.4) is **confounded by cross-provider
and cross-CUDA-version differences**. No causal performance attribution
is possible from this data. A same-provider controlled A/B would be
required for any performance claim. **No performance claim is made.**

Per performance addendum (reviewer, 7bcd8456c2): cross-provider
Modal/CUDA12.4 vs Colab/CUDA13.0 confounds causation. Same-provider
controlled A/B required.

## Impact

1. **All merge requests**: HELD — no arch comparison, no performance
   claim, no adoption claim can be made from this data.

2. **Phase-1 panel @ d1ee891** (jobs e9d36ebc/f7aff0ba/ac9e49b5): All 3
   jobs ran d1ee891 on V=180 data — the gem readout was equally inert.
   All 3 were technically stopped (config-based, exit=1) per lead
   directive 06:12:32Z. Artifacts preserved as fallback diagnostics only.

3. **Path forward** (requires model-lane + lead decision) — **full-role
   remediation** required, not merely token-ID substitution:
   - **Option A — Full-role remediation**:
     1. **Complete data-driven role image and mask**: Build a complete
        role-to-token-ID mapping for all semantic roles the detector
        needs (option keyword, colon separator, digit tokens, numeric
        tokens, SEP/DECIDE markers) derived from the target vocab.json —
        not hardcoded IDs. Generate the corresponding bit-mask from this
        data-driven role image.
     2. **Compiled-artifact census**: After recompiling model.cu with
        the data-driven role image, run a census on the target dataset
        proving the detector activates (pool_ok > 0) on a representative
        sample before any training run.
     3. **Separately authorized activation proof**: Obtain explicit
        model-lane authorization for the activation proof methodology,
        then execute and document the proof on the exact compiled
        artifact.
     4. **Same-provider controlled A/B**: Only after activation is
        proven, run same-provider controlled pairs for any performance
        comparison.
   - **Option B**: Generate V=162-compatible phase-1/phase-2 data
     (matching the detector's hardcoded V=162 role image).
   - **Option C**: Accept that d1ee891 gem readout cannot be evaluated
     on V=180 data.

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
