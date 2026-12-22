# Phase-2 Full-Length (38400) — d1ee891 on V=180: Inert-Treatment Artifact

**Job**: `2c6e60a9` | **Provider**: Modal (modal-4, T4) | **Commit**: `d1ee891`
**Seed**: 7042 | **Steps**: 38400 | **Elapsed**: 4249s (~71 min)

## Status: Descriptive row — inert-treatment artifact (NOT arch comparison)

This result is recorded as a **descriptive diagnostic row** confirming that
the d1ee891 gem-choice readout is **inert** on V=180 data. It is NOT an
architecture comparison, NOT evidence of numerics-preservation, and NOT a
performance measurement.

## What this result shows

Job `2c6e60a9` (d1ee891 @ V=180) produced **bit-identical** validation
metrics to job `6a41cfd8` (old arch @ V=180):

| Metric | Old arch (6a41cfd8) | d1ee891 (2c6e60a9) | Delta |
|--------|---------------------|--------------------|-------|
| val NLL | 0.749789 | 0.749789 | 0 (identical) |
| val Brier | 0.105972 | 0.105972 | 0 (identical) |
| val KL | 0.205937 | 0.205937 | 0 (identical) |
| val ECE | 0.053251 | 0.053251 | 0 (identical) |
| val Acc | 0.784 | 0.784 | 0 (identical) |

**Bayes identity (both)**: nll - kl = 0.543852 = floor (EXACT, diff=0)

## Why bit-identity occurs: gem readout is inert on V=180

The d1ee891 model.cu gem-choice readout detector uses **hardcoded token IDs
from the V=162 vocab** (model.cu lines 101-104: ':'=117, 'option'=145,
162-bit mask). Our phase-2 data uses **V=180 vocab** where ':'=ID 119 and
'option'=ID 153. The detector never fires — the gem readout code path is
never executed. The model falls back to the default readout, producing
identical results to the old architecture.

**Model-lane ruling** (reviewer, c5a47d8098): pool_ok=0 on 22,000/22,000
V=180 examples — gem path confirmed inert. Bit-identity is a
**fallback artifact**, not numerics-preservation.

See `CORRECTION-d1ee891-inert.md` for full root-cause analysis.

## What this result does NOT show

1. **NOT numerics-preserving**: The gem readout never activates on V=180
   data. Bit-identity reflects a dead code path, not mathematical
   equivalence of two active code paths.

2. **NOT a performance measurement**: The old-arch job ran on Colab
   (CUDA 13.0) and the d1ee891 job ran on Modal (CUDA 12.4). This
   cross-provider comparison confounds any causal performance attribution.
   A same-provider controlled A/B would be required for any performance
   claim. No performance claim is made here.

3. **NOT an adoption claim**: This result does not support or oppose
   adopting d1ee891. It only documents that the gem readout cannot be
   evaluated on V=180 data.

## Verification

- **Exit**: local_exit=0, metrics.exit_code=0, exactly 38400 steps
- **Provider**: Modal log markers confirmed
- **Data**: Same phase-2 data (4000 train, V=180, seed 7042) as old-arch job
- **Done JSON**: `/home/carlid/dev/m5-flash-decision/pool/done/2c6e60a9.json`
- **Log**: `/home/carlid/dev/m5-flash-decision/pool/logs/2c6e60a9.log`

## Path forward (requires model-lane + lead decision)

To evaluate the d1ee891 gem readout on phase-1/phase-2 data, a **full-role
remediation** is required (not merely a token-ID substitution):

- **Option A — Full-role remediation**:
  1. **Complete data-driven role image and mask**: Build a complete
     role-to-token-ID mapping for all semantic roles the detector needs
     (option keyword, colon separator, digit tokens, numeric tokens,
     SEP/DECIDE markers) derived from the target vocab.json — not
     hardcoded IDs. Generate the corresponding bit-mask from this
     data-driven role image.
  2. **Compiled-artifact census**: After recompiling model.cu with the
     data-driven role image, run a census on the target dataset proving
     the detector activates (pool_ok > 0) on a representative sample
     before any training run.
  3. **Separately authorized activation proof**: Obtain explicit
     model-lane authorization for the activation proof methodology,
     then execute and document the proof on the exact compiled artifact.
  4. **Same-provider controlled A/B**: Only after activation is proven,
     run same-provider controlled pairs for any performance comparison.
- **Option B**: Generate V=162-compatible phase-1/phase-2 data (matching
  the detector's hardcoded V=162 role image).
- **Option C**: Accept that gem readout evaluation requires V=162 data
  and do not attempt V=180 evaluation.
