# Interface changes / clarifications

Coordination log per implementation-spec.md section 6. Agents record interface
changes here instead of silently diverging.

## impl-data (prepare.py + data/) — clarifications, NO interface change

`prepare.py` was fully rewritten per spec section 1 and `data/` regenerated
(train 50k seed 42, val 5k seed 123, cal 5k seed 456; ~46 s on CPU). The spec
left a few points ambiguous; the resolutions below are what the generated data
actually contains. None of them change the spec's file list or formats — they
are documented here so impl-model / impl-train don't have to guess. If any of
these is unwanted, record a change request here and impl-data will regenerate.

1. **Token layout (resolved ambiguity).** Every segment is SEP-terminated:
   `[CLS] state [SEP] question [SEP] opt1 [SEP] opt2 [SEP] ... optK [SEP] [DECIDE] [PAD]*`.
   The `[DECIDE]` token directly follows the final `[SEP]` and is the last valid
   token: **decide position = len - 1** (also findable by scanning for
   `decide_token` id from meta.json). SEP count per sequence = K + 2.
2. **sigma is logged per example inside the state text** ("... with std 0.38 ."),
   not in a separate file (the spec's file list has no sigma file). It is
   observable by the model, which makes exact calibration well-posed.
   sigma is drawn in 0.01 steps from [0.05, 0.50].
3. **A is sampled per example** (A in {2,3,4}); all options in an example share
   the same A and the same attribute names (sampled from a 12-name pool), so
   attribute lines are comparable across options.
4. **Observations are quantized to integer cents (2 decimals).** The quantized
   value is what appears in the text AND what the posterior conditions on, so
   text and target are exactly consistent (verified end-to-end by parsing
   tokens back and recomputing: max err 3e-8 = float32 storage precision).
5. **Hard label (argmax) is not stored as a separate file** (the spec's file
   list has none); it is derivable as `argmax(target row)` over the first K
   entries. `val_acc` can be computed from `{split}_target.bin` alone.
6. **meta.json keys are snake_case**, matching the previous meta.json
   convention: `vocab_size, max_seq_len, k_max, num_train, num_val, num_cal,
   pad_token, unk_token, cls_token, sep_token, decide_token, sigma_min,
   sigma_max, a_min, a_max, seed_train, seed_val, seed_cal`, plus documentation
   fields (`token_layout`, `decide_position`, `files`, `posterior`, ...).
7. **Special token ids (fixed):** `[PAD]`=0, `[UNK]`=1, `[CLS]`=2, `[SEP]`=3,
   `[DECIDE]`=4. Vocab size 162 (word-level, lowercase, punctuation split;
   number tokens like `0`, `72`, `05`, `-`, `.`). Tokens are uint16 LE.
   `[UNK]` never occurs in the data (asserted at generation).
8. **Outcome** = one seeded categorical draw from the target posterior, value
   in [0, K), int32. All randomness (params, template choices, outcome draws)
   comes from one numpy Generator per split seed, drawn in a fixed order:
   re-running `python3 prepare.py` produces bit-identical files (verified by
   md5 across two runs).
9. **Sequence length:** templates are sized to fit MAX_SEQ_LEN=256 (observed
   max 232, avg ~133). prepare.py raises if any sequence would exceed 256
   rather than silently truncating (a truncation could cut off [DECIDE]).
10. **Posterior computation:** per option, p(z_k|x) = Normal(mean of that
    option's observations, sigma^2/A) truncated to [0,1];
    P(k best) = ∫ f_k ∏_{j≠k} F_j dz by Simpson quadrature (G=4096) with a
    table-interpolated normal CDF (no scipy on this machine). Verified against
    an independent exact reference (math.erfc adaptive quadrature): max err
    ~2e-10 on realistic cases; Monte Carlo sampling of the posteriors agrees
    within MC noise. Zero degenerate-fallback events occurred in 60k examples.

## Open change requests

(none)
