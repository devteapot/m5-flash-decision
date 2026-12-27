# Option A design + host proofs: auxiliary LM head on the decision trunk (Stage-1)

Seat: `pod-nl1-lm-design` — branch `rig/pod-nl1-lm-design`
Base: `28a8ab1e8b3bdf73d0ed782546d87a06c637c5ad` (realigned clean, verified)
Proof commit: `70a8944e854613c87974b5fb4be236ae2896163c`
Status: DESIGN + HOST PROOFS COMPLETE — submitted for lead design review.
No CUDA implementation seat may start before lead rules on this document.

## 1. Ruling context and scope guardrails

Lead Stage-1 ruling (2026-12-27, this seat's assignment):

- **Option B: rejected.**
- **Option C: NO-GO through `format_nl1`** — raw PMC rows would require
  fabricated options/targets (decision fields) for corpus text.
- **Option A: authorized for DESIGN + HOST PROOFS ONLY** — an auxiliary LM
  head on the same decision trunk, so raw text can carry a next-token
  objective without fabricated decision targets, and the trunk can later
  transfer to Stage-2 decision training through the normal identity-checked
  `--init-from` path.

Guardrails honored in this seat (all verified below):

- No CUDA kernels, no GPU runs, no PMC pack, no reviewed-decision behavior
  changes (default-off byte identity proven), no rig edits, no rig/main merge.
- Checkpoint format unchanged: no new header field, no identity-formula
  change (a format change would require separate review).
- Hard invariants untouched: no OD rows in prompts/training, no Modal spend,
  no `/mnt/ssd/m5-datasets` writes.

## 2. `lm_mode` semantics and identity via `num_params`

- `ModelConfig.lm_mode` (int, default **0**) is the single gate
  (src/model.h). `0` = incumbent decision-only model; `1` = decision trunk +
  auxiliary LM head.
- **Identity pin:** the mode is bound into checkpoint identity **via
  `num_params` only**. `checkpoint_context_from_config` derives `num_params`
  from `param_init::compute_layout(cfg)`, so every save/load/`--init-from`
  automatically binds the mode. The identity fingerprint formula
  (`sha256("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" +
  vocab_sha256)`) and the 92-byte header are **unchanged**.
- `decode_checkpoint` fails closed on `num_params` mismatch, so under the
  same role+vocab identity a decision-only checkpoint (base `num_params`)
  and an `lm_mode=1` checkpoint (base + d·V) **never cross-load** — in either
  direction, in train or infer. Proven in the bridge test (§5).
- Unlike `a1_pool` (runtime-only), `lm_mode` is layout-affecting and
  therefore checkpoint-bound — exactly through `num_params`, with no new
  config field in the identity.
- Invalid values fail closed: `lm_mode` must be exactly 0 or 1 in both
  `compute_layout` and `fill_host_params`; a layout/config sentinel mismatch
  also fails closed (fork-verified exit(1) in the layout test).

## 3. Parameter layout: `off_lm_head[d, V]` appended at END, draw-last init

When `lm_mode=1`, `param_init::compute_layout` appends one block **after all
incumbent parameters** (including the Gem4 SSM blocks):

```
off_lm_head = base_num_params        // exactly at the tail
size        = d_model * vocab_size   // [d, V], row-major W[i*V + v]
num_params  = base_num_params + d*V
```

When `lm_mode=0` (default), `off_lm_head` is the **-1 sentinel** and the
layout is byte-identical to the incumbent.

**Draw-last init:** `fill_host_params` draws the LM head **last**, after
every incumbent draw including the SSM A/D draws, at `proj_std = 1/sqrt(d)`
(the incumbent readout-head scale; unit-RMS post-`ln_final` hidden states
give unit-scale logits `h @ W_lm`). Therefore every incumbent parameter
keeps its **bit-identical offset and init value** at the same seed.

**Exact pins for the ruled config D256/H8/L4/F1024/V16543/k8** (Gem4 layer
windows: layers 0,1,3 scan; layer 2 full; SSM_R=32), verified through the
production `compute_layout`/`fill_host_params` code:

| Quantity | Value |
|---|---|
| base `num_params` (lm_mode=0) | **7,878,656** |
| `off_lm_head` | **7,878,656** (at tail) |
| LM head size d·V = 256·16,543 | **4,235,008** |
| `num_params` (lm_mode=1) | **12,113,664** |

## 4. A2 host strip-bridge (src/lm_bridge.h)

Host-only, built exclusively on the **production** encode/decode
(`option_roles_detail::encode_checkpoint`/`decode_checkpoint`) and production
layout/init (`param_init.h`) — the `warm_start.h` pattern. No CUDA includes.

**`strip_checkpoint` (the A2 production direction, Stage-1 → Stage-2):**

1. Both contexts must bind the **same arm** (identical `role_image_sha256`,
   `vocab_sha256`, `vocab_size`); only `num_params` may differ.
2. Both contexts' `num_params` must match the production layouts derived
   from the same arch+vocab at `lm_mode=0`/`1`, and the lm layout must place
   `off_lm_head` **exactly at the tail** (`off_lm_head == base`,
   `num_params == base + d·V`) — anything else (extra floats after the head,
   truncated head, wrong decision count) is rejected as not-at-tail.
3. The source must **decode under the pinned lm context** (fail closed on
   identity / num_params / payload-size / truncation / trailing bytes);
   legacy raw/role-only payloads are rejected.
4. The **first base `num_params` floats are copied verbatim** (memcpy); the
   LM head tail is dropped.
5. The result is **re-encoded under the reviewed decision context**, so it
   loads through the normal identity-checked `--init-from` path
   (fresh-process, optimizer step0 per the 2026-12-27 lead ruling; the file
   carries no optimizer state, m/v zero at init).

**`attach_checkpoint` (proof inverse, NOT the production direction):**
decodes under the decision context, appends the draw-last init tail
reproduced from an explicit seed via production `fill_host_params(lm_mode=1)`,
and re-encodes under the lm context. It **re-initializes** the LM head from
the seed — it never recovers a previously trained tail. Included because the
required round-trip proofs need the inverse direction; lead may veto it
without affecting the strip path.

**Proven properties** (bridge CPU test): `strip(lm_init(seed)) ==
dec_init(seed)` byte-identical; `attach(dec_init(seed), seed) ==
lm_init(seed)` byte-identical (draw-last init consistency through production
encode/decode); `strip(attach(x, seed)) == x` byte-identical for trained-shaped
`x`; strip output re-encodes byte-identically and is rejected under the lm
context (and vice versa).

## 5. Loss and optimizer policies (pinned proposals for lead ruling)

The CPU reference (`tools/lm_loss_cpu_test.cpp`) implements these as
executable spec in double precision with analytic gradients verified against
central finite differences (all dW/dH entries, rel. err < 1e-5).

- **Loss normalization (token-weighted):** numerator = sum of per-position
  cross-entropy over every predicted position in the batch (fixed-order
  accumulation); denominator = predicted-position count. Never a mean of
  per-row/per-batch means. Eval metric = val-split totals (corpus
  token-weighted `val_lm_nll`, perplexity `exp(val_lm_nll)`), consistent with
  the rawlm prereg definition. A batch with zero predicted positions is a
  data error (fail closed). Proven: batch loss equals the hand-computed
  token-weighted value and differs from mean-of-means on a distinguishing
  case.
- **Label boundary:** within a row of valid length `len`, position `t`
  predicts token `t+1` for `t ∈ [0, len-2]`. The last valid position and all
  PAD-right padding positions are never predicted; **no label ever crosses a
  row boundary** (context and labels stay inside each row). Padding-region
  tokens are never read as labels (proven: changing them cannot change the
  loss). Labels are a deterministic function of tokens+len — no stored label
  file.
- **Specials:** a `pad_id` or `unk_id` label at a predicted position is a
  **data error (fail closed)**; other IDs — including decision specials and
  the last vocab ID — are valid labels. **No output-side masking**: softmax
  runs over the full vocab V (proven: with W=0 the loss is exactly log V).
  Rationale: fail-closed simplicity; the NL1 tokenizer construction makes
  UNK unreachable, so an UNK label indicates a data problem, not a case to
  silently mask.
- **W_lm optimizer policy (proposal):** **AdamW**, same segment policy as the
  incumbent vocab-facing matrices (`tok_emb`, `head`): the incumbent
  `step()` runs Muon only on the square/FFN projection matrices (q/k/v/out,
  gate/up/down) and AdamW on everything else, with the final AdamW segment
  covering `ln_final → tail`. W_lm [d, V] is vocab-facing like `tok_emb`
  [V, d] and `head` [d, k_max], so AdamW (incumbent betas 0.9/0.95, eps 1e-8,
  wd 0.1, the `step(lr)` schedule) is proposed; Muon's Newton-Schulz
  normalization on a 256×16,543 matrix has no incumbent precedent. The CUDA
  seat must place W_lm deliberately in the AdamW segment (or return to lead
  if Muon is preferred). **Proposal only — no optimizer code changed here.**

## 6. LM pack meta schema + preflight (proposal; not implemented here)

Modeled on the `a1_pool_required` pattern (meta-declared, runner pre-flight,
fail-closed default):

- `lm_mode_required: 1` (optional int, validated 0/1, absent = legacy
  unchanged) in the pack's `meta.json`: declares the pack requires
  `lm_mode=1`. Runners reject with exit 1 when the meta declares it but the
  flag was not passed (meta-gated check after `load_meta`, same shape as the
  2026-12-27 `--a1-pool` preflight).
- Pack files: `{split}_tokens.bin` uint16 LE `[N*T]` PAD-right +
  `{split}_len.bin` int32 `[N]` only. **No target/k/outcome files** —
  forbidden, and decision meta and LM meta **cross-reject** each other
  (mutual exclusion like the rawlm prereg), so an LM pack can never be
  silently consumed as decision data and vice versa.
- Same-arm binding: the LM pack's `vocab.json` must be the **same arm vocab**
  (identical `vocab_sha256` and role image) as the decision pack — required
  by the strip-bridge same-arm rule, so Stage-1 → Stage-2 transfer needs no
  vocab expansion.
- Preflight proposal: runner derives `num_params` via production
  `compute_layout` at `lm_mode=1` and prints it; the transfer manifest layer
  (`nl1-transfer-manifest-v2` pattern) binds source job/step/arch and the
  exact checkpoint SHA; stripped checkpoints enter Stage-2 only through
  fresh-process `--init-from` at step 0.
- **Open item for lead:** LM rows of raw text do not satisfy the incumbent
  decision span guard (`validate_sequence_spans` runs unconditionally in
  `CudaModel::validate_inputs`). The CUDA seat needs an explicit, gated,
  fail-closed path for LM rows (e.g., meta-declared LM pack + `--lm-mode`
  gating the decision-span guard for those rows only). **Not implemented or
  presumed here.**

## 7. Host proof results (commit 70a8944e854613c87974b5fb4be236ae2896163c)

All host-only; no CUDA compiler, GPU, provider, pool, or dataset used.
Every test passes in **three build variants: g++ plain, clang++ plain,
clang++ ASan+UBSan** (`-fsanitize=address,undefined -fno-sanitize-recover=all`,
`detect_leaks=1`).

| Test | Driver | Checks | Covers |
|---|---|---|---|
| `tools/lm_layout_cpu_test.cpp` | `tools/test_lm_layout.py` | 21,589,853 | default-off **byte identity** vs verbatim 28a8ab1 reference (offsets + init values, 7 configs × 5 seeds, explicit-0 and default-constructed); lm_mode=1 **init-prefix equality** (first base floats bit-identical); exact pins 7,878,656 → 12,113,664 / off_lm_head 7,878,656 / tail 4,235,008; layout contiguity tiling; determinism; invalid `lm_mode` + sentinel-mismatch **fail-closed** (fork-verified exit 1) |
| `tools/lm_bridge_cpu_test.cpp` | `tools/test_lm_bridge.py` | 36 | **round-trips** (strip/attach byte-identity incl. trained-shaped payloads, verbatim prefix, production re-encode identity, cross-mode decode rejection); **negatives**: wrong-num_params (both directions), not-at-tail (extra-after-head, truncated head, wrong decision count), identity (corrupted fingerprint), cross-arm (arm-B ctxs vs arm-A source, mixed-arm pairs), truncation (short payload/header, trailing byte), legacy raw payload |
| `tools/lm_loss_cpu_test.cpp` | `tools/test_lm_loss.py` | 461 | CPU reference loss: **central finite-difference dW/dH checks** (every entry, two cases incl. PAD masking); token-weighted normalization vs mean-of-means; label boundary (len=1 rows, zero-predicted batch throws, padding never read); specials (pad/unk label throws, other specials + last vocab ID accepted); no output-side masking (W=0 → loss == log V) |

Also verified: `src/train.cpp` and `src/infer.cpp` still compile cleanly
against the edited headers (host drivers unchanged; `src/model.cu` untouched
— no nvcc on this seat, and no kernel change was made or needed for the
default-off gate).

Reference header `tools/lm_mode_incumbent_reference.h` is a **mechanically
generated verbatim transcription** (namespace rename only) of
`src/param_init.h` at base `28a8ab1`, created before the edit; the layout
test compares the shipping code against it.

## 8. Non-goals and required next steps

- No CUDA kernel, launcher, driver-flag, or data-pack change is made or
  implied by this seat. `src/model.cu` is byte-untouched.
- No PMC pack was built or formatted; no GPU job was submitted; no Modal
  spend; no OD data touched.
- Before any CUDA implementation seat: lead design review of this document
  (policies in §5–§6 are proposals), then a separately reviewed
  implementation assignment covering: LM-row span-guard gating, forward /
  backward kernels for `off_lm_head`, loss accumulation matching §5,
  optimizer wiring per the W_lm ruling, driver flags, and the LM pack
  producer + preflight per §6.
