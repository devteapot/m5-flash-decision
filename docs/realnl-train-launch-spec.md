# Real-NL training launch spec (seat `realnl-train`)

Base: `rig/main` `28299d2fe79ffe4a07d4a12e29f259900203916a`. Branch:
`rig/realnl-train`. Scope: synthetic-only launch-path preparation. **No GPU
submission, no real external/OD dataset execution, no merge, no raw artifacts
from this seat.** Lead integrates the producer's audited dataset later.

Target shape: Gem4 from `rig/main` (d_model=128, 4 layers, 4 heads, d_ff=512,
K_MAX=8), external-only train vocab target **V=16,384** (never OD-derived
V34282), **T=1024**, **no P1 suffix truncation**, **batch 1**, **seed 42**,
from-scratch init (no checkpoint migration).

## 1. Data / meta / role / vocab contract (producer binaries -> `data/`)

`src/train.cpp` loads `--data <dir>` and requires exactly:

| File | Format | Contract |
|---|---|---|
| `meta.json` | JSON | root `vocab_size`, `max_seq_len`, `k_max`, `pad_id`/`unk_id`/`cls_id`/`sep_id`/`decide_id`, and `option_roles` that must match `vocab.json` (role image + vocab sha256 binding; `load_roles` re-derives and compares) |
| `vocab.json` | JSON | flat contiguous uint16 token->id map, specials fixed: `[PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [DECIDE]=4`; V <= 65,536 |
| `{split}_tokens.bin` | uint16 LE `[N*T]` | PAD-right; `[DECIDE]` at `len-1` |
| `{split}_len.bin` | int32 LE `[N]` | valid length in `[1, T]` |
| `{split}_k.bin` | int32 LE `[N]` | K in `[1, k_max]` (K<=8) |
| `{split}_target.bin` | float32 LE `[N*k_max]` | first K entries sum to 1, zero beyond K |
| `{split}_outcome.bin` | int32 LE `[N]` | in `[0, K)` |

Splits loaded: `train` + `val` (always), `cal` only with `--fit-temperature`
(**do not pass `--fit-temperature`** in this launch shape — no cal split).
Bounds agree across Python metadata, `load_meta`, and model init:
V <= 65,536, T <= 65,535.

Vocab provenance rules: build the training vocab from the approved training
source only, preserve specials 0..4 and every supplied ID, append contiguously
by `(-count, blake2b-128)` then missing role tokens (`format.py`
`--expand-counts ... --vocab-target 16384 --emit-option-roles`). Never build it
from OD text; never train on OD rows. No P1: every row must fit T=1024 at
format time — overlong rows are a format-time error, never silently truncated
(`format.py` without `--p1-truncate` raises before writing anything).

Expected model numbers at V=16,384 (lead formula, verified against
`param_init::compute_layout` on host): `num_params = 920,704 + 128*V =
3,017,856` (3.02M); checkpoint file = `92 + 4*num_params = 12,071,516` bytes
(92-byte header: magic 8 + u32 4 + identity sha256 hex 64 + num_params u64 8 +
payload_bytes u64 8, verified in `option_roles.h::encode_checkpoint`).

## 2. Train command contract

```
./build/train --data data --time-budget <SEC> --batch-size 1 --seq-len 1024 \
  --strict-seq-len --max-steps <N> --seed 42 --output checkpoint.bin
```

- `--time-budget` is REQUIRED (no default); `--max-steps > 0` caps steps for
  bit-reproducible same-seed runs.
- `--strict-seq-len` rejects, **before model init**: T above `meta.max_seq_len`,
  any row with `len > T` (runtime truncation), any row missing `[DECIDE]` at
  `len-1`, and dataset/meta width mismatches. At T=1024 == meta max_seq_len
  with all rows fitting, the pre-flight passes with zero truncation.
- `--batch-size 1 --seq-len 1024 --seed 42` reach the model interface
  unchanged (proven on host: `FAKE_TRAIN_BATCH batch=1 seq_len=1024`,
  `FAKE_MODEL_INIT ... seed=42`).
- Runners: `colab_run.py` and `modal_run.py` now accept a first-class
  `--strict-seq-len` flag (forwarded to `./build/train`; absent by default);
  `pool/pool.py submit --extra "..."` forwards extra args verbatim into the
  runner command line. `colab_run.py` packs `FILE_PATHS` + **every file in
  `data/`** into one tarball — keep `data/` to exactly the contract file set
  (no nested dirs, no stale files).
- Checkpoint retention: `colab_run.py --checkpoint-out LOCAL_PATH` downloads
  the remote `checkpoint.bin` after a successful run and verifies its
  size+sha256 against the remote-reported `CHECKPOINT_REMOTE_SIZE` /
  `CHECKPOINT_REMOTE_SHA256` markers **before** the session is stopped, so a
  pilot checkpoint survives for later evaluation. Default: no download (the
  checkpoint stays remote and is lost at stop). Rejected with `--build-only`;
  skipped on failed runs; download retried once; mismatch/missing markers/
  download failure all exit non-zero. Modal already retains checkpoints in
  the `m5-checkpoints` volume (`--keep` downloads + verifies locally).

## 3. Launch stages

### (a) Actual-shape smoke — short, small time cap (32-128 steps)

Preflight (local, no GPU; synthetic fixture only until lead integrates
producer binaries):

```bash
cd /home/carlid/dev/m5-rig/wt/realnl-train
git rev-parse HEAD                                    # record exact SHA
python3 evals/od-adapter/synthetic_realnl_train_fixture.py --out data   # SYNTHETIC only
python3 -m unittest discover -s evals/od-adapter -p 'test_realnl_*.py' -v
# host driver proof (no nvcc needed):
g++ -std=c++17 -Wall -Wextra -Werror -I . \
  evals/od-adapter/realnl_train_host_driver.cpp -o /tmp/realnl_driver
/tmp/realnl_driver --data data --time-budget 60 --max-steps 4 --batch-size 1 \
  --seq-len 1024 --strict-seq-len --seed 42 --output /tmp/ckpt.bin
```

Smoke on Colab (after `data/` holds the actual-shape binaries; **commit
first** so the shipped hash matches):

```bash
git add -A && git commit -m "<seat msg>"     # commit before GPU submit
python3 colab_run.py --gpu T4 --session realnl-smoke --time-budget 600 \
  --max-steps 64 --batch-size 1 --seq-len 1024 --strict-seq-len --seed 42
```

or via the pool (push notifications to the submitting seat):

```bash
python3 pool/pool.py submit --worktree /home/carlid/dev/m5-rig/wt/realnl-train \
  --desc "realnl-train: t1024 v16384 batch1 smoke" --provider colab --gpu T4 \
  --time-budget 600 \
  --extra "--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 64 --seed 42"
```

Smoke success = build OK, strict pre-flight passes, `num_steps` reaches the
cap, checkpoint saved, and step time / `peak_vram_mb` recorded (Gate-C
evidence). No quality claim from a smoke.

### (b) Full pilot — only after lead GO

Proposed 200 steps (plan section 8 stage 5), same provider (Colab), frozen
data/vocab/checkpoint hashes recorded before launch, **checkpoint retained
locally** via `--checkpoint-out` (verified size+sha256 before session stop):

```bash
python3 pool/pool.py submit --worktree /home/carlid/dev/m5-rig/wt/realnl-train \
  --desc "realnl-train: t1024 v16384 batch1 pilot-200" --provider colab --gpu T4 \
  --time-budget 1800 \
  --extra "--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 200 --seed 42 --checkpoint-out checkpoint.bin"
```

(`checkpoint.bin` is gitignored; a relative `--checkpoint-out` resolves inside
the worktree when submitted via the pool. Direct `colab_run.py` usage takes
the same flag.) Any A/B comparison must be same-provider (cross-provider
comparisons are not confirmatory). Scale beyond the pilot needs a new GO
after pilot review.

### (c) Done / log / metric collection (aggregate-only)

- `pool/done/<id>.json` — parsed metrics (`val_nll`, `val_brier`, `val_kl`,
  `val_acc`, `val_ece`, `latency_ms`, `num_steps`, `peak_vram_mb`,
  `exit_code`) + commit + elapsed; `pool/logs/<id>.log` — full log;
  `python3 pool/pool.py status` — queue/claimed/done overview.
- Grep-able train stdout lines to record: `meta:`, `loaded:`,
  `role_image_sha256:`, `vocab_sha256:`, `model: ... params=`,
  `val_nll/val_brier/val_kl/val_acc/val_ece`, `latency_ms`, `num_steps`,
  `seed`, `device`.
- Checkpoint artifacts: Colab — remote `/content/m5-flash-decision/checkpoint.bin`;
  with `--checkpoint-out LOCAL_PATH` it is downloaded and verified
  (size+sha256 vs the remote `CHECKPOINT_REMOTE_SIZE`/`CHECKPOINT_REMOTE_SHA256`
  markers) **before** the session stops, otherwise it is lost at stop
  (`--keep-session` leaves it on the VM). Modal — volume
  `m5-checkpoints/<run_tag>/checkpoint.bin` + `meta.json` sidecar
  (size+sha256) and `latest/` mirror; `--keep` downloads and verifies
  locally. Expected size at V=16,384: 12,071,516 bytes.
- Reporting is aggregate-only: metrics, hashes, counts, step times. Never raw
  rows, row/group IDs, token strings, count artifacts, vocab JSON, or
  converted binaries in commits or messages. **No quality/promotion/release
  claim without same-provider evaluation and reviewer disposition.**

### (d) Concrete blockers / caveats

1. **Producer dataset not yet integrated** — `realnl-producer` final audited
   binaries are pending (reviewer-data returned ISSUES on `4f07d85`; fixes
   in flight). Until lead integrates them, only the synthetic fixture exists
   at this shape; smoke commands above are copy-paste ready either way.
2. **No CUDA execution claimed** — host has no nvcc; all evidence here is
   host-side (format, dataset validation, strict pre-flight, arg forwarding,
   param count). Actual-shape step time, VRAM, and repeat determinism
   (Gate-C) are unmeasured and must be measured on Colab before any budget
   or architecture claim.
3. **Large-V backward cost unmeasured** — embedding gradient work scans the
   vocab (plan section 4); at V=16,384/T=1024 it may dominate step time.
   The smoke must record step time before any scale decision.
4. **`data/` preflight** — runners pack every file in `data/`; it must contain
   exactly the contract file set for the target shape (currently the private
   dir is empty). Stale V162/T256 files would silently ship the wrong shape.
5. **Colab quota is intermittent** (tier-gated at times) — re-probe with a
   small job before relying on a slot; the plan names Colab for Gate-C/pilot
   (no Modal probe for Gate-C).
6. **`--fit-temperature` must not be passed** — no `cal` split in this launch
   shape; strict + fit-temperature preflights `cal` and would fail closed.

## 4. Evidence (this branch, host-only)

- `evals/od-adapter/synthetic_realnl_train_fixture.py` — deterministic
  synthetic fixture builder (V=16,384 exactly, T=1024, K 2..8, train-only
  vocab with zero train OOV and val-only OOV -> [UNK], byte-exact targets,
  zero truncation, aggregate-only format report).
- `evals/od-adapter/realnl_train_host_driver.cpp` — real `src/train.cpp`
  main + FakeModel with host `param_init::compute_layout`; proves the strict
  smoke argv end-to-end on host (`params=3017856`, `batch=1 seq_len=1024`,
  `seed=42`) and every strict fail-closed path before model init.
- `evals/od-adapter/test_realnl_train_launch.py` — 19 tests covering fixture
  shape, host driver pass/fail paths, colab/modal flag forwarding, tarball
  data-file completeness, mocked colab `main()` runner emission, and pool
  submit->run_job forwarding.
- `colab_run.py` / `modal_run.py` — new first-class `--strict-seq-len` flag;
  `colab_run.py` also gains optional `--checkpoint-out` download +
  size/sha256 verification before session stop (pilot retention).
- Test results: new suite 28/28 OK (incl. 9 checkpoint-retention tests:
  flag/validation, template marker mode isolation, helper units, mocked
  download+verify-before-stop ordering, mismatch/missing-marker/download-
  failure/failed-run paths, pool pilot forwarding); `tools/test_active_path.py`
  25/25 OK; adapter discover suite OK (8 pre-existing skips).
