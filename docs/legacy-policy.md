# Legacy prevention policy — main active path

Status: ACTIVE (adopted 2026-12-21, branch `autoresearch/dec20`).
Enforced by `tools/legacy_scan.py` (read-only tripwire) with tests in
`tools/test_legacy_scan.py`. Owner: legacy-prevention operations role;
changes to this policy go through the manager.

## 1. Scope: what counts as LEGACY

LEGACY is exactly one of the following, in the **main active path**:

1. **Gridworld-target code or references in the active build/path** — e.g. the
   removed gridworld CPU reference model (`src/model_cpu.cpp`, deleted
   2026-12-21), the gridworld v1 Model/Dataset API (uint8 tokens + mask,
   per-position LM-head action loss, `eval_batch`-style entry points), or any
   build rule that compiles a non-CUDA model.
2. **Superseded pre-pivot protocol instructions that contradict the current
   stack and the canonical protocol** — e.g. wall-clock-second budgets
   (300 s budgets, "about 5 minutes" / "exceeds 15 minutes" timeout rules),
   "mid-pivot" status claims, claims that the experiment log is empty, or
   claims that runners lack `--seed` passthrough.

The current stack (non-negotiable):

- **Plain CUDA/C++ only** for model, training, and inference
  (`src/model.cu`, `src/train.cpp`, `src/infer.cpp`, `src/model.h`,
  `src/common.h`). No PyTorch / TensorFlow / JAX or any other deep-learning
  framework anywhere in the active path.
- **Python is allowed only** for data prep (`prepare.py`), runners
  (`modal_run.py`, `colab_run.py`, `fetch_checkpoint.py`), the pool
  (`pool/pool.py`), and repository tooling/monitors (`tools/`) — and never
  with a DL framework.
- **Canonical protocol:** every experiment is submitted with
  `--max-steps 38400 --time-budget 7200` (7200 s is a safety cap; the runner
  timeout is 9000 s), at least 3 paired seeds (42 / 123 / 456), and
  comparisons only at exactly equal step counts. A run truncated below 38400
  steps is `inconclusive`, never evidence. Reference main: commit `3244573`
  (pre-GQA + muon_lr 0.00125); paired mean val_nll 0.7222 (seeds 42+123),
  3-seed mean 0.7275; Bayes floor 0.694048 nats. See `program.md` Rules and
  `docs/reflections.md`.

Historical *mentions* of gridworld inside active files (provenance comments in
`src/model.cu`, "the old 300 s baseline" notes in `program.md`, gridworld rows
in the results logs) are **history, not legacy**, and are allowed. The scanner
targets code, build rules, and active instructions — not historical prose.

## 2. PRESERVED: frozen-history allowlist (never scanned, never rewritten)

The scanner skips these paths entirely:

| Location | Why |
| --- | --- |
| Root-level `results*.tsv` (including `results.tsv` and `results-jev.tsv`) | Frozen experimental evidence; append-only, never rewrite or delete rows. Nested source files with similar names are not exempt |
| `docs/pivot-jev-style.md` | Pivot rationale / history |
| `docs/research/` | Literature and scout briefs |
| `docs/reflections.md` | Manager feedback log (history) |
| `docs/interface-changes.md` | Append-only interface decision log (IC-1..IC-8); later entries supersede earlier ones, including IC-8's v2 infer restoration |
| `m5-loop*/`, `worktrees/` | Old experiment worktrees — frozen experiment state; never rewrite |
| `reviews/`, `swarm/`, `pool/queue/`, `pool/hold/`, `pool/claimed/`, `pool/done/`, `pool/logs/`, `pool/daemon.*`, `pool/agent-census.json` | Runtime state, not the main active path |
| `build/`, `data/`, `checkpoint.bin`, `run.log`, `nohup.out`, `__pycache__/` | Gitignored build/data/runtime artifacts |
| Git history itself | Never rewritten; deleted files remain recoverable there |

Note: `results.tsv` and `results-jev.tsv` are currently **tracked** on this
branch even though `.gitignore` lists them (gitignore does not affect tracked
files). Whether to drop them from tracking (`git rm --cached`) is a manager
decision; until then, treat them as append-only evidence either way.

## 3. Main active path (what the scanner scans)

- **Default mode:** all git-tracked files in the main worktree
  (`git ls-files`), minus the allowlist in section 2.
- **`--all-files` mode:** additionally walks untracked files (runtime state
  and old worktrees stay excluded). Useful for audits before files are
  committed.
- **Enforcement machinery is exempt** (it must quote legacy patterns to define
  the rules): `tools/legacy_scan.py`, `tools/test_legacy_scan.py`,
  `tools/test_active_path.py`, and this file (`docs/legacy-policy.md`).

## 4. Scanner rules (`tools/legacy_scan.py`)

| Rule | Fires on | Rationale |
| --- | --- | --- |
| `legacy-model-ref` | `model_cpu` anywhere in a scanned file | Reference to the removed gridworld CPU reference model; no CPU model exists for the current target |
| `gridworld-v1-api` | `\b(eval_batch\|num_seqs\|seq_mask)\b` | Gridworld v1 Model/Dataset API in the active path; v2 is `train_batch(uint16 tokens, lens, ks, targets)` / `eval_probs` |
| `dl-framework` | `import/from torch\|tensorflow\|keras\|jax\|flax\|haiku\|optax`, or `torch.`/`tensorflow.`/`jax.` | Active stack must stay plain CUDA/C++ |
| `cpu-fallback-build` | `CMakeLists.txt` builds `model_impl` from anything other than `src/model.cu` | No non-CUDA model may be built |
| `cmake-fail-clearly-missing` | `CMakeLists.txt` lacks `FATAL_ERROR` | Configure must fail clearly when CUDA is unavailable, never silently build a different/legacy model |
| `superseded-protocol` | `README.md` / `program.md` containing: `mid-pivot`, `fixed budget of 300`, `300 seconds`, `is in flight`, `about 5 minutes`, `exceeds 15 minutes`, `header row only`, `do not yet pass`, `else the CPU reference` | Superseded pre-pivot protocol text; one unambiguous active protocol only |
| `canonical-steps-missing` | `README.md` / `program.md` lacking `38400` | Instruction docs must state the canonical step budget |
| `canonical-cap-missing` | `README.md` / `program.md` lacking `7200` | Instruction docs must state the `--time-budget 7200` safety cap |
| `stale-time-budget-default` | `modal_run.py` / `colab_run.py` / `pool/pool.py` with `--time-budget ... default=300` | Runner defaults must not silently re-impose the pre-pivot 300 s budget |
| `cmake-infer-missing` | `CMakeLists.txt` lacking `add_executable(infer ...)` | The v2 infer target must stay in the active build (spec section 7) |
| `infer-v2-interface-missing` | `src/infer.cpp` lacking `eval_probs` | infer must use the v2 interface; v1 entry points are flagged by `gridworld-v1-api` |
| `colab-cuda-required-missing` | `colab_run.py` lacking a `CUDA is required` rejection | GPU-less Colab sessions must be refused with a clear error (CUDA-only build) |
| `cpu-fallback-doc` | runners containing `CPU reference` / `CPU runtimes` / `cpu fallback` (case-insensitive) | Runner docs must not describe a CPU fallback |
| `program-status-set-incomplete` | `program.md` output-format instructions lacking any of `keep` / `discard` / `crash` / `diagnostic` / `inconclusive` near `Status is one of` | The active verdict vocabulary must stay complete; truncated and noise-band runs are inconclusive |

Usage:

```bash
python3 tools/legacy_scan.py            # human report; exit 0 clean / 1 findings / 2 error
python3 tools/legacy_scan.py --once     # explicit single pass (CI/cron wrappers)
python3 tools/legacy_scan.py --json     # machine-readable report
python3 tools/legacy_scan.py --all-files # audit incl. untracked files
python3 tools/test_legacy_scan.py       # focused tests (temporary fixtures)
```

The scanner is read-only: it never writes to the scanned tree (verified by
`test_scan_is_read_only`). It performs a single pass per invocation.

## 5. Remediation log (2026-12-21)

- **`CMakeLists.txt`**: removed the non-CUDA fallback branch that built the
  gridworld CPU reference when nvcc was absent; configure now fails with
  `FATAL_ERROR` and a clear message. Evidence that the fallback was a real
  risk: the local `build/` directory had fallen into that branch
  (`CMAKE_CUDA_COMPILER:FILEPATH=NOTFOUND` in `build/CMakeCache.txt`, and
  `build/CMakeFiles/model_impl.dir/compiler_depend.make` shows
  `libmodel_impl.a` was compiled from the gridworld CPU source).
- **`src/model_cpu.cpp`: DELETED** after reference tracing proved it
  gridworld-only and unneeded by the current build:
  - it implements the v1 interface (`train_batch(uint8_t*, mask, ...)`,
    `eval_batch`, per-position LM-head action loss) with zero Jev-style
    markers (no DECIDE readout, options, k_max, or soft targets);
  - it **does not compile against the current v2 `src/model.h`**
    (`g++ -fsyntax-only` fails: v2 pure virtuals `train_batch`/`eval_probs`
    unimplemented → abstract class), as documented in
    `docs/interface-changes.md` IC-3;
  - the CUDA build never compiled it (CMake CUDA branch builds `src/model.cu`
    only; `create_model()` is defined in `src/model.cu`);
  - both runners skip missing files when packing (`modal_run.py`
    `os.path.exists` check, `colab_run.py` `os.path.isfile` check), so the
    deletion breaks no file transfer.
  Frozen copies remain in git history and in old experiment worktrees.
- **`README.md` / `program.md`**: updated to the actual current protocol —
  canonical 38400 steps with `--time-budget 7200` safety cap, paired-seed
  protocol (runners do pass `--seed`), current file roles; removed the
  superseded 300 s / 5-minute / 15-minute instructions and the stale status
  claims ("mid-pivot", empty log, missing seed passthrough, CPU fallback).
- **Added**: this policy, `tools/legacy_scan.py`, `tools/test_legacy_scan.py`.

### Turn 2 (2026-12-21, manager-authorized scope expansion; logged as IC-8)

- **`src/infer.cpp` rewritten for the v2 interface** (supersedes the IC-3
  exclusion): deterministic batch-1 driver using `load_meta()` +
  `Dataset::load(dir, split, k_max)` + `create_model()`/`init`/`load` +
  `eval_probs(uint16 tokens, lens, ks)`; prints per-example K / predicted
  argmax / target argmax / sampled outcome / option probabilities plus
  aggregate `infer_nll` / `infer_acc`. Canonical architecture defaults
  (128/4/4/512); vocab/max_seq/k_max/pad/decide from meta.json. Exit codes
  0/1/2. Verified with `g++ -fsyntax-only` against the current headers.
- **`CMakeLists.txt`**: `infer` target added back (links `model_impl`, src
  includes); legacy-retention comments removed. Build remains CUDA-only with
  the `FATAL_ERROR` guard.
- **Runners**: `src/model_cpu.cpp` removed from `modal_run.py` SEND_FILES and
  `colab_run.py` FILE_PATHS; CPU-fallback documentation removed;
  `colab_run.py` rejects `--gpu cpu` / GPU-less sessions ("CUDA is required");
  `modal_run.py --infer` now builds and runs the v2 `./build/infer` (ships the
  local checkpoint, else the volume's latest; new `--checkpoint`/`--split`/
  `--num-examples` flags; generated Modal app source updated and compile-
  tested). Training runs in both runners require an explicit `--time-budget`
  (default None + `parser.error`; build-only/infer/fetch exempt);
  `pool/pool.py submit` makes `--time-budget` required. `pool.py` now creates
  its state directories lazily (no import side effects) and displays v2
  metrics (`val_nll`/`val_acc`, with fallback for old records). Queue state
  and the running daemon were not touched.
- **Docs**: `docs/implementation-spec.md` stale gridworld/CPU-build statements
  fixed or marked history + new section 7 (current build/runner/inference
  contract); `docs/model-card.md` Training/Usage updated to the canonical
  protocol and v2 infer CLI; `docs/interface-changes.md` gained append-only
  entry IC-8; README/program.md file tables and status updated.
- **Scanner**: rules expanded (`cmake-infer-missing`,
  `infer-v2-interface-missing`, `colab-cuda-required-missing`,
  `cpu-fallback-doc`); `tools/test_active_path.py` added (19 hermetic tests:
  v2 infer source, CMake targets, runner file lists, CPU rejection, CLI
  budget behavior, generated-script compilation, pool no-state-writes,
  scanner cleanliness). **`python3 tools/legacy_scan.py --once` now exits 0
  with zero findings on the tracked active path** (was 14 findings at turn-2
  start, 33 at turn-1 start).

### Turns 3–4 (manager review findings closed)

- **Checkpoint mode isolation:** `modal_run.py` now ships a local checkpoint
  only for `--infer`; build-only, training, and fetch renders pass `None`.
  Rendered-source tests cover every mode and the no-local-checkpoint volume
  fallback, preventing unnecessary 4.3 MB transfers and accidental training
  inputs.
- **Complete verdict vocabulary:** `program.md` now includes `inconclusive`
  alongside keep/discard/crash/diagnostic, guarded by the
  `program-status-set-incomplete` scanner rule and wrapped-list tests.
- **Colab defense in depth:** `ensure_session()` rejects CPU/GPU-less requests
  before any status/create CLI call, including direct callers with an existing
  session. Hermetic tests prove zero CLI calls on rejection and unchanged
  normal GPU flow.

## 6. Known remaining items (as of turn 4 + remote verification, 2026-12-21)

`python3 tools/legacy_scan.py --once` exits **0 with zero findings** on the
tracked main active path (and in `--all-files` audit mode). Remaining items
are outside the scanner's pattern scope or outside this role's edit scope:

- `build/` — stale local gridworld-era CPU-fallback build artifacts (see
  section 5); recommend deleting or rebuilding on a CUDA machine. Not touched
  by this role.
- `results.tsv` / `results-jev.tsv` are tracked despite `.gitignore` listing
  them — manager decision re `git rm --cached` (docs now state reality).
- `src/train.cpp` still has an internal `time_budget_sec = 300.0` default
  (do-not-edit file); harmless now that every runner requires an explicit
  `--time-budget`, but worth aligning when train.cpp is next owned.
- `pool/pool.py` METRIC_RES retains the old gridworld metric regexes
  (`val_action_ce`, `acc`, ...) so pre-pivot `done/` records and logs still
  parse; display lines prefer v2 metrics with fallback. Judgment call:
  kept for backward compatibility with frozen logs.
- **Remote CUDA verification COMPLETED** on Modal T4: build-only run tag
  `20261221-130708-14a92f` compiled and linked both `train` and `infer` with
  exit 0 and no checkpoint transfer; infer run tag `20261221-130739-4a756a`
  loaded checkpoint sha256 `0a73ddf225fdfcba1c2820babb7c5276c0260fadda46c7db6af4b8ab08af3e23`,
  ran 8 val examples with exit 0, `infer_nll=0.543579`, and
  `infer_acc=0.875000`. See `docs/interface-changes.md` IC-8 for full evidence.

## 7. Recurring enforcement

The `legacy-guard` operations agent runs every **900 s** (schedule `6e5603ee`).
It reruns the scanner and active-path tests, makes only minimal policy-compliant
fixes with regression coverage in its owned files, and files a `reviews/ALERTS.md`
WARNING with file:line for anything out of scope or concurrent/uncertain. Frozen
history, old worktrees, results, runtime pool state, and the core model/training
files are never edited by this loop. The scanner remains the authoritative
up-to-date list.
