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
| `docs/archive/` | Byte-preserved program, reflection, and interface history; never active instructions and never rewritten |
| `docs/reflections.md` | Manager feedback log (history) |
| `docs/interface-changes.md` | Append-only interface decision log (IC-1..IC-9); later entries supersede earlier ones, including IC-8's v2 infer restoration and IC-9's active-code cleanup |
| `tools/bf16_stage0/model_cpu_test.cpp` and `tools/bf16_stage0/run_model_tests.py` | Frozen BF16 Stage-0 host-only fixtures for the current v2 model. CMake does not build them. Exact paths only; neighboring files stay scanned |
| `m5-loop*/`, `worktrees/` | Old experiment worktrees — frozen experiment state; never rewrite |
| `reviews/`, `swarm/`, `pool/queue/`, `pool/hold/`, `pool/claimed/`, `pool/done/`, `pool/logs/`, `pool/daemon.*`, `pool/agent-census.json` | Runtime state, not the main active path |
| `.git/`, `node_modules/`, `build/`, `__pycache__/`, `checkpoint.bin`, `run.log`, `nohup.out`, `.nohup.out`, `.agents/skills/modal/references/` | Git/dependency/build/runtime artifacts and cached provider references |
| `.cache/` directories, any depth (walk-mode pruning) | Runtime download/cache dirs holding third-party source/data (e.g. `evals/phase0/.cache/<sha>/`, a downloaded eval bundle); not active project source. This exclusion does NOT authorize DL frameworks in project source, and `evals/phase0` outside `.cache/` remains fully scanned |
| root-level `data/` only (walk-mode pruning) | The root dataset directory; nested directories named `data` (e.g. `docs/data/`) are active documentation and are scanned |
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
- **Enumeration difference (by design):** tracked mode applies only the
  file-level allowlist above; walk mode additionally prunes directories named
  `.git`, `__pycache__`, `node_modules`, `build`, `.cache` (any depth) and the
  root-level `data/` dataset directory only — nested `docs/data/` stays
  scanned. Runtime download caches (`.cache/`) are third-party runtime
  artifacts, not active project source; excluding them does not authorize DL
  frameworks in project source.
- **Enforcement machinery is exempt** (it must quote legacy patterns to define
  the rules): `tools/legacy_scan.py`, `tools/test_legacy_scan.py`,
  `tools/test_active_path.py`, and this file (`docs/legacy-policy.md`).
- **One rule-specific provenance literal is exempt:** for `legacy-model-ref`
  only, the exact full line `    "tools/bf16_stage0/model_cpu_test.cpp",` in
  `tools/bf16_l4_envelope_adapter.py` is allowed because that adapter names the
  frozen fixture solely to verify its Git blob and never compiles or executes
  it. This is not a file exemption: adjacent lines, different indentation or
  content, the same literal in every other file, and every other scanner rule
  remain active. `test_adapter_provenance_literal_exception_is_exact_and_narrow`
  proves those boundaries in both walk and tracked-path use.

## 4. Scanner rules (`tools/legacy_scan.py`)

| Rule | Fires on | Rationale |
| --- | --- | --- |
| `legacy-model-ref` | `model_cpu` anywhere in a scanned file, except the single exact adapter provenance line documented in section 3 | Reference to the removed gridworld CPU reference model; no CPU model exists for the current target |
| `gridworld-v1-api` | `\b(eval_batch\|num_seqs\|seq_mask)\b` | Gridworld v1 Model/Dataset API in the active path; v2 is `train_batch(uint16 tokens, lens, ks, targets)` / `eval_probs` |
| `dl-framework` | `import/from torch\|tensorflow\|keras\|jax\|flax\|haiku\|optax`, or `torch.`/`tensorflow.`/`jax.`; matches inside `http(s)://` or `www.` URL spans are ignored (citation links such as dataset-catalog URLs are not framework usage), while real references in prose/code still fire — including on the same line as a URL; scheme-less bare domains still fire | Active stack must stay plain CUDA/C++; PyTorch is not authorized in project source |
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
| `train-time-budget-default` | `src/train.cpp` containing `time_budget_sec = 300` | The pre-pivot 300 s train default must not return; `--time-budget` is required explicitly (IC-9) |
| `train-budget-validation-missing` | `src/train.cpp` lacking `time_budget_set` | train must track explicit budget supply and reject missing/nonpositive values during parsing (IC-9) |
| `v1-compat-api-reintroduced` | active `src/*` containing v1 `BatchResult` fields (`loss_all`, `loss_action`, `num_tokens_*`, member `accuracy`) or a `num_params()` method call | Removed v1 compatibility APIs must not return (IC-9); prose uses of the word "accuracy" are not flagged |
| `merge-conflict-marker` | any scanned file with a line starting with seven `<` or seven `>` (followed by a space or end-of-line), or a line of exactly seven `=` | Unresolved merge-conflict markers must never be committed to project source/docs (found and fixed in `docs/interface-changes.md` at `d57b05b`); scanner/test self-matches are handled by the machinery exemption plus dynamically constructed fixture strings |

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

### Turns 5–8 (guard scheduling, allowlist alignment, active-code cleanup)

- **Persistent guard:** the `legacy-guard` cron loop (schedule `6e5603ee`,
  900 s) was scheduled with manager authorization; see section 7.
- **Allowlist alignment (turns 6–7):** `pool/hold/` added to walk-mode
  exclusions; root-level `results*.tsv` and `pool/daemon.*` wildcards
  implemented via a shared `_is_runtime_file()` helper so the tracked and walk
  enumeration paths share one file-level decision (`_is_allowlisted` final
  loop; walk prunes directories only). Hermetic tests cover held-job JSONs,
  root results archives, `pool/daemon.lock`, and nested `src/results-*.tsv`
  (which stays active) in both modes, including a real temp git repo for the
  tracked path.
- **Active-code cleanup (turn 8, IC-9):** `src/train.cpp` lost its internal
  `time_budget_sec = 300.0` default — `--time-budget` is now required for every
  direct invocation (`time_budget_set` tracking + clear parse errors for
  missing/nonpositive values; verified by a compiled `parse_args` behavioral
  harness, no GPU needed). `src/model.h` lost the unused v1
  `ModelConfig::num_params()` formula and the unused v1 `BatchResult`
  compatibility fields (v2 `nll`/`brier`/`num_examples` and the
  `Model::num_params` member semantics unchanged; re-grep proves zero
  references remain). `src/model.cu` received COMMENT-ONLY updates (init
  parameter-layout comment no longer references the removed formula;
  comment-only diff proof: all 1429 non-comment lines byte-identical to HEAD).
  `pool/pool.py` gridworld metric regexes kept ONLY as an explicit frozen-log
  compatibility exception (comment-marked). New scanner rules:
  `train-time-budget-default`, `train-budget-validation-missing`,
  `v1-compat-api-reintroduced`. Manager remote verification COMPLETED: Modal
  run tags `20261221-132425-a9cfea` (200-step training) and
  `20261221-132526-125c64` (8-example inference) reproduced every required
  metric exactly, with exit 0 and volume saving disabled (see IC-9).

### Turn 9 (guard dispositions: citation URLs, runtime caches, conflict markers)

- **Citation-URL false positive (manager option (c)):** `dl-framework` now
  ignores matches inside `http(s)://` / `www.` URL spans (`URL_SPAN_RX` +
  `_line_match`), so dataset-catalog citations such as
  `https://www.tensorflow.org/datasets/...` no longer fire; real framework
  references in prose/code still fire, including on the same line as a URL.
  Scheme-less bare domains still fire (documented boundary in the scanner).
- **Root-only `data/` exclusion:** `data` moved from `EXCLUDED_DIR_NAMES`
  (any depth) to `EXCLUDED_ROOT_DIRS` (root only), so `docs/data/`
  documentation is scanned while the root dataset directory stays pruned
  (walk mode; tracked mode unchanged).
- **Runtime cache exclusion (manager option (a)):** `.cache` directories are
  pruned from walk scans wherever nested — runtime download caches holding
  third-party source/data (e.g. `evals/phase0/.cache/<sha>/`, a downloaded
  eval bundle). `evals/phase0` is NOT allowlisted as a whole and PyTorch is
  NOT authorized: the same real framework reference in phase0 source outside
  `.cache/` still fires (regression-tested).
- **Conflict-marker prevention:** new `merge-conflict-marker` rule flags
  line-start seven-`<` / seven-`>` markers and exact seven-`=` lines in any
  scanned file (manager found and fixed committed markers in
  `docs/interface-changes.md` at `d57b05b`). Fixture tests construct marker
  strings dynamically; scanner/test/policy files are machinery-exempt.
- Scanner VERSION bumped to 3; regression tests added (scanner suite now 32
  tests, all passing; active-path suite 23). Real-repo tracked and walk scans
  both exit 0 with zero findings, with the untracked research docs and the
  phase0 cache present.

## 6. Known remaining items (as of turn 9, 2026-12-21)

`python3 tools/legacy_scan.py --once` exits **0 with zero findings** on the
tracked main active path (and in `--all-files` audit mode; re-verified after
the turn-9 scanner changes, scanner VERSION 3). Remaining items:

- `build/` — stale local gridworld-era CPU-fallback build artifacts (see
  section 5); recommend deleting or rebuilding on a CUDA machine. Not touched
  by this role.
- `results.tsv` / `results-jev.tsv` are tracked despite `.gitignore` listing
  them — manager decision re `git rm --cached` (docs now state reality).
- `pool/pool.py` METRIC_RES keeps the gridworld-era regexes (`val_action_ce`,
  `val_all_ce`, `acc`) ONLY as an explicit frozen-log compatibility exception
  (comment-marked in code, IC-9): they parse pre-pivot `done/` records and old
  logs; display lines prefer v2 metrics with fallback. Not to be used for new
  runs; not removed in the turn-8 pass per manager instruction.
- **Policy/allowlist alignment:** §2 now documents the root-only `data/`
  exclusion, the nested `.cache/` walk-mode pruning, and the `dl-framework`
  URL-context ignore, matching scanner VERSION 3 behavior in both modes; the
  `results*.tsv` exemption remains root-level only (nested files with similar
  names stay active). No known mismatches remain.
- **`evals/phase0/` (untracked evals-team WIP):** source outside `.cache/`
  remains active-path and fully scanned — any real DL-framework reference
  there fires (PyTorch is not authorized); only the `.cache/` download-cache
  subdir is pruned in walk mode. The phase0 worker is separately adding
  `evals/phase0/.cache/` to `.gitignore` (concurrent change, not made by this
  role).

- **Turn 10 archive alignment:** scanner VERSION 4 excludes `docs/archive/` from
  the active path in both enumeration modes. Archived bytes remain unchanged.
  Regression coverage includes an archived legacy string and the same string in
  an active file. The scanner suite has 33 tests.

## 7. Event-driven enforcement

Hygiene runs only before publication or for a concrete legacy task. No recurring
schedule is active. The manager invokes a single-use hygiene agent, which reruns
the scanner and active-path tests and makes only minimal policy-compliant fixes
with regression coverage. It files a `reviews/ALERTS.md` WARNING with file:line
for anything out of scope or concurrent or uncertain.

Frozen history, old worktrees, results, runtime pool state, and the core model
and training files are never edited by that agent. The scanner remains the
authoritative up-to-date list.
