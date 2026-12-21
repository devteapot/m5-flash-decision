# Provider-fix evidence report (branch `provider/fix`)

**Infrastructure validation only — this is not model-quality evidence.**

- Base: `c2a5b1fcf3a360a33c81fe422da228ca305e0b3a`
- Worktree: `/home/carlid/dev/m5-provider-fix` (isolated; main worktree untouched; not pushed)

## Fix summary
`pool/pool.py` resolved a job's provider from the *job* label, so a job marked `any`
fell through to the Modal branch regardless of the claiming worker — a Colab worker
label could cause Modal execution. `resolve_provider()` now resolves the concrete
provider from the claiming worker: explicit choices stay pinned, an `any` job inherits
the worker's concrete provider (Colab label never causes Modal, Modal label never causes
Colab), and invalid/unresolved providers fail closed before any runner is submitted.
`detect_actual_provider()` confirms the actual provider from runner-log markers only
(worker labels are not evidence), failing closed when markers are absent or conflict.

## Tests
- `python3 pool/test_pool.py -v`: **31/31 pass** (isolated temp pool, fake runners).
- Same suite against base `pool.py`: **27/31 fail** (non-vacuous; catches the bug).
- Existing suites: no regressions. The only failures (`evals/phase0` scorer-fetch,
  `tools/monitor` RealFrameValueTests) are byte-identical on a pristine base checkout.
- `tools/legacy_scan.py --once`: clean (exit 0).

## Colab probes (genuine Tesla T4; colab-operator skill; `--auth=adc`)
Raw logs captured under `/tmp/provider-evidence/colab/` (ephemeral); the SHA-256 values
below are the durable record. `detect_actual_provider()` returned `colab` for each log.

| Probe | Session | Result | SHA-256 of log |
|---|---|---|---|
| build-only T4 | `m5-provider-fix` | exit 0, build 100% | `de1109390724f1b6749842c467dcd960fe3f94d9e4a7ea6c963e50a260f3c96d` |
| 20-step T4 (no data yet) | `m5-provider-fix-20` | build 100%, train blocked (no `data/`) | `5af7a9b4590f29b7f460f0e0d0cf6806ce1debfc0225a8f514adbbd049027450` |
| 20-step T4, data-equipped | `m5-provider-fix-data20` | **exit 0**, build 100%, `num_steps=20` | `9eec8cce118b287e502f2674ebdb6f363009ecdb8b7182f80235f9aa8a5c842b` |

Data-equipped probe (`m5-provider-fix-data20`) metrics: `device=cuda:0`,
`peak_vram_mb=742.9`, `val_nll=1.609992`, `val_brier=0.409802`, `val_kl=0.915943`,
`val_acc=0.249400`, `val_ece=0.148913`, `latency_ms=1.545`, `num_steps=20`, `seed=42`,
`=== REMOTE EXIT: 0 ===`. Dataset verified self-consistent (17 files; token/len/target/k/
outcome sizes match `meta.json` splits). These numbers validate the provider/build/train
path only; they are not a model-quality claim.

## Cleanup
After each probe, `colab --auth=adc sessions` reported no active sessions and each session
was stopped in a finally path (`colab --auth=adc stop -s <session>`). No idle VMs remain.
