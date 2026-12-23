# Production quote preflight proposal

## Status and authority

This is a CPU-only proposal for lead review. It does not implement or execute a production preflight. It does not authorize a provider or provider-status call, network access, GPU work, training, a rig/main merge or push, raw-LM work, BF16 on T4, or production execution.

The authorizing record is `logs/lead-pod-arch-dtype-stage-amendment-accept-fb033e1-20261223.json`, SHA-256 `1b3d0e7e236b6ea3aaa9e2fd3a25ef223aabb2f566ee93fa7bf1b303ab93591b`. Its `authorized_next` permits this proposal only. Its `required_before_any_future_GO` still requires implementation, tests, and fresh live-SHA verification.

The proposal base is `fb033e1f054f600baafae8b119836aec00652afc` on `rig/pod-arch-dtype-stage-da8ca88`. The accepted protocol ruling is `logs/lead-pod-arch-dtype-stage-ruling-cc60df6-20261223.json`, SHA-256 `1f0cb8bde6fd1598425985296400669432c1ff25f2a5201a80fe2e28ee871c7d`.

## Exact reference pins

These pins identify the proposal inputs. They are not blanket approval for a future launch. Every live file and argv must be reverified at the future GO.

| Item | SHA-256 | Purpose |
| --- | --- | --- |
| Accepted candidate HEAD | `fb033e1f054f600baafae8b119836aec00652afc` | Proposal base |
| Lead acceptance record | `1b3d0e7e236b6ea3aaa9e2fd3a25ef223aabb2f566ee93fa7bf1b303ab93591b` | Proposal authority |
| Protocol ruling | `1f0cb8bde6fd1598425985296400669432c1ff25f2a5201a80fe2e28ee871c7d` | Dtype and transport rules |
| Independent amendment review | `60e37f063ce7b000ce46fffac7612fdd2c3f94ccc979652824ce06133b93a96b` | Accepted CPU review |
| Amendment evidence | `72c493e74c7aff43df7a39fb640911fd3ad3640611e15759cf83911d9c39c33e` | Accepted test evidence |
| Executing-pool characterization | `0925cdee9680d69a37b77f932633fc181c59911e91782aec1f76b8a2efd2fd89` | Mocked transport evidence only |
| Executing `pool/pool.py` | `5242bcb4d44f2ac74dbfed9a0809dfeffa860d54a8e98d2beef26f815cfb2185` | Required reference pin; reverify live |
| Historical Colab runner | `6e746111fbf794da7deeec37c8cd75a161eb9b8f2955af476de5264092a6328e` | C0 and T fixtures only |
| Candidate Colab runner | `b6cf2d7ec1441a1569d8482d0afe3eb2d85e2b8b3a7fde5d6bb807c489d0de9e` | `fb033e1` render reference |
| Candidate protocol oracle | `d36adfaedb085fbc335b41520187d5a0142ad6100a6787564da2ca1f44077d65` | Test oracle, not production code |
| Live main Colab runner observed at proposal time | `8e08a361e5eb18f4a7c6c94095c3ce78635d3bcb041b10140780f4ceabeabaee` | Observation only; not approved |

The live main repository was at `e5603fdbf451d21e8bc9962351dec99ad38f1ff5` when this proposal was written. Its `pool/pool.py` is an uncommitted modification. The live Colab runner differs from the candidate and historical runner lines. These are reasons to require fresh per-GO pins, not reasons to substitute one runner for another.

New preflight module and test SHAs are `PENDING_IMPLEMENTATION_AND_INDEPENDENT_REVIEW`. No production module is proposed as approved by this document.

## Scope

The first implementation should target new post-IC17 Colab decision-training submissions. This is the path used by the accepted Stage 2 evidence.

Historical pre-IC17 FP32 pins remain grandfathered. The new gate must not reclassify or rerun them solely for this policy. Standalone infer, raw LM, Modal execution, and BF16 on T4 are outside this proposal.

A preflight PASS means `PASS_PREFLIGHT_ONLY`. It never means provider, production, quality, timing, scaling, promotion, or readiness approval.

## Required gate placement

Implement one reviewed module, proposed as `pool/quote_preflight.py`, with pure validation functions and no provider SDK imports. Its test file is proposed as `pool/test_quote_preflight.py`. Lead must name the final paths and pins before implementation.

Use two gates:

1. A submit-side gate runs before any queue file is written. It gives an early BLOCKED result for malformed input.
2. A worker-side gate runs inside `run_job` after the job record is read and before any provider subprocess. This gate is mandatory. A submit-side check alone is insufficient because queue files and live code can change before claim.

Both gates must call the same reviewed module SHA. Submit-side hashing covers the exact canonical job bytes proposed for the queue write. Worker-side hashing covers the claimed bytes and compares them with that registration. The worker must write the same job-record SHA into its result evidence. The done record must preserve that identity.

A running daemon can hold old code after the file changes. At any future production GO, lead or ops must start a fresh daemon from the pinned pool file and record its PID, start time, command line, and pool SHA. The worker must recheck that identity before execution. This proposal does not restart or signal any daemon.

## Fail-closed input rules

Version the initial schema as `quote-preflight-job-v1`. Required submit fields are `id`, `worktree`, `provider`, `gpu`, `time_budget`, `extra`, `desc`, and `submitted`. The worker must preserve the original job-record SHA in its evidence. Any schema extension needs a new version and lead pin.

The preflight must apply these rules in order and stop at the first mismatch:

1. Decode the job record as strict UTF-8 JSON. Reject duplicate object keys, unknown fields, missing required fields, wrong field types, and non-finite numbers.
2. Compare the raw job-record SHA, worktree HEAD, pool SHA, runner SHA, protocol-record SHA, and raw `extra` SHA with the lead-pinned values.
3. Reject NUL and other control characters. Parse `extra` with the same POSIX `shlex.split` semantics as the pinned pool. Convert every lexing error into a writable BLOCKED result.
4. Require the registered raw `extra` string and parsed-argv SHA to match. Equivalent but different quoting is BLOCKED unless that exact raw form is registered. This rejects ambiguous concatenated quotes instead of normalizing them silently.
5. Reject duplicate options in the runner argv and inside `--train-args`. The initial duplicate allowlist is empty. This includes repeated `--train-args`, `--compute-dtype`, `--time-budget`, and `--checkpoint-out`.
6. Require exactly one `--train-args` value. Parse that value with the same strict lexer. Reject a nested `--train-args` and any missing or empty value. A first-class runner dtype flag requires a separate runner amendment and updated pins.
7. Require exactly one separate `--compute-dtype fp32` or `--compute-dtype bf16` token pair in the train argv. Reject the equals form, invalid values, missing values, and declaration mismatches.
8. Require the ruled dtype triple and an integer, non-boolean GPU sm major. Matched arms must have identical dtype triples and GPU majors. BF16 requires sm_80 or newer. T4/sm75 remains BLOCKED.
9. Render the remote command only through the exact pinned runner adapter. Compare the rendered-command SHA and parsed train argv with the lead-pinned values. Reject every extra, missing, or reordered token.
10. Rehash the pool, runner, adapter, job record, and rendered command immediately before the provider call. Any change is BLOCKED. Never retry or fall back automatically.

Use an allowlist for remote-shell values, not a blacklist. The first implementation should reject shell substitution, redirection, control operators, and whitespace inside individual path or number values. The structured `--train-args` value may contain spaces only between validated train tokens. A path containing spaces needs a separate remote-shell quoting design and lead GO.

## Runner adapter boundary

The adapter may import the exact pinned runner only after its SHA matches. It may call only the reviewed pure parser, validation, and command-render functions. It must not call runner `main`, submission functions, provider functions, or status functions.

The adapter and its tests must prove zero provider, network, GPU, and real-training calls. A process guard must fail the test on an unexpected executable. Mocked transport evidence is useful test evidence, but it does not replace the production gate.

## Evidence and failure behavior

Write each result with `O_EXCL` under a `0700` directory with `0600` files. Records stay aggregate-only and include:

- Verdict and stable reason codes.
- Raw job and `extra` SHAs, plus parsed-argv SHA.
- Pool, runner, adapter, protocol, and rendered-command SHAs.
- Daemon identity evidence when the worker-side gate runs.
- The first blocking stage and field.

Do not include raw corpus rows, token strings, or predictions. A BLOCKED result must be writable even when evidence is malformed or non-finite. Missing evidence is BLOCKED, never implicit PASS.

## Required CPU test matrix

| Fixture | Required result |
| --- | --- |
| Valid explicit-FP32 T4 protocol | `PASS_PREFLIGHT_ONLY` |
| Valid BF16 protocol on verified sm_80+ fixture | `PASS_PREFLIGHT_ONLY` |
| Registered C0 and T nested-quote transport forms | Lexer preservation only; no protocol reclassification |
| Duplicate runner option | BLOCKED |
| Duplicate train option or dtype flag | BLOCKED |
| Duplicate `--train-args` | BLOCKED |
| Unclosed quote or trailing escape | BLOCKED before provider call |
| NUL, newline, invalid UTF-8, or duplicate JSON key | BLOCKED |
| Alternate quoting with an unregistered raw SHA | BLOCKED |
| Shell substitution, redirection, or control operator | BLOCKED |
| Pool, runner, HEAD, job, or rendered-command SHA mismatch | BLOCKED |
| File change between verification and use | BLOCKED |
| Daemon loaded-code identity mismatch | BLOCKED |
| Missing GPU pin, matched-arm mismatch, or BF16 on sm_75 | BLOCKED |
| Path containing spaces without a reviewed remote quoting rule | BLOCKED |

Run the suite on Python 3.14 and 3.11. Include mixed valid and invalid cases, malformed evidence, non-finite values, and a process guard. Record exact test and log SHAs.

## Implementation sequence requested from lead

1. Name the implementation base, final module paths, and reviewer.
2. Authorize a minimal pod-branch implementation and its CPU tests. Do not edit the live pool during this step.
3. Require independent review, dual-interpreter tests, adversarial cases, and process-guard evidence.
4. Pin the reviewed preflight, pool, runner, adapter, protocol, and rendered-command SHAs for a separate CPU integration GO against copies of the live files.
5. Require a separate production GO before installation or daemon restart. At that GO, reverify every live pool, runner, remote-command, data, init, and argv SHA immediately before execution.

No provider call or production execution is requested now.
