# Loop13-A C10 confirmation pre-registration

Registered: 2026-12-21T17:05:53Z.

Status: registered before any C10 training run. This is a new hypothesis after the 42/123/456 screen ended INCONCLUSIVE at `results-jev.tsv` line 136. It does not change that verdict or authorize a merge.

## Hypothesis

The attribute-wise sufficient-statistic mean-pool readout lowers paired `val_nll` on fresh seeds without a resolved regression in `val_brier`, `val_acc`, or `val_ece`.

The three completed screen pairs justify a confirmation test. They do not meet the KEEP gate. All four screen intervals cross zero. ECE is mixed across seeds and worse on the mean, so this panel uses 10 pairs rather than 6.

## Pinned comparison

The panel contains 20 fresh runs: 10 treatment runs and 10 direct-parent reference runs on the same respective seeds. Do not pool these runs with historical canonical runs.

- Treatment: `a8eee291940d28ecfcac71978caf5463b3440e2f`. Its `src/model.cu` blob is `d535176715571419bcb5f616f25def1f93c838bc`.
- Reference: `f547fc9c75866da2665deebbadf964840fda9172`, the direct parent of the treatment. Its `src/model.cu` blob is `a014269877692b04f2556a1eadcdcf0ba8573a61`.
- The canonical commits `f3454659fb71e72bfdf92ae89946a2bcf47e89f7` and `3758bb13c7b3e3f6d0b765ab3e3726d0a0bf8977` have the same `src/` tree and model blob as the reference. The new panel still uses only the direct parent as its reference label.
- Each arm runs from a clean detached worktree at its pinned commit.
- Every run uses exactly 38400 steps, batch 16, a 7200 second time budget, and an explicit Modal T4 provider. Both arms in a pair use the same seed and identical data and runner arguments. The runner log is the provider evidence.
- A run below 38400 steps or with a nonzero exit is inconclusive and does not count as a pair.

## Fresh seeds

The manager generated these seeds with `crypto.getRandomValues` before registration. Exact-string checks found none in `results-jev.tsv`, the pool JSON files, `program.md`, or `docs/`. They are disjoint from seeds 42, 123, and 456 and from every earlier recorded panel. The order is fixed.

1. `1438868485`
2. `318537985`
3. `1565481626`
4. `682754311`
5. `720057353`
6. `1455649754`
7. `165537599`
8. `966350547`
9. `808308476`
10. `1459959175`

A failed attempt may be rerun with the same seed after the manager records the failure. A rerun does not add a seed or increase the pair count.

## Gates and analysis

For each seed, subtract the reference metric from the treatment metric. Use the four gated metrics `val_nll`, `val_brier`, `val_acc`, and `val_ece`.

For the final 10 pairs, report the mean delta, sample SD, standard error, and two-sided 97.5% Student-t interval for each gated metric. Use 9 degrees of freedom and `k = t_0.9875,9 = 2.6850108468164544`.

- KEEP requires the upper NLL bound below 0, the upper Brier bound at most 0, the upper ECE bound at most 0, and the lower accuracy bound at least 0.
- DISCARD requires the lower NLL bound above 0, the lower Brier bound above 0, the lower ECE bound above 0, or the upper accuracy bound below 0.
- Every other result is INCONCLUSIVE and do-not-merge.

`val_kl` is excluded because the fixed Bayes floor makes it identical information to NLL. Separate pool jobs provide no latency claim. An internal KEEP is not an external SOTA claim.

## Termination

Run all 10 pairs. There is no early look, early stop, or interim verdict. Issue one final verdict after all 20 valid runs reach the ledger.

Do not add seeds, replace seeds, pool these runs with the screen, or continue after the final verdict without a new pre-registration.

## Evidence handling

The integrator appends one raw diagnostic row for each valid landing after checking the done JSON, log, source blob, seed, provider, step count, and checkpoint record. The manager appends the final verdict.

Download each checkpoint and compare its local SHA-256 with the training log and Modal sidecar. Preserve invalid attempts as invalid evidence. Do not merge the branch or promote a checkpoint to Hugging Face from this panel alone.
