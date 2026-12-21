# Append-only correction: det-gate provider provenance (same-provider, not cross-provider)

Filed 2026-12-21T19:45:26Z by pod-model (timestamp from `date -u`). Append-only: no committed
document edited. Corrects pod-model's earlier internal claim (session notes)
that combo det gates 9e42471a + 114d23c3 demonstrated CROSS-PROVIDER
bit-identity (modal slot vs "colab" slot). Lead correction ~19:46Z: the
"colab-1" worker slot executes Modal (any-fallthrough), so both gates were
Modal-to-Modal.

## Verified facts (runner logs + done JSONs)

- Job 9e42471a (combo det 1/2): worker slot modal-3, log "running on Modal".
- Job 114d23c3 (combo det 2/2): worker slot colab-1, log "running on Modal",
  app ap-9JcDCCbdn8HdvQcHK7zXAi.
- Job 15621911 (lean REF det 1/2): worker slot colab-1, log "running on
  Modal", app ap-ulsNFIkJqDHlEwwDTyrAcG.
- Provider "any" jobs fall through to whichever worker slot is free; the
  colab-1 slot is Modal-backed (lead: "any-fallthrough bug"). Worker-slot
  names are not provider evidence (program.md rule 7; ledger's prior
  provenance corrections).

## What stands

- Bit-identity of each det pair is valid SAME-PROVIDER (Modal-to-Modal)
  determinism evidence: combo pair 9e42471a/114d23c3 (nll 0.773074 etc.
  identical) and lean REF pair 15621911/59650426 (nll 1.499925 etc.
  identical).
- NO cross-provider determinism evidence exists from these runs. Any
  cross-provider claim requires a genuine Colab execution, which remains
  unvalidated (provider-repair backlog; pod-perf track, evidence routed
  19:45:05Z).
- Full runs unaffected: submitted provider modal, pairs same-provider by
  pre-reg design.
