# Append-only rebase mapping note (rig/pod-model onto rig/main a4e3db4)

Filed 2026-12-21T19:43:08Z by pod-model (timestamp from `date -u` at filing). Append-only:
no document content changed; only commit hashes changed by the rebase.

## Why

Lead directive (~19:39Z and ~19:43Z): rebase rig/pod-model onto the new
docs-only rig/main base (0bbcd76 + a4e3db4). Done at 2026-12-21T19:43:08Z.

## Hash mapping (old -> new, content byte-identical)

| old hash | new hash | content |
|---|---|---|
| bcb8ff1a1f0db2b100595f8bf65b6968b7a0f8e9 | 80cd063 | loop13-A lean path pre-reg |
| c0b94f1 | 9a2009d | pre-reg timestamp correction |
| 06589a6 | ae097e4 | lean13a final analysis script |
| e465e96 | 0f76330 | loop14 combo interaction clarification |
| 3cdd335 | 55be017 | timestamp correction addendum |

## Evidence-chain preservation

- Running/queued lean det-gate job descriptions reference "pre-reg bcb8ff1".
  That hash remains resolvable via archive ref `archive/prereg-bcb8ff1`
  (points at the original commit); the full pre-rebase tip is preserved at
  `archive/pod-model-pre-rebase-20261221` (3cdd335).
- The pre-reg DOCUMENT content is byte-identical before/after rebase
  (verified by git show); only commit hashes changed.
- Full-run submissions after this note reference the new pre-reg hash
  80cd063 (same content as bcb8ff1).
- In-flight screens are unaffected: rig/main changes are docs-only (no code);
  combo worktree (loop14/gem-combo @ d9c70ed) and lean worktrees
  (m5-lean13a-treat @ a8eee29, m5-lean13a-ref @ f547fc9) are untouched.
- ECE position unchanged: analytic ECE diagnostic-only under frozen rev3
  (rev4 + independent review is the only adoption path); promotion gates
  remain val_nll/val_brier/val_kl/val_acc — matches the lean pre-reg as
  committed.
