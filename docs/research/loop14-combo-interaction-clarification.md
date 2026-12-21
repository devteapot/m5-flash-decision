# Append-only clarification: explicit interaction hypothesis for the loop14 combo screen

Filed 2026-12-21T19:45Z by pod-model. Append-only: the frozen plan in commit
`d9c70ed` (`docs/research/loop14-combo-plan.md`) is NOT edited; its gates,
seeds, references, and analysis are unchanged. This note makes explicit what
that plan's section 2 states in prose, in response to lead's 19:15:03Z flag
("pre-reg needs an explicit interaction hypothesis, not a bare stack") and
19:20:26Z ("Combo screen OK once its pre-reg (interaction hypothesis) lands").

## Formal interaction hypothesis (what the screen tests)

Define paired val_nll effects at equal steps (38400) on identical seeds:

- Δ_pool   = loop13-A (a8eee29) − direct parent (f547fc9): effect of pooled
  sufficient statistics alone. Public descriptive value on seeds 42/123/456:
  3-seed mean −0.0305 (ledger row L136; all three seeds negative).
- Δ_link|unpooled = probit link alone (loop12, 5c181e4) − its base: public
  verdict INCONCLUSIVE / DO-NOT-MERGE (ledger row L134) — the link showed no
  resolved gain while evidence extraction was still bottlenecked at [DECIDE].
- Δ_link|pooled = loop14 combo (d9c70ed) − loop13-A (a8eee29): **this is what
  the in-flight screen measures directly** — treatment d9c70ed vs the public
  a8eee29 reference runs on the same seeds 42/123/456.

H_int (interaction, not bare stack): the probit link's effect is CONDITIONAL
on evidence extraction being solved — Δ_link|pooled < 0 while
Δ_link|unpooled ≈ 0. Equivalently the two changes are super-additive:
|Δ(combo − f547fc9)| > |Δ_pool| + |Δ_link|unpooled|. A bare stack would predict
Δ_link|pooled ≈ Δ_link|unpooled ≈ 0 (no gain from adding the link); H_int
predicts a gain specifically because pooling removed the extraction bottleneck
that masked the link in loop12.

## Status boundaries (unchanged from the frozen plan)

- The screen is DESCRIPTIVE ONLY: seeds 42/123/456 and the public a8eee29
  reference runs are previously seen values and stay descriptive (lead
  19:20:26Z). No KEEP, merge, or claim from this screen.
- Any KEEP/merge of the combo would require a separately pre-registered fresh
  disjoint-seed panel (plan sections 6-7; lead 19:15:03Z), which would also
  need the loop13-A lean-path outcome on the base.
- Pre-reg ordering: plan committed in d9c70ed at 19:28:49Z, before the first
  GPU submission at 19:28:54Z (see correction note c0b94f1 for exact
  timestamps).
