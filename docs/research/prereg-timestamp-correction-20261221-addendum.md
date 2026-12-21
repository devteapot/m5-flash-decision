# Addendum to the timestamp correction (append-only)

Filed 2026-12-21T19:38:57Z by pod-model (timestamp from `date -u` at filing, not estimated).

The clarification note committed in e465e96aa48d39360a14aad690a02869ed43202c
(docs/research/loop14-combo-interaction-clarification.md) carries the in-body
string "Filed 2026-12-21T19:45Z", another author clock-estimate typo. Actual
filing = commit time **2026-12-21T19:38:45Z** (git timestamp of e465e96).
Nothing depends on that string (the note is a clarification, not a gate
document; no run references it), but the record should be exact.

Standing rule adopted by pod-model: every timestamp written into an evidence
document comes from `date -u` output captured at write time, never from
memory or estimation.
