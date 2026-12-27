#!/usr/bin/env python3
"""nl1_synthetic_items.py — deterministic SYNTHETIC item fixtures for NL1 tests.

Generates OD-schema-shaped items (state/question/labels) from an invented
widget/gadget word list. No OpenDecisions rows, no external data, no real
text: every string is synthetic. Deterministic given (count, seed), so
double-build tests can regenerate byte-identical fixtures.

Item shapes mirror what evals/od-adapter/format.py options() consumes:
  choice: criteria dict {option_id: description}
  noul:   criteria dict with "true"/"false" keys, labels ["no", "yes"]
  score:  criteria list of level descriptions, labels str(i)
"""

from __future__ import annotations

import random

WORDS = [
    "the", "a", "quiet", "workshop", "hums", "clicks", "softly", "widget",
    "gadget", "sprocket", "whirrs", "warm", "cold", "bright", "dim", "fast",
    "slow", "green", "blue", "round", "square", "heavy", "light", "old",
    "new", "broken", "fixed", "noisy", "silent", "option", "choose", "pick",
    "rate", "best", "worst", "good", "bad", "true", "false", "yes", "no",
]

# Synthetic OOV words for the incumbent word-level vocab (absent from the
# fixture vocab on purpose) and arbitrary-Unicode strings for byte-fallback
# coverage under the NL1 mock tokenizer.
OOV_WORDS = ["zqxjkv", "blorptastic", "unwidget", "quixotic", "snarfblatt"]
UNICODE_STRS = [
    "café", "naïve", "日本語", "🚀", "έλληνικά", "ḧello", "①②③", "µω",
    "Ünïcödé", "日本語のテキスト", "🎉🎊", "é", "ß", "œuf",
]

INSTRUCTIONS = [
    "Pick the best gadget.",
    "Choose the quietest widget.",
    "Rate the sprocket quality.",
    "Select the option that hums.",
    "Which gadget clicks fastest?",
]


def _description(rng: random.Random, words: list[str]) -> str:
    n = rng.randint(2, 5)
    return " ".join(rng.choice(words) for _ in range(n))


def make_items(count: int, seed: int, *, include_unicode: bool = True,
               include_oov: bool = True) -> list[dict]:
    """Deterministic synthetic items; K cycles 2..8 across choice/score rows."""
    rng = random.Random(seed)
    words = list(WORDS)
    if include_oov:
        words = words + OOV_WORDS
    items = []
    for i in range(count):
        kind = i % 3
        if kind == 2:
            qtype = "noul"
        else:
            qtype = "choice" if kind == 0 else "score"
        state_words = [_description(rng, words) for _ in range(rng.randint(1, 3))]
        if include_unicode and i % 4 == 1:
            state_words.append(rng.choice(UNICODE_STRS))
        state = " ".join(state_words) if i % 2 else {
            "scene": state_words[0], "count": rng.randint(1, 9),
            "tag": rng.choice(UNICODE_STRS) if include_unicode and i % 5 == 2
                   else rng.choice(words),
        }
        instructions = rng.choice(INSTRUCTIONS)
        if qtype == "noul":
            criteria = {
                "true": _description(rng, words),
                "false": _description(rng, words),
            }
            labels = ["no", "yes"]
        elif qtype == "choice":
            k = 2 + (i % 7)  # K cycles 2..8
            ids = [chr(ord("a") + j) for j in range(k)]
            criteria = {oid: _description(rng, words) for oid in ids}
            if include_unicode and i % 6 == 3:
                criteria[ids[-1]] = rng.choice(UNICODE_STRS) + " " + criteria[ids[-1]]
            labels = ids
        else:
            k = 2 + (i % 7)
            criteria = [_description(rng, words) for _ in range(k)]
            labels = [str(j) for j in range(k)]
        items.append({
            "id": f"syn-{seed}-{i}",
            "state": state,
            "question": {
                "type": qtype,
                "instructions": instructions,
                "criteria": criteria,
            },
            "labels": labels,
        })
    return items


def write_items_jsonl(items: list[dict], path) -> None:
    import json
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
