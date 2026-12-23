#!/usr/bin/env python3
"""External source adapters: route permissive-license source rows into the
DecisionBank row schema consumed by realnl_training_producer.

Design rules (fail-closed, aggregate-only downstream):
- Verbatim field routing: adapters never rewrite source text; they only
  choose which source field fills which schema slot. Every transformation
  (canonicalization, "id: " prefixing) happens inside the reviewed
  decisionbank_pipeline.convert_row behind the strict validator.
- Skip, never coerce: a source row that cannot be routed honestly is
  skipped with a counted reason; adapters never fabricate options, labels,
  or targets.
- License evidence is recorded per source with claim, primary-source
  evidence, access date, and verification status. Sources whose license
  cannot be verified from a primary source are FLAGGED, never silently
  treated as cleared.
- Mappings follow docs/data/real-world-landscape.md (data research lead,
  2026-12-21): Civil Comments = 7 separate K=2 attribute tasks with
  annotator-fraction soft targets; GoEmotions = 28 separate K=2 label
  tasks; HellaSwag = K=4 choice; SIQA = K=3 choice; Arena-55K = K=2
  preference choice with tie handling; CommonsenseQA = native K=5 choice.

No raw data is emitted by this module; it only transforms in memory.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


db = _load("ext_adapters_db", HERE / "decisionbank_pipeline.py")
measure = db.measure

ACCESSED_UTC = "2026-12-22"

# GoEmotions label names, pinned from the primary dataset card
# (google-research-datasets/go_emotions README.md class_label names,
# accessed 2026-12-22). Index = label id.
GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

CIVIL_COMMENTS_ATTRIBUTES = [
    "toxicity", "severe_toxicity", "obscene", "threat", "insult",
    "identity_attack", "sexual_explicit",
]

# BANKING77 intent names, pinned verbatim from the primary dataset card
# (PolyAI/banking77 README.md class_label names, accessed 2026-12-22).
# Index = intent id; two names carry non-lowercase characters verbatim.
BANKING77_INTENTS = [
    "activate_my_card", "age_limit", "apple_pay_or_google_pay", "atm_support",
    "automatic_top_up", "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit", "beneficiary_not_allowed",
    "cancel_transfer", "card_about_to_expire", "card_acceptance", "card_arrival",
    "card_delivery_estimate", "card_linking", "card_not_working",
    "card_payment_fee_charged", "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate", "card_swallowed", "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised", "change_pin", "compromised_card",
    "contactless_not_working", "country_support", "declined_card_payment",
    "declined_cash_withdrawal", "declined_transfer",
    "direct_debit_payment_not_recognised", "disposable_card_limits",
    "edit_personal_details", "exchange_charge", "exchange_rate", "exchange_via_app",
    "extra_charge_on_statement", "failed_transfer", "fiat_currency_support",
    "get_disposable_virtual_card", "get_physical_card", "getting_spare_card",
    "getting_virtual_card", "lost_or_stolen_card", "lost_or_stolen_phone",
    "order_physical_card", "passcode_forgotten", "pending_card_payment",
    "pending_cash_withdrawal", "pending_top_up", "pending_transfer", "pin_blocked",
    "receiving_money", "Refund_not_showing_up", "request_refund",
    "reverted_card_payment?", "supported_cards_and_currencies", "terminate_account",
    "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
    "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted",
    "topping_up_by_card", "transaction_charged_twice", "transfer_fee_charged",
    "transfer_into_account", "transfer_not_received_by_recipient", "transfer_timing",
    "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds",
    "verify_top_up", "virtual_card_not_working", "visa_or_mastercard",
    "why_verify_identity", "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]

# License evidence registry. status values:
#   verified-primary   — license statement read from the primary source
#                        (dataset card frontmatter / official page) on
#                        ACCESSED_UTC.
#   flagged            — claim exists but primary evidence is missing,
#                        dead, or contradictory; lead ruling required
#                        before any consumption beyond path testing.
LICENSE_EVIDENCE = {
    "civil_comments": {
        "claimed_license": "cc0-1.0",
        "spdx": "CC0-1.0",
        "status": "verified-primary",
        "evidence": [
            "huggingface.co/datasets/google/civil_comments README.md frontmatter "
            "'license: cc0-1.0' (accessed %s)" % ACCESSED_UTC,
            "docs/data/real-world-landscape.md (data research lead, 2026-12-21): "
            "'Civil Comments = CC0 ... verified on the HF card'",
        ],
        "source_url": "https://huggingface.co/datasets/google/civil_comments",
    },
    "goemotions": {
        "claimed_license": "apache-2.0",
        "spdx": "Apache-2.0",
        "status": "verified-primary",
        "evidence": [
            "huggingface.co/datasets/google-research-datasets/go_emotions "
            "README.md frontmatter 'license: apache-2.0' (accessed %s)" % ACCESSED_UTC,
            "docs/data/real-world-landscape.md (2026-12-21): 'GoEmotions = "
            "Apache-2.0 ... verified'",
        ],
        "source_url": "https://huggingface.co/datasets/google-research-datasets/go_emotions",
    },
    "arena55k": {
        "claimed_license": "apache-2.0",
        "spdx": "Apache-2.0",
        "status": "verified-primary",
        "evidence": [
            "huggingface.co/datasets/lmarena-ai/arena-human-preference-55k "
            "README.md frontmatter 'license: apache-2.0' (accessed %s)" % ACCESSED_UTC,
            "docs/data/real-world-landscape.md (2026-12-21): 'Arena-55K = "
            "Apache-2.0, 57,477 battles — verified'",
        ],
        "source_url": "https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k",
    },
    "siqa": {
        "claimed_license": "cc-by-4.0",
        "spdx": "CC-BY-4.0",
        "status": "verified-primary",
        "evidence": [
            "huggingface.co/datasets/allenai/social_i_qa README.md 'CC-BY-4.0' "
            "(accessed %s)" % ACCESSED_UTC,
            "docs/data/real-world-landscape.md (2026-12-21): 'SIQA ... CC BY 4.0 "
            "verified'",
            "data URL pinned from allenai/social_i_qa loading script: "
            "storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip",
        ],
        "source_url": "https://huggingface.co/datasets/allenai/social_i_qa",
    },
    "banking77": {
        "claimed_license": "cc-by-4.0",
        "spdx": "CC-BY-4.0",
        "status": "verified-primary",
        "evidence": [
            "huggingface.co/datasets/PolyAI/banking77 README.md frontmatter "
            "'license: cc-by-4.0' (accessed %s)" % ACCESSED_UTC,
            "docs/data/real-world-landscape.md (2026-12-21): 'BANKING77 = "
            "CC BY 4.0, 13,083 queries / 77 intents — verified'",
        ],
        "source_url": "https://huggingface.co/datasets/PolyAI/banking77",
    },
    "commonsense_qa": {
        "claimed_license": "mit",
        "spdx": "MIT",
        "status": "verified-primary",
        "revision": "94630fe30dad47192a8546eb75f094926d47e155",
        "evidence": [
            "huggingface.co/datasets/tau/commonsense_qa API cardData.license=[mit] "
            "at revision 94630fe30dad47192a8546eb75f094926d47e155 "
            "(accessed %s)" % ACCESSED_UTC,
            "README.md at the pinned revision states 'The dataset is licensed "
            "under the MIT License'; SHA-256 "
            "172917e887dcc013fe0f0bd6aa8c810aea1e2be67d3bc7ff63e9b9d92075cc34",
        ],
        "source_url": "https://huggingface.co/datasets/tau/commonsense_qa",
    },
    "hellaswag": {
        "claimed_license": "mit",
        "spdx": "MIT",
        "status": "flagged",
        "flag_reason": (
            "MIT is claimed on the Rowan/hellaswag card citing "
            "github.com/rowanz/hellaswag/blob/master/LICENSE, but that file "
            "returns 404 today (also 404 on main); a Wayback Machine snapshot "
            "of the LICENSE URL dated 2025-08-28 shows MIT License text. The "
            "landscape doc (2026-12-21) records 'MIT verified', but independent "
            "re-verification on %s could not reach a live primary license "
            "statement. Lead ruling required before any consumption beyond "
            "aggregate path testing." % ACCESSED_UTC),
        "evidence": [
            "huggingface.co/datasets/Rowan/hellaswag README.md line citing 'MIT "
            "https://github.com/rowanz/hellaswag/blob/master/LICENSE' (accessed %s)"
            % ACCESSED_UTC,
            "raw.githubusercontent.com/rowanz/hellaswag/master/LICENSE -> 404 "
            "(accessed %s)" % ACCESSED_UTC,
            "web.archive.org snapshot 2025-08-28 of the LICENSE URL shows 'MIT "
            "License' text (accessed %s)" % ACCESSED_UTC,
            "docs/data/real-world-landscape.md (2026-12-21): 'HellaSwag ... MIT "
            "verified' (not reproducible today)",
        ],
        "source_url": "https://huggingface.co/datasets/Rowan/hellaswag",
    },
}

YES_NO_OPTIONS = [
    {"id": "yes", "description": "present"},
    {"id": "no", "description": "absent"},
]


def _one_hot(k, index):
    return [1.0 if j == index else 0.0 for j in range(k)]


def _base_row(*, state, state_is_json, question, options, targets, label,
              group_id, source, target_origin):
    return {
        "state": state,
        "state_is_json": state_is_json,
        "question": question,
        "qtype": "choice",
        "options": options,
        "target_distribution": targets,
        "label": label,
        "group_id": group_id,
        "source_license": LICENSE_EVIDENCE[source]["claimed_license"],
        "source_dataset": source,
        "target_origin": target_origin,
    }


# ---------------------------------------------------------------------------
# HellaSwag (K=4 choice; license FLAGGED — see LICENSE_EVIDENCE)
# ---------------------------------------------------------------------------
def adapt_hellaswag(row):
    """Route one HellaSwag row. Returns (adapted_row, None) or (None, reason)."""
    ctx = row.get("ctx")
    endings = row.get("endings")
    label_raw = row.get("label")
    if not isinstance(ctx, str) or not ctx:
        return None, "missing_ctx"
    if not isinstance(endings, list) or len(endings) != 4:
        return None, "endings_not_4"
    if any(not isinstance(e, str) or not e for e in endings):
        return None, "empty_ending"
    try:
        label = int(label_raw)
    except (TypeError, ValueError):
        return None, "bad_label"
    if not 0 <= label < 4:
        return None, "label_out_of_range"
    activity = row.get("activity_label")
    activity = activity if isinstance(activity, str) and activity else "unknown"
    ind = row.get("ind")
    split = row.get("split")
    group_id = "hellaswag:%s:%s" % (split if isinstance(split, str) else "?", ind)
    adapted = _base_row(
        state=ctx,
        state_is_json=False,
        question="Activity: %s. Which continuation is most plausible?" % activity,
        options=[{"id": "ABCD"[k], "description": endings[k]} for k in range(4)],
        targets=_one_hot(4, label),
        label=label,
        group_id=group_id,
        source="hellaswag",
        target_origin="hard_label",
    )
    return adapted, None


# ---------------------------------------------------------------------------
# SIQA (K=3 choice)
# ---------------------------------------------------------------------------
def adapt_siqa(row):
    """Route one SocialIQA row. Returns (adapted_row, None) or (None, reason)."""
    context = row.get("context")
    question = row.get("question")
    answers = [row.get("answerA"), row.get("answerB"), row.get("answerC")]
    label_raw = row.get("label")
    if not isinstance(context, str) or not context:
        return None, "missing_context"
    if not isinstance(question, str) or not question:
        return None, "missing_question"
    if any(not isinstance(a, str) or not a for a in answers):
        return None, "bad_answers"
    try:
        label = int(label_raw) - 1
    except (TypeError, ValueError):
        return None, "bad_label"
    if not 0 <= label < 3:
        return None, "label_out_of_range"
    adapted = _base_row(
        state=context,
        state_is_json=False,
        question=question,
        options=[{"id": "ABC"[k], "description": answers[k]} for k in range(3)],
        targets=_one_hot(3, label),
        label=label,
        group_id=None,  # source exposes no row id; content channels co-assign
        source="siqa",
        target_origin="hard_label",
    )
    return adapted, None


# ---------------------------------------------------------------------------
# Arena-55K (K=2 preference choice; prompt-level group purity)
# ---------------------------------------------------------------------------
def adapt_arena(row):
    """Route one Arena-55K battle. Returns (adapted_row, None) or (None, reason).

    prompt/response_a/response_b are JSON-encoded conversation-turn lists;
    they are routed verbatim (state_is_json=true for the prompt so the
    reviewed converter canonicalizes it). Winner flags are one-hot:
    exactly one of winner_model_a / winner_model_b / winner_tie must be 1.
    Ties map to targets [0.5, 0.5] with label 0 (first-max argmax rule).
    """
    prompt = row.get("prompt")
    response_a = row.get("response_a")
    response_b = row.get("response_b")
    if not isinstance(prompt, str) or not prompt:
        return None, "missing_prompt"
    try:
        json.loads(prompt)
    except ValueError:
        return None, "prompt_not_json"
    if not isinstance(response_a, str) or not response_a:
        return None, "missing_response_a"
    if not isinstance(response_b, str) or not response_b:
        return None, "missing_response_b"
    flags = [row.get("winner_model_a"), row.get("winner_model_b"),
             row.get("winner_tie")]
    if any(f not in (0, 1) for f in flags) or sum(flags) != 1:
        return None, "winner_flags_not_onehot"
    if flags[0] == 1:
        targets, label = [1.0, 0.0], 0
    elif flags[1] == 1:
        targets, label = [0.0, 1.0], 1
    else:
        targets, label = [0.5, 0.5], 0
    battle_id = row.get("id")
    adapted = _base_row(
        state=prompt,
        state_is_json=True,
        question="Which response is better?",
        options=[{"id": "A", "description": response_a},
                 {"id": "B", "description": response_b}],
        targets=targets,
        label=label,
        # Prompt-level group purity (landscape doc: same prompt must not
        # appear in train and val); content hash, never the raw prompt.
        group_id="arena-prompt:%s" % measure.h128(prompt),
        source="arena55k",
        target_origin=("tie_soft" if flags[2] == 1 else "hard_vote"),
    )
    return adapted, None


# ---------------------------------------------------------------------------
# Civil Comments (7 separate K=2 attribute tasks, annotator-fraction targets)
# ---------------------------------------------------------------------------
def adapt_civil_comments(row, variant="primary"):
    """Route one Civil Comments comment into 7 attribute-task rows.

    variant="primary" (landscape-doc framing): state = comment text,
    question = fixed per-attribute question, options = yes/no. NOTE: this
    framing gives every row of one attribute the same template key
    (instructions + option lines), so the frozen disjointness audit
    co-assigns each attribute task into one giant component that exceeds
    the frozen 0.05 component cap; measured in the smoke packs.

    variant="content_in_instructions" (experimental alternative, lead
    ruling required): state = fixed task descriptor, question = comment
    text. Mechanically avoids the template collapse but re-purposes the
    instructions slot as content; semantics NOT approved.

    Returns (list_of_rows, None) or (None, reason). Soft targets:
    target_distribution = [1 - f, f] with f the annotator fraction;
    label = 1 if f > 0.5 else 0 (first-max argmax rule, ties to index 0).
    """
    text = row.get("text")
    if not isinstance(text, str) or not text:
        return None, "missing_text"
    if variant not in ("primary", "content_in_instructions"):
        raise ValueError("unknown variant %r" % variant)
    group_id = "civilcomments:%s" % measure.h128(text)
    rows = []
    for attribute in CIVIL_COMMENTS_ATTRIBUTES:
        fraction = row.get(attribute)
        if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                or not 0.0 <= float(fraction) <= 1.0):
            return None, "bad_fraction:%s" % attribute
        f = float(fraction)
        targets = [1.0 - f, f]
        label = 1 if f > 0.5 else 0
        if variant == "primary":
            state, state_is_json = text, False
            question = "Does this comment contain %s?" % attribute
        else:
            state = "Civil Comments attribute task: %s" % attribute
            state_is_json = False
            question = text
        rows.append(_base_row(
            state=state,
            state_is_json=state_is_json,
            question=question,
            options=[dict(opt) for opt in YES_NO_OPTIONS],
            targets=targets,
            label=label,
            group_id=group_id,
            source="civil_comments",
            target_origin="annotator_fraction",
        ))
    return rows, None


# ---------------------------------------------------------------------------
# GoEmotions (28 separate K=2 label tasks; simplified config = hard targets)
# ---------------------------------------------------------------------------
def adapt_goemotions(row):
    """Route one GoEmotions (simplified config) comment into 28 label-task rows.

    The simplified config exposes aggregated label id lists, so targets are
    hard one-hot ([1,0] absent / [0,1] present). SOFT targets require the
    raw per-rater config (211k rater rows) — flagged as follow-up, not
    silently approximated here. Returns (list_of_rows, None) or (None, reason).
    """
    text = row.get("text")
    labels = row.get("labels")
    comment_id = row.get("id")
    if not isinstance(text, str) or not text:
        return None, "missing_text"
    if not isinstance(labels, list):
        return None, "bad_labels"
    label_ids = set()
    for value in labels:
        if isinstance(value, bool) or not isinstance(value, int) \
                or not 0 <= value < len(GOEMOTIONS_LABELS):
            return None, "label_id_out_of_range"
        label_ids.add(value)
    if not isinstance(comment_id, str) or not comment_id:
        return None, "missing_id"
    group_id = "goemotions:%s" % comment_id
    rows = []
    for idx, emotion in enumerate(GOEMOTIONS_LABELS):
        present = idx in label_ids
        rows.append(_base_row(
            state=text,
            state_is_json=False,
            question="Does this text express %s?" % emotion,
            options=[dict(opt) for opt in YES_NO_OPTIONS],
            targets=[0.0, 1.0] if present else [1.0, 0.0],
            label=1 if present else 0,
            group_id=group_id,
            source="goemotions",
            target_origin="hard_label_simplified_config",
        ))
    return rows, None


# ---------------------------------------------------------------------------
# BANKING77 (K=8 candidate-intent choice; per-row-varying options)
# ---------------------------------------------------------------------------
def _blake_order(key, items):
    """Deterministic ordering of items by blake2b-128 of key:item."""
    return sorted(items, key=lambda it: hashlib.blake2b(
        ("%s:%s" % (key, it)).encode("utf-8"), digest_size=16).hexdigest())


def adapt_banking77(row):
    """Route one BANKING77 row ({text, label=intent id}) into a K=8
    candidate-intent choice row, per the landscape doc's recommended mapping
    (1 true intent + 7 deterministic hash-sampled distractors).

    Sampling is content-stable: distractors and the final option order are
    derived from blake2b orderings keyed by the query content hash, so the
    true intent's position varies per row (no position bias) and identical
    queries always produce identical rows. Options vary per row, so the
    template/optionset co-assignment channels do not collapse (unlike the
    fixed-template K=2 framings). Returns (adapted_row, None) or
    (None, reason).
    """
    text = row.get("text")
    label_raw = row.get("label")
    if not isinstance(text, str) or not text:
        return None, "missing_text"
    if isinstance(label_raw, bool) or not isinstance(label_raw, int) \
            or not 0 <= label_raw < len(BANKING77_INTENTS):
        return None, "label_out_of_range"
    true_id = label_raw
    row_key = measure.h128(text)
    others = [i for i in range(len(BANKING77_INTENTS)) if i != true_id]
    distractors = _blake_order(row_key + ":distractor", others)[:7]
    candidates = _blake_order(row_key + ":order", [true_id] + distractors)
    label = candidates.index(true_id)
    adapted = _base_row(
        state=text,
        state_is_json=False,
        question="Which banking intent does this customer query match?",
        options=[{"id": "ABCDEFGH"[pos],
                  "description": BANKING77_INTENTS[cid]}
                 for pos, cid in enumerate(candidates)],
        targets=_one_hot(8, label),
        label=label,
        group_id="banking77:%s" % row_key,
        source="banking77",
        target_origin="hard_label",
    )
    return adapted, None


# ---------------------------------------------------------------------------
# CommonsenseQA (native K=5 choice; deterministic verbatim field routing)
# ---------------------------------------------------------------------------
def adapt_commonsense_qa(row):
    """Route one CommonsenseQA row without rewriting text or fabricating options.

    state=question_concept, question=question, options=native choices.label/text,
    target=answerKey, group_id=commonsenseqa:<source id>. Invalid rows are
    skipped with a counted reason by the caller; identical input always produces
    identical output. Option ID uniqueness is enforced by the downstream strict
    validator; duplicate descriptions remain verbatim, preserving the
    established validation funnel.
    """
    concept = row.get("question_concept")
    question = row.get("question")
    choices = row.get("choices")
    answer = row.get("answerKey")
    row_id = row.get("id")
    if not isinstance(concept, str) or not concept:
        return None, "missing_question_concept"
    if not isinstance(question, str) or not question:
        return None, "missing_question"
    if not isinstance(choices, dict):
        return None, "bad_choices"
    labels = choices.get("label")
    texts = choices.get("text")
    if (not isinstance(labels, list) or not isinstance(texts, list)
            or len(labels) != len(texts) or not 2 <= len(texts) <= 8):
        return None, "bad_choice_lists"
    if any(not isinstance(value, str) or not value
           for value in labels + texts):
        return None, "bad_choice_values"
    if answer not in labels:
        return None, "bad_answer_key"
    if (not isinstance(row_id, (str, int)) or isinstance(row_id, bool)
            or (isinstance(row_id, str) and not row_id)):
        return None, "missing_id"
    label = labels.index(answer)
    adapted = _base_row(
        state=concept,
        state_is_json=False,
        question=question,
        options=[{"id": option_id, "description": description}
                 for option_id, description in zip(labels, texts)],
        targets=_one_hot(len(texts), label),
        label=label,
        group_id="commonsenseqa:%s" % row_id,
        source="commonsense_qa",
        target_origin="hard_label",
    )
    return adapted, None


ADAPTERS = {
    "hellaswag": adapt_hellaswag,
    "siqa": adapt_siqa,
    "arena55k": adapt_arena,
    "civil_comments": adapt_civil_comments,
    "goemotions": adapt_goemotions,
    "banking77": adapt_banking77,
    "commonsense_qa": adapt_commonsense_qa,
}

# Mapping notes recorded in smoke manifests (aggregate documentation only).
MAPPING_NOTES = {
    "hellaswag": (
        "K=4 choice; state=ctx, question='Activity: <activity_label>. Which "
        "continuation is most plausible?', options=A..D endings verbatim, "
        "one-hot target on source label; group_id=hellaswag:<split>:<ind>. "
        "License FLAGGED (see license evidence)."),
    "siqa": (
        "K=3 choice; state=context, question=source question, options=A/B/C "
        "answers verbatim, one-hot on label-1; group_id=None (no source id; "
        "content channels co-assign)."),
    "arena55k": (
        "K=2 preference choice; state=prompt (JSON turn list, "
        "state_is_json=true), question='Which response is better?', options="
        "A/B responses verbatim; winner one-hot flags -> one-hot targets, "
        "tie -> [0.5,0.5] label 0 (first-max); group_id=prompt content hash "
        "(prompt-level split purity). Long responses are over-T feasibility "
        "exclusions, counted by the producer, never truncated here."),
    "civil_comments": (
        "7 separate K=2 attribute tasks per landscape doc; state=comment "
        "text, question=fixed per-attribute question, options=yes/no "
        "(present/absent); soft targets [1-f, f] from annotator fractions; "
        "label=1 iff f>0.5; group_id=comment content hash (HF card exposes "
        "no comment id — deviation from landscape doc noted). Primary "
        "framing shares one template key per attribute task (fixed "
        "instructions + fixed options) — measured against the frozen 0.05 "
        "component cap in the smoke packs; content_in_instructions variant "
        "is experimental and unapproved."),
    "goemotions": (
        "28 separate K=2 label tasks per landscape doc; state=comment text, "
        "question=fixed per-emotion question, options=yes/no; simplified "
        "config gives HARD one-hot targets (soft per-rater targets need the "
        "raw config — flagged follow-up); group_id=goemotions:<id>. Same "
        "fixed-template structure as civil_comments primary."),
    "commonsense_qa": (
        "Native K=5 choice; state=question_concept and question=question "
        "verbatim, options=native choices.label/text verbatim, one-hot target "
        "on answerKey, group_id=commonsenseqa:<source id>. No option or "
        "framing fabrication; deterministic for identical input. MIT license "
        "evidence and raw-input SHA provenance are pinned in "
        "commonsense_qa_probe.py."),
    "banking77": (
        "K=8 candidate-intent choice per landscape doc section 4D (77 "
        "intents exceed k_max=8): state=query text, question=fixed intent "
        "question, options=A..H = true intent + 7 deterministic "
        "blake2b-sampled distractor intent names (verbatim from card), "
        "order content-hash-shuffled so the true position varies (no "
        "position bias); one-hot target on the true intent; group_id="
        "query content hash. Options vary per row, so template/optionset "
        "co-assignment does not collapse (contrast civil/goemo fixed K=2)."),
}
