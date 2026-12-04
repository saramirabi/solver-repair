"""Step 5B Task 2C-5 — shared, read-only helpers (injection-annotation-centric audit).

Reuses (imports, never modifies) Task 2C-4A `lib4a`, Task 2C-4 `lib4`, Task 2C-3 `common`/`build_audit`, Task 2C-2
`mapping_lib` and the Step 4 converter with approved overrides.

ACCESS RULE (enforced in code): answer text and dialogue content are read ONLY for conversations whose problem is in
the DEVELOPMENT or PILOT_DEVELOPMENT partition of the frozen Task 2C-3 problem-level rule. For every other
conversation (EVALUATION, UNALIGNED, or no partition) only already-recorded metadata is used (ids, partition, injection
tag label and target turn id as recorded by Task 2C-3, signals) plus content HASHES computed without inspection.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
sys.path.insert(0, str(IJCAI / "internal" / "step5b_task2c4a"))
import lib4a  # noqa: E402

lib4, ML, CM, BA = lib4a.lib4, lib4a.ML, lib4a.CM, lib4a.BA
DecisionError = lib4a.DecisionError
SEED5 = "step5b-task2c5-v1"
T2C3 = lib4.T2C3
AUTHORIZED = {"DEVELOPMENT", "PILOT_DEVELOPMENT"}
META_FIELDS = ("turn_id", "dialogue_key", "source", "partition", "discovery_signals", "cluster_problem",
               "cluster_conversation", "message_index", "client_turn_index", "alignment_tier", "is_pilot_problem",
               "gold_record", "split_of_dialogue", "dialogue_file", "model_type", "gold_historical_solve_status")

PATHS = {
    "inventory": T2C3 / "error_candidate_inventory.jsonl",
    "corpus": T2C3 / "full_corpus_inventory.json",
    "plan": T2C3 / "sampling_plan.json",
    "adj_2c4": IJCAI / "internal/step5b_task2c4/development_answer_adjudications.jsonl",
    "ra_2c4a": IJCAI / "internal/step5b_task2c4a/contextual_readjudications.jsonl",
    "adj_2c2": IJCAI / "internal/step5b_task2c2/answer_parameter_mappings.jsonl",
    "decisions": HERE / "injected_target_decisions.json",
}

PROVENANCE = ("PROVISIONAL_AI_ANALYST_ADJUDICATION (Claude): made by reading the DEVELOPMENT dialogue prefix up to "
              "and including the injected answer, the official statement and the Gold IR; claims re-verified "
              "mechanically. The injection tag only identified WHICH answer to examine. Not human verification.")
CATEGORIES = ["VERIFIED_MATHEMATICAL_ERROR", "VERIFIED_NONMATHEMATICAL_ERROR", "PARTIALLY_INCORRECT",
              "INJECTION_NOT_REALIZED", "UNDETERMINED"]
ELIGIBILITY = ["ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL",
               "NOT_ELIGIBLE_AMBIGUOUS", "NOT_ELIGIBLE_UNMAPPABLE", "NOT_ELIGIBLE_STRUCTURAL",
               "NOT_ELIGIBLE_CONTRADICTORY", "NOT_ELIGIBLE_NO_VALUE", "NOT_ELIGIBLE_NO_MATH_ERROR"]
NONMATH_TYPES = ["NON_RESPONSIVE", "TRUNCATED", "EXCESS_IRRELEVANT_INFORMATION", "OFF_MODEL_FALSE_ASSERTION",
                 "SELF_CONTRADICTION", "STRUCTURAL_MISSTATEMENT", "CONFUSED_STATEMENT", "OTHER"]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def hk(*p) -> str:
    return hashlib.sha256("|".join([SEED5, *map(str, p)]).encode()).hexdigest()


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def frozen_partition(split, hash_id, is_pilot):
    """The frozen Task 2C-3 problem-level rule, re-applied verbatim (no new partition logic)."""
    if is_pilot:
        return "PILOT_DEVELOPMENT"
    if hash_id is None:
        return "UNALIGNED"
    u = int(CM.hkey("partition", split, hash_id)[:8], 16) / 0xFFFFFFFF
    return "DEVELOPMENT" if u < 0.25 else "EVALUATION"


def load_candidates_metadata():
    """2C-3 candidate records reduced to metadata. Answer text is retained only as a SHA-256 for non-authorized
    partitions; for authorized partitions the text is kept for later extraction."""
    out = {}
    for l in PATHS["inventory"].read_text().splitlines():
        c = json.loads(l)
        m = {k: c[k] for k in META_FIELDS}
        ap = c["annotation_provenance"]
        m["injection_tag"] = ap["injection_tag"]
        m["injection_tag_raw"] = ap["injection_tag_raw"]
        m["validator_verdict_supplementary"] = ap["validator_verdict"]
        m["answer_sha256"] = sha(c["user_answer"])
        m["authorized"] = c["partition"] in AUTHORIZED
        m["_answer"] = c["user_answer"] if m["authorized"] else None
        m["_question"] = c["agent_question"] if m["authorized"] else None
        out[c["turn_id"]] = m
    return out


ELIGIBILITY.append("NOT_ELIGIBLE_GOLD_IR_UNAVAILABLE")
NONMATH_TYPES.append("ARITHMETIC_ERROR_NON_MODEL")
PARAM_KINDS = ("value", "number_word", "number_phrase", "sense")
WORD_VALUES = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "hundred": 100,
               "one-hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12,
               "quadrillion": 10**15, "googol": 10**100}


def target_context(t, gold, overrides):
    h, rec = gold[(t["nl4opt_split"], t["nl4opt_line"])]
    ctx = CM.record_context(t["nl4opt_split"], t["nl4opt_line"], h, rec, overrides)
    if ctx.get("status") != "ok":
        return None
    ctx["rec"] = rec
    return ctx


def evaluate_number_phrase(claim, answer, c):
    """Exact value of a verbal number phrase (product of lexicon words), e.g. 'a million trillion' = 1e18."""
    from fractions import Fraction
    import re
    body = lib4.answer_body(answer)
    if claim["stated_raw"] not in body:
        raise DecisionError(f"stated_raw {claim['stated_raw']!r} not verbatim in answer body")
    v = Fraction(1)
    for w in claim["words"]:
        if w not in WORD_VALUES or not re.search(r"\b" + re.escape(w) + r"\b", claim["stated_raw"], re.I):
            raise DecisionError(f"word {w!r} not in lexicon or not in stated_raw")
        v *= WORD_VALUES[w]
    if claim.get("negative"):
        if not re.search(r"\bnegative\b", claim["stated_raw"], re.I):
            raise DecisionError("negative flag without the word 'negative'")
        v = -v
    start = body.index(claim["stated_raw"])
    hedged = bool(ML.HEDGE_NEAR.search(body[max(0, start - 25):start]))
    shell = {**claim, "kind": "nonnumeric", "stated_raw": claim["stated_raw"]}
    out = lib4.evaluate_claim(shell, answer, c)          # occurrence/group bookkeeping and span check
    out.update(kind="number_phrase", words=claim["words"], stated_value_normalised=str(v), stated_hedged=hedged,
               representable=True, gold_values=[o["value"] for o in out["occurrences"]],
               normalisation_trace=[f"product of lexicon words {claim['words']}" + (" with verbal negative" if claim.get("negative") else "")])
    out["consistent_with_gold"] = all(v == ML.frac(o["value"]) for o in out["occurrences"])
    out["_value"] = v
    return out
