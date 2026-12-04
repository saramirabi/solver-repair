"""Step 5B Task 2C-4 — shared, read-only helpers.

Reuses (imports, never modifies) the Task 2C-3 helpers (`common`), which in turn reuse the Task 2C-2 Gold-IR
occurrence index / quantity extractor and the Step 4 converter with the approved Task 6 domain overrides.

Everything here is deterministic. No LLM, trained classifier, solver or consequence computation is used.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
T2C3 = IJCAI / "internal" / "step5b_task2c3"
sys.path.insert(0, str(T2C3))

import common as CM  # noqa: E402  (Task 2C-3; adds Task 2C-2 mapping_lib and Step 4 src to sys.path)
from domain_overrides import load_overrides  # noqa: E402

ML = CM.ML
C1 = CM.C1
SEED4 = "step5b-task2c4-v1"

PATHS = dict(CM.PATHS)
PATHS.update({
    "t2c3": T2C3,
    "inventory": T2C3 / "error_candidate_inventory.jsonl",
    "sampling_plan": T2C3 / "sampling_plan.json",
    "t2c3_review_cases": T2C3 / "human_review_cases.json",
    "t2c3_validation": T2C3 / "validation_results.json",
    "decisions": HERE / "analyst_decisions.json",
})

ANALYST_PROVENANCE = ("PROVISIONAL_AI_ANALYST_JUDGMENT: produced by an AI coding assistant (Claude) reading the dialogue "
                      "text, the official problem statement and the Gold IR, then re-verified mechanically against the "
                      "Gold-IR occurrence index. Not independent human verification, not expert annotation; no "
                      "inter-annotator agreement exists.")

MAPPING = ["MAPPED_UNAMBIGUOUS", "MAPPED_MULTIPLE_PARAMETERS", "AMBIGUOUS_MAPPING", "UNMAPPABLE_ANSWER",
           "INSUFFICIENT_CONTEXT"]
CORRECTNESS = ["VERIFIED_CORRECT", "VERIFIED_INCORRECT", "PARTIALLY_INCORRECT", "UNDETERMINED"]
ELIGIBILITY = ["ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL",
               "NOT_ELIGIBLE_AMBIGUOUS", "NOT_ELIGIBLE_UNMAPPABLE", "NOT_ELIGIBLE_CORRECT", "NOT_ELIGIBLE_OTHER"]
JOINT = ["ELIGIBLE_ANSWER_LEVEL", "NOT_ELIGIBLE"]
CONTENT_TYPES = ["MODEL_CLAIMS", "OFF_MODEL_ASSERTION", "NO_PARAMETER_CLAIM", "NO_CONTENT"]
# Defaults applied when a decision does not state a label explicitly (documented in adjudication_guidelines.md).
PROFILE_DEFAULTS = {
    "OFF_MODEL_ASSERTION": ("UNMAPPABLE_ANSWER", "UNDETERMINED", "NOT_ELIGIBLE_UNMAPPABLE"),
    "NO_PARAMETER_CLAIM": ("UNMAPPABLE_ANSWER", "UNDETERMINED", "NOT_ELIGIBLE_OTHER"),
    "NO_CONTENT": ("INSUFFICIENT_CONTEXT", "UNDETERMINED", "NOT_ELIGIBLE_OTHER"),
}
ELIGIBLE_SET = {"ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE"}

# Number words with an exact value (only used when the word appears verbatim in the answer).
NUMBER_WORDS = {"million": Fraction(10**6), "billion": Fraction(10**9), "trillion": Fraction(10**12),
                "quadrillion": Fraction(10**15)}
UNREPRESENTABLE_WORDS = {"googolplex": "10^(10^100): finite but not representable as an IEEE-754 double"}
EXTREME_FACTOR = 1000   # A1-5 EXTREME_MAGNITUDE default (Task 2C-3); not tuned here


class DecisionError(Exception):
    pass


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def hkey4(*parts) -> str:
    return hashlib.sha256("|".join([SEED4, *map(str, parts)]).encode()).hexdigest()


def load_inventory():
    return {json.loads(l)["turn_id"]: json.loads(l) for l in PATHS["inventory"].read_text().splitlines() if l.strip()}


def load_plan():
    return json.loads(PATHS["sampling_plan"].read_text())


def gold_ir_hash(rec) -> str:
    return sha256_text(json.dumps(rec, sort_keys=True, ensure_ascii=False))


def contexts(cands, ids):
    """Gold-IR occurrence context per selected candidate (record-level cache)."""
    gold = CM.load_gold_all()
    overrides = load_overrides(PATHS["overrides"])
    cache, out = {}, {}
    for tid in ids:
        g = cands[tid]["gold_record"]
        key = (g["split"], g["line"])
        if key not in cache:
            h, rec = gold[key]
            if h != g["hash_id"]:
                raise DecisionError(f"{tid}: gold hash mismatch {h} != {g['hash_id']}")
            ctx = CM.record_context(key[0], key[1], h, rec, overrides)
            ctx["rec"] = rec
            ctx["hash_id"] = h
            cache[key] = ctx
        out[tid] = cache[key]
    return out


def answer_body(answer: str) -> str:
    """Answer text with a trailing parenthesised injection tag removed (as the Task 2C-2 extractor does)."""
    return re.sub(r"\(([^()]*)\)\s*$", "", answer).rstrip()


def _occ_record(o, c):
    return {"occ_id": o.occ_id, "path": o.path, "kind": o.kind, "raw": o.raw, "value": o.value, "var": o.var,
            "const_index": o.const_index, "operator": o.operator, "param_group": o.param_group,
            "unit_evidence": c["units"].get(o.occ_id)}


def _fmt(v):
    return None if v is None else str(v)


def evaluate_claim(claim, answer, c):
    """Mechanically re-verify one analyst claim against the answer text and the Gold-IR occurrence index.

    Raises DecisionError when the claim cites an unknown occurrence, a span that is not verbatim in the answer, or a
    normalisation without its required textual evidence."""
    occ = {o.occ_id: o for o in c["occ"]}
    out = dict(claim)
    missing = [oid for oid in claim.get("occ_ids", []) if oid not in occ]
    if missing:
        raise DecisionError(f"unknown occurrence(s) {missing}")
    out["occurrences"] = [_occ_record(occ[oid], c) for oid in claim.get("occ_ids", [])]
    excl = (claim.get("group_override") or {}).get("exclude", [])
    for oid in excl:
        if oid not in occ:
            raise DecisionError(f"group_override excludes unknown occurrence {oid}")
    groups = {occ[oid].param_group for oid in claim.get("occ_ids", [])}
    all_in_groups = sorted(o.occ_id for o in c["occ"] if o.param_group in groups)
    out["all_occurrences_of_parameter_group_rule"] = all_in_groups
    out["all_occurrences_after_override"] = sorted(set(all_in_groups) - set(excl))
    out["cites_all_occurrences"] = sorted(claim.get("occ_ids", [])) == out["all_occurrences_after_override"]
    out["group_rule_overridden"] = bool(excl)
    out["repeated_parameter"] = len(out["all_occurrences_after_override"]) > len(claim.get("occ_ids", []) or [1])
    kind = claim["kind"]
    body = answer_body(answer)
    if kind in ("value", "number_word", "internal_arithmetic", "ordinal", "nonnumeric", "sense"):
        raw = claim.get("stated_raw")
        if raw and raw not in body:
            raise DecisionError(f"stated_raw {raw!r} not verbatim in answer body")
        if raw:
            out["verbatim_span"] = [body.index(raw), body.index(raw) + len(raw)]
    if kind == "value":
        qs = [q for q in ML.extract_quantities(answer) if q.raw == claim["stated_raw"]]
        if not qs:
            raise DecisionError(f"stated_raw {claim['stated_raw']!r} not among extracted quantities")
        q = qs[0]
        v = q.value
        trace = []
        for step in claim["normalisation"]:
            if step == "identity":
                if q.percent and "percent->fraction" not in claim["normalisation"]:
                    raise DecisionError("percent quantity requires percent->fraction")
                trace.append("identity")
            elif step == "percent->fraction":
                if not q.percent:
                    raise DecisionError("percent->fraction on a non-percent quantity")
                v = v / 100
                trace.append("N% -> N/100 (Step 4 converter parses IR 'N%' as N/100)")
            elif step == "absolute->millions":
                ev = [c["units"].get(oid) for oid in claim["occ_ids"]]
                if not all(ev):
                    raise DecisionError("absolute->millions without IR unit evidence for every occurrence")
                v = v / 10**6
                trace.append(f"absolute / 1e6; evidence {[e['evidence'] for e in ev]}")
            elif step == "list_dash_not_sign":
                if not (q.raw.startswith("- ") and re.search(r"[A-Za-z]\s$", body[:q.span[0]])):
                    raise DecisionError(f"list_dash_not_sign without 'Name - N' list evidence for {q.raw!r}")
                v = -v
                trace.append("leading '- ' is a list separator after an item name, not a minus sign")
            elif step == "verbal_negative":
                lo = max(0, q.span[0] - 20)
                if not re.search(r"\bnegative\s*(a\s+)?$", body[lo:q.span[0]].replace("*", ""), re.I):
                    raise DecisionError("verbal_negative without the word 'negative' immediately before the quantity")
                v = -v
                trace.append("the word 'negative' immediately precedes the quantity")
            else:
                raise DecisionError(f"unknown normalisation step {step}")
        out.update(stated_value_as_extracted=_fmt(q.value), stated_value_normalised=_fmt(v),
                   normalisation_trace=trace, stated_hedged=q.hedged,
                   gold_values=[o["value"] for o in out["occurrences"]], representable=True)
        out["consistent_with_gold"] = all(v == ML.frac(o["value"]) for o in out["occurrences"])
        out["_value"] = v
    elif kind == "number_word":
        word = claim["word"]
        if not re.search(r"\b" + re.escape(word) + r"\b", claim["stated_raw"], re.I):
            raise DecisionError(f"number word {word!r} not inside stated_raw")
        lo = max(0, body.index(claim["stated_raw"]) - 25)
        hedged = bool(ML.HEDGE_NEAR.search(body[lo:body.index(claim["stated_raw"])]))
        if word in UNREPRESENTABLE_WORDS:
            out.update(stated_value_normalised=UNREPRESENTABLE_WORDS[word], representable=False)
            out["consistent_with_gold"] = False   # a googolplex differs from every finite Gold-IR number
            out["_value"] = None
        else:
            v = NUMBER_WORDS[word]
            if claim.get("negative"):
                lo2 = max(0, body.index(claim["stated_raw"]) - 20)
                if not re.search(r"\bnegative\b", body[lo2:body.index(claim["stated_raw"]) + len(claim["stated_raw"])], re.I):
                    raise DecisionError("negative number word without the word 'negative'")
                v = -v
            out.update(stated_value_normalised=_fmt(v), representable=True)
            out["consistent_with_gold"] = all(v == ML.frac(o["value"]) for o in out["occurrences"])
            out["_value"] = v
        out["stated_hedged"] = hedged
        out["gold_values"] = [o["value"] for o in out["occurrences"]]
        out["normalisation_trace"] = [f"number word '{word}' (exact lexicon value)"]
    elif kind == "sense":
        auto = ML.stated_sense(answer)
        out["deterministic_sense_extraction"] = auto
        if auto != claim["stated_sense"]:
            raise DecisionError(f"stated_sense {claim['stated_sense']} != deterministic extraction {auto}")
        out["gold_value"] = c["gold_sense"]
        out["consistent_with_gold"] = claim["stated_sense"] == c["gold_sense"]
        out["representable"] = True
    elif kind == "ordinal":
        vals = {oid: ML.frac(occ[oid].value) for oid in claim["occ_ids"]}
        ok_max = vals[claim["stated_max"]] == max(vals.values()) and list(vals.values()).count(max(vals.values())) == 1
        ok_min = vals[claim["stated_min"]] == min(vals.values()) and list(vals.values()).count(min(vals.values())) == 1
        out["gold_values"] = {k: str(v) for k, v in vals.items()}
        out["consistent_with_gold"] = ok_max and ok_min
        out["representable"] = True
    elif kind == "internal_arithmetic":
        qs = {q.raw: q.value for q in ML.extract_quantities(answer)}
        for r in claim["operands_raw"] + [claim["stated_raw"]]:
            if r not in qs:
                raise DecisionError(f"arithmetic operand {r!r} not among extracted quantities")
        total = sum(qs[r] for r in claim["operands_raw"])
        out.update(computed=_fmt(total), stated_total=_fmt(qs[claim["stated_raw"]]))
        out["internally_contradictory"] = total != qs[claim["stated_raw"]]
        out["consistent_with_gold"] = None   # not a Gold-IR comparison
        out["representable"] = None
    elif kind == "nonnumeric":
        out["consistent_with_gold"] = None   # no numeric value can be compared mechanically
        out["representable"] = False
    else:
        raise DecisionError(f"unknown claim kind {kind}")
    return out


def plausibility_flags(claim_eval, c):
    flags = []
    v = claim_eval.get("_value")
    if v is None:
        if claim_eval.get("representable") is False and claim_eval["kind"] == "number_word":
            flags.append("UNREPRESENTABLE_VALUE")
        return flags
    golds = [ML.frac(o["value"]) for o in claim_eval["occurrences"] if o["value"] is not None]
    if v < 0 and all(g >= 0 for g in golds):
        flags.append("NEGATIVE_FOR_NONNEGATIVE")
    if abs(v) > EXTREME_FACTOR * Fraction(c["max_abs_gold"]).limit_denominator(10**9):
        flags.append("EXTREME_MAGNITUDE")
    return flags


def correctness_check(label, claims, has_non_model_content):
    """The analyst correctness label must agree with the mechanical comparison (documented rule)."""
    comp = [cl["consistent_with_gold"] for cl in claims if cl["consistent_with_gold"] is not None]
    if label == "VERIFIED_CORRECT":
        return bool(comp) and all(comp) and not has_non_model_content
    if label == "VERIFIED_INCORRECT":
        return bool(comp) and not any(comp)
    if label == "PARTIALLY_INCORRECT":
        return any(comp) and not all(comp)
    return label == "UNDETERMINED"


TAG_WORDS = re.compile(r"inconsistent|exaggerat|confusion|non-?sequitur|incomplete|too much information|misinterpret|"
                       r"illogical|wrong number", re.I)


def review_text(answer: str) -> str:
    """Answer text shown to blind reviewers: a trailing parenthesised generator tag (with stray ')' or final
    punctuation) is removed so reviewers do not see generator intent labels. The dialogue text is otherwise verbatim."""
    m = re.search(r"\s*\(([^()]*)\)\)?\s*[.!]?\s*$", answer)
    if m and TAG_WORDS.search(m.group(1)):
        return answer[:m.start()].rstrip()
    return answer.rstrip()
