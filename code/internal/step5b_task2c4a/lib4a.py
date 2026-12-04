"""Step 5B Task 2C-4A — shared, read-only helpers.

Reuses (imports, never modifies) Task 2C-4 `lib4` (and through it Task 2C-3 `common`, Task 2C-2 `mapping_lib`, the
Step 4 converter with approved overrides) and the Task 2C-3 dialogue loaders.

Deterministic only: exact extraction, verbatim matching and exact rational arithmetic. No LLM, classifier, solver or
consequence computation. Every contextual interpretation lives in `context_audit_decisions.json` and is labelled a
provisional AI-analyst assessment.
"""

from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
T2C4 = IJCAI / "internal" / "step5b_task2c4"
sys.path.insert(0, str(T2C4))
import lib4  # noqa: E402

sys.path.insert(0, str(lib4.T2C3))
import build_audit as BA  # noqa: E402  (Task 2C-3 dialogue loaders; import only)

ML, CM = lib4.ML, lib4.CM
DecisionError = lib4.DecisionError
SEED4A = "step5b-task2c4a-v1"

PATHS = {
    "adjudications": T2C4 / "development_answer_adjudications.jsonl",
    "decisions_2c4": T2C4 / "analyst_decisions.json",
    "summary_2c4": T2C4 / "development_adjudication_summary.json",
    "manifest_2c4": T2C4 / "development_sample_manifest.json",
    "package_2c4": T2C4 / "human_review_package.json",
    "audit_decisions": HERE / "context_audit_decisions.json",
}

PROVENANCE = ("PROVISIONAL_AI_ANALYST_CONTEXT_ASSESSMENT: Claude read the full dialogue prefix (turns up to and including "
              "the target answer), the official statement and the Gold IR; every cited span, occurrence and arithmetic "
              "relation is re-verified mechanically. Not human verification; no inter-annotator agreement exists.")

REASONS = {"U1": "No mathematical or parameter-related claim",
           "U2": "Conversational acknowledgement or irrelevant response",
           "U3": "Incomplete or truncated answer",
           "U4": "Ambiguous numerical value or unit",
           "U5": "Ambiguous parameter referent",
           "U6": "Contradictory or hedged claims",
           "U7": "Claim outside the Gold IR",
           "U8": "Context-dependent answer requiring earlier dialogue",
           "U9": "Structural or conceptual change not supported by the current intervention protocol",
           "U10": "Gold IR or source-alignment inconsistency",
           "U11": "Other (explained)"}
NEW_CORRECTNESS = ["CONTEXT_VERIFIED_CORRECT", "CONTEXT_VERIFIED_INCORRECT", "CONTEXT_PARTIALLY_INCORRECT",
                   "REMAINS_UNDETERMINED"]
NEW_ELIGIBILITY = ["ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL",
                   "POTENTIALLY_ELIGIBLE_NEEDS_HUMAN_REVIEW", "NOT_ELIGIBLE", "UNRESOLVED"]
CHANGE_CAUSES = ["NONE", "EARLIER_CONTEXT", "RULE_REFINEMENT", "GOLD_IR_OR_SOURCE_INCONSISTENCY"]
NONELIGIBLE_CATEGORIES = {
    1: "Incorrect answer with uniquely mappable parameter change",
    2: "Incorrect answer with ambiguous parameter mapping",
    3: "Incorrect answer with a structural mathematical change",
    4: "Incorrect answer with internally contradictory values",
    5: "Incorrect answer with an off-model factual assertion",
    6: "Incorrect answer without a meaningful parameter value",
}
# lower bound implied by a plural magnitude word ("millions of ...") — documented rule R4
MAGNITUDE_LOWER = {"thousands": Fraction(10**3), "millions": Fraction(10**6), "billions": Fraction(10**9)}

REF_WORDS = re.compile(r"\b(it|that|they|them|those|these|this|same|either|both|each)\b", re.I)
REVISION_WORDS = re.compile(r"\b(actually|i mean|correction|not entirely true|instead|rather|sorry|wait)\b", re.I)
NUMBER_WORDS = re.compile(r"\b(thousand|million|billion|trillion|quadrillion|googolplex|gazillion|bajillion|"
                          r"zillion|millions|billions)\b", re.I)
VERBAL_NEG = re.compile(r"\bnegative\b", re.I)
DIGIT = re.compile(r"\d")


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def dialogue_turns(c, gem, gpt):
    """All client turns (with the preceding agent question) of the candidate's canonical dialogue."""
    if c["source"] == "gemini":
        _, split, num = c["dialogue_key"].split(":")
        g = gem[(split, int(num))]
        return BA.gemini_turns({"dialogues": {"obj": g["dialogues"]["obj"]}, "validation": g.get("validation")})
    return BA.gpt_turns(gpt[int(c["dialogue_key"].split(":")[1])])


def prefix(c, gem, gpt):
    """Turns from the beginning up to AND including the target answer; later turns are counted, never returned."""
    turns = dialogue_turns(c, gem, gpt)
    pre = [t for t in turns if t["message_index"] <= c["message_index"]]
    if not pre or pre[-1]["message_index"] != c["message_index"]:
        raise DecisionError(f"{c['turn_id']}: target turn not found in canonical dialogue")
    return pre, len(turns) - len(pre)


def features(answer, question):
    body = lib4.review_text(answer)
    return {"n_chars": len(body), "n_words": len(body.split()),
            "has_digits": bool(DIGIT.search(body)),
            "number_words": sorted({m.group(0).lower() for m in NUMBER_WORDS.finditer(body)}),
            "verbal_negative": bool(VERBAL_NEG.search(body)),
            "reference_words": sorted({m.group(0).lower() for m in REF_WORDS.finditer(body)}),
            "revision_markers": sorted({m.group(0).lower() for m in REVISION_WORDS.finditer(body)}),
            "question_type": question_type(question or "")}


def question_type(q):
    ql = q.lower()
    if re.search(r"anything else|any other (information|factors|details)|additional (details|information)|"
                 r"do you have any other information|other information", ql):
        return "OPEN_ANYTHING_ELSE"
    if re.search(r"how much|how many|what is the (cost|profit|price)|what are the (costs|returns)|profit|cost|price|return", ql):
        return "ASKS_VALUE"
    if re.search(r"limit|constraint|restrict|requirement|rules", ql):
        return "ASKS_CONSTRAINT"
    if re.search(r"goal|objective|maximi|minimi|trying to (achieve|optimi)", ql):
        return "ASKS_OBJECTIVE"
    if re.search(r"decision|variable|control|options|types|what (items|products)|choices|decide", ql):
        return "ASKS_STRUCTURE"
    if re.search(r"what kind of business|business are you in", ql):
        return "OPENING"
    if re.search(r"correct|look right|summary|confirm", ql):
        return "ASKS_CONFIRMATION"
    return "OTHER"


# ===================================================================================================
# New claim kinds (each verified deterministically). Existing kinds are delegated to lib4.evaluate_claim.
# ===================================================================================================
def _occ(c, oid):
    for o in c["occ"]:
        if o.occ_id == oid:
            return o
    raise DecisionError(f"unknown occurrence {oid}")


def _fr(o):
    if o.value is None:
        raise DecisionError(f"occurrence {o.occ_id} has no numeric value")
    return ML.frac(o.value)


def _span(text, span, where):
    if span not in text:
        raise DecisionError(f"span {span!r} not verbatim in {where}")


def evaluate(claim, answer, question, c, pre_turns):
    """Return an evaluated copy of the claim. Raises DecisionError on any unsupported reference."""
    kind = claim["kind"]
    body = lib4.answer_body(answer)
    if kind in ("value", "sense", "nonnumeric", "number_word", "internal_arithmetic", "ordinal"):
        ev = lib4.evaluate_claim(claim, answer, c)
        ev.pop("_value", None)
        return ev
    out = dict(claim)
    if kind != "confirmation":
        _span(body, claim["stated_raw"], "answer body")
    if kind == "structural":
        # every named element must appear in the answer and in the official statement (case-insensitive)
        doc = c["rec"]["document"].lower()
        missing = [n for n in claim["names"] if n.lower() not in body.lower() or n.lower() not in doc]
        if missing:
            raise DecisionError(f"structural names not verbatim in answer and statement: {missing}")
        out["consistent_with_gold"] = True
        out["check"] = "each named element appears verbatim in the official statement"
    elif kind == "ordinal_pair":
        rows = []
        for lo, hi in claim["stated_less_than"]:          # stated: value(lo) < value(hi)
            vlo, vhi = _fr(_occ(c, lo)), _fr(_occ(c, hi))
            rows.append({"stated_smaller": lo, "stated_larger": hi, "gold_smaller_value": str(vlo),
                         "gold_larger_value": str(vhi), "holds_in_gold": vlo < vhi})
        out["comparisons"] = rows
        out["consistent_with_gold"] = all(r["holds_in_gold"] for r in rows)
    elif kind == "ratio_relation":
        q = [x for x in ML.extract_quantities(answer) if x.raw == claim["ratio_raw"]]
        if not q or not q[0].percent:
            raise DecisionError("ratio_raw must be an extracted percent quantity")
        r = q[0].value / 100
        g = _fr(_occ(c, claim["numerator_occ"])) / _fr(_occ(c, claim["denominator_occ"]))
        if claim.get("approximate"):
            lo, hi = r * Fraction(1, 2), r * Fraction(3, 2)   # rule R3: generous +/-50% band for 'about / a little over'
            ok = lo <= g <= hi
        else:
            ok = g == r
        out.update(stated_ratio=str(r), gold_ratio=str(g), consistent_with_gold=ok)
    elif kind == "derived_difference":
        # stated quantity minus a value established in an EARLIER turn equals a Gold-IR occurrence
        qs = [x for x in ML.extract_quantities(answer) if x.raw == claim["stated_raw"]]
        if not qs:
            raise DecisionError("derived_difference stated_raw not extracted")
        ref = claim["context_operand"]
        t = _turn(pre_turns, ref["turn"], before=pre_turns[-1]["k"])
        _span(t["answer"], ref["span"], f"turn c{ref['turn']}")
        cq = [x for x in ML.extract_quantities(t["answer"]) if x.raw == ref["raw"]]
        if not cq:
            raise DecisionError("context operand not extracted from the cited turn")
        diff = qs[0].value - cq[0].value
        g = _fr(_occ(c, claim["result_occ"]))
        out.update(computed=str(diff), gold_value=str(g), consistent_with_gold=diff == g,
                   operand_matches_gold=cq[0].value == _fr(_occ(c, ref["occ"])))
    elif kind == "implied_lower_bound":
        b = Fraction(claim["bound"])
        rows = []
        for d in claim["derivations"]:
            val = Fraction(1)
            for oid in d["product_of"]:
                o = _occ(c, oid)
                cidx = o.const_index
                if c["rec"]["const_declarations"][cidx]["operator"] != "GREATER_OR_EQUAL":
                    raise DecisionError(f"{oid}: implication requires a >= constraint")
                val *= _fr(o)
            rows.append({"var": d["var"], "implied_minimum": str(val), "product_of": d["product_of"],
                         "implies_bound": val >= b})
        out["derivations_checked"] = rows
        out["consistent_with_gold"] = all(r["implies_bound"] for r in rows)
        out["redundant_given_gold"] = out["consistent_with_gold"]
    elif kind == "outcome_upper_bound":
        cd = c["rec"]["const_declarations"][_occ(c, claim["total_limit_occ"]).const_index]
        if cd["type"] != "sum" or cd["operator"] != "LESS_OR_EQUAL":
            raise DecisionError("outcome bound requires a <= sum constraint over all variables")
        coefs = [_fr(_occ(c, oid)) for oid in claim["objective_occs"]]
        if any(x < 0 for x in coefs) or len(coefs) != len(c["rec"]["vars"]):
            raise DecisionError("outcome bound requires one nonnegative objective coefficient per variable")
        bound = _fr(_occ(c, claim["total_limit_occ"])) * max(coefs)
        stated = Fraction(claim["stated_lower_value"])
        out.update(arithmetic_upper_bound=str(bound), stated_at_least=str(stated),
                   consistent_with_gold=stated <= bound,
                   check="objective <= (sum limit) x (max objective coefficient); no solver used")
    elif kind == "magnitude_lower_bound":
        w = claim["word"].lower()
        if w not in MAGNITUDE_LOWER or not re.search(r"\b" + w + r"\b", claim["stated_raw"], re.I):
            raise DecisionError("magnitude word not in lexicon or not inside stated_raw")
        lb = MAGNITUDE_LOWER[w]
        g = _fr(_occ(c, claim["occ_ids"][0]))
        out.update(stated_lower_bound=str(lb), gold_value=str(g), consistent_with_gold=g >= lb)
    elif kind == "confirmation":
        # user confirms the agent summary; each summarised value must be verbatim in the agent question
        rows = []
        for span, oid in claim["question_values"]:
            _span(question, span, "agent question")
            qs = ML.extract_quantities(span)
            if len(qs) != 1:
                raise DecisionError(f"confirmation span {span!r} must contain exactly one quantity")
            rows.append({"span": span, "occ_id": oid, "stated": str(qs[0].value),
                         "equal": qs[0].value == _fr(_occ(c, oid))})
        out["confirmed_values"] = rows
        out["consistent_with_gold"] = all(r["equal"] for r in rows)
    else:
        raise DecisionError(f"unknown claim kind {kind}")
    out.setdefault("occurrences", [{"occ_id": oid} for oid in claim.get("occ_ids", [])])
    return out


def _turn(pre_turns, k, before):
    if k >= before:
        raise DecisionError(f"cited turn c{k} does not precede the target c{before}")
    t = [x for x in pre_turns if x["k"] == k]
    if not t:
        raise DecisionError(f"cited turn c{k} not in prefix")
    return t[0]


def check_context_evidence(evidence, pre_turns, target_k):
    """Every cited earlier turn must exist, precede the target, and contain the span verbatim."""
    for e in evidence:
        t = _turn(pre_turns, e["turn"], before=target_k)
        field = t["answer"] if e.get("speaker", "user") == "user" else (t["question"] or "")
        _span(field, e["span"], f"turn c{e['turn']} ({e.get('speaker', 'user')})")
