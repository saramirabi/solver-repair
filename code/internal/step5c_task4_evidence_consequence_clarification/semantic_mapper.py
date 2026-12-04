"""Phase A — evidence-grounded answer-to-parameter mapping (POLICY SIDE; reads no files).

Cascade:
  1. Deterministic mapping (Task 2 `insert_answer`: positional / nearest-variable) into the agent's R1 partial model.
  2. If that fails and a frozen semantic-mapper record exists (Claude Code subagent output built from S1 text only),
     the record is VALIDATED deterministically (verbatim spans, number tokens present in the answer, references that exist)
     and only uniquely supported quantities are applied. Ambiguous quantities are kept as candidates, never forced.
Mapping confidence is categorical (no calibrated scores are produced).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
sys.path.insert(0, str(T2))
from d1_models import ML, insert_answer, slot_ref  # noqa: E402  (Task 2, frozen, read-only)

ROLES = {"objective_coefficient", "constraint_coefficient", "constraint_rhs", "variable_bound", "ratio_fraction", "multiple_factor"}
WORDS = {"half": 0.5, "a half": 0.5, "one half": 0.5, "a third": 1 / 3, "one third": 1 / 3, "third": 1 / 3, "a quarter": 0.25, "quarter": 0.25,
         "twice": 2, "double": 2, "triple": 3, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}
SLOT_OF_ROLE = {"objective_coefficient": "objective_coefficient", "constraint_coefficient": "constraint_coefficient", "constraint_rhs": "constraint_rhs",
                "variable_bound": "constraint_rhs", "ratio_fraction": "ratio_fraction", "multiple_factor": "multiple_factor"}


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip())


def verbatim(span, text):
    return bool(span) and norm(span) in norm(text)


def token_value(raw):
    """Numeric value of a raw token if it is written in the text (digits or a number word); else None."""
    r = (raw or "").lower().strip()
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", r)
    if m:
        return float(m.group(0).replace(",", ""))
    for w in sorted(WORDS, key=len, reverse=True):
        if re.search(r"\b" + re.escape(w) + r"\b", r):
            return float(WORDS[w])
    return None


def empty_model():
    return {"variables": [], "objective": {"sense": None, "sense_span": None, "coefficients": []}, "constraints": [], "asked_slots": []}


def _mapping_record(status, ctype, cands, spans, amb, slots, role=None, var=None, con=None, stage=None, detail=None):
    return {"mapping_status": status, "mapping_confidence_type": ctype, "mapping_candidates": cands, "source_spans": spans,
            "ambiguity_reason": amb, "answer_slots": slots, "parameter_role": role, "variable_reference": var, "constraint_reference": con,
            "mapping_stage": stage, "detail": detail or {}}


def deterministic(r1, answer):
    if r1 is None or not r1.get("variables"):
        return None, None, "NO_MODEL"
    m, ins = insert_answer(r1, answer)
    if ins["status"] != "OK":
        return None, None, ins["status"]
    slots = [a["slot"] for a in ins["assigned"]] or [s for s in r1.get("asked_slots") or [] if s.get("element") == "objective_sense"]
    s0 = slots[0] if slots else {}
    rec = _mapping_record("MAPPED", "DETERMINISTIC_" + ("POSITIONAL" if "positional" in (ins.get("rule") or "") else "NEAREST_VARIABLE_OR_SENSE"),
                          [{"parameter_role": s.get("element"), "variable_reference": s.get("var"), "constraint_reference": s.get("constraint_id")} for s in slots],
                          [a.get("raw") for a in ins["assigned"] if a.get("raw")], None, slots, s0.get("element"), s0.get("var"), s0.get("constraint_id"),
                          "1_deterministic", {"rule": ins.get("rule")})
    return m, rec, "OK"


def validate_semantic(rec, r1, prefix, question, answer):
    """Deterministic validation of a subagent mapping record. Returns (valid quantities, problems)."""
    text = "\n".join(f"{t['agent']}\n{t['user']}" for t in prefix) + "\n" + question + "\n" + answer
    var_ids = {v["id"] for v in (r1 or {}).get("variables", [])} | {v["id"] for v in rec.get("new_variables") or [] if verbatim(v.get("span"), text)}
    con_ids = {c["id"] for c in (r1 or {}).get("constraints", [])} | {c["id"] for c in rec.get("new_constraints") or [] if verbatim(c.get("span"), answer)}
    good, probs = [], []
    for q in rec.get("quantities") or []:
        p = []
        tv = token_value(q.get("raw"))
        if not q.get("raw") or norm(q["raw"]).lower() not in norm(answer).lower():
            p.append("raw token not in answer")
        if tv is None or q.get("value") is None or abs(float(q["value"]) - tv) > 1e-6 * max(1, abs(tv)):
            p.append("value does not equal the written token")
        if not verbatim(q.get("answer_span"), answer):
            p.append("answer_span not verbatim")
        if any(not verbatim(s, text) for s in q.get("source_spans") or []):
            p.append("source span not verbatim")
        role = q.get("parameter_role")
        if role in ROLES:
            if q.get("variable_reference") and q["variable_reference"] not in var_ids:
                p.append("unknown variable reference")
            if role != "objective_coefficient" and q.get("constraint_reference") not in con_ids:
                p.append("unknown constraint reference")
        if p:
            probs.append({"raw": q.get("raw"), "problems": p})
        else:
            good.append(q)
    return good, probs


def qval(q):
    v = float(q["value"])
    return v / 100 if q.get("is_percent") else v


def apply_semantic(r1, rec, prefix, question, answer):
    good, probs = validate_semantic(rec, r1, prefix, question, answer)
    text = "\n".join(f"{t['agent']}\n{t['user']}" for t in prefix) + "\n" + question + "\n" + answer
    m = json.loads(json.dumps(r1)) if r1 and r1.get("variables") else empty_model()
    m["asked_slots"] = []
    for v in rec.get("new_variables") or []:
        if verbatim(v.get("span"), text) and v["id"] not in {x["id"] for x in m["variables"]}:
            m["variables"].append({"id": v["id"], "name": v.get("name"), "integer": False, "span": v["span"], "provenance": "SEMANTIC_MAPPER_NEW_VARIABLE"})
    byraw = {norm(q["raw"]).lower(): q for q in good if q.get("parameter_role") in ROLES and q.get("mapping_confidence_type") == "UNIQUE_TEXTUAL_SUPPORT"}
    applied, ambiguous, slots = [], [], []

    def ref_value(ref, con_span):
        if ref == "implicit_1":
            return 1.0, con_span
        if isinstance(ref, str) and ref.startswith("quantity:"):
            q = byraw.get(norm(ref[9:]).lower())
            return (qval(q), "<candidate answer>") if q else (None, None)
        return None, None

    # new constraints
    for nc in rec.get("new_constraints") or []:
        if not verbatim(nc.get("span"), answer) or nc.get("op") not in ("<=", ">=", "=") or nc["id"] in {c["id"] for c in m["constraints"]}:
            continue
        ty = nc.get("type")
        vids = {v["id"] for v in m["variables"]}
        con = {"id": nc["id"], "type": ty, "op": nc["op"], "description": nc.get("description"), "provenance": "SEMANTIC_MAPPER_NEW_CONSTRAINT"}
        if ty == "linear":
            terms = []
            for t in nc.get("terms") or []:
                if t.get("var") not in vids:
                    terms = None
                    break
                val, sp = ref_value(t.get("coefficient"), nc["span"])
                terms.append({"var": t["var"], "value": val, "span": sp})
                if sp == "<candidate answer>":
                    slots.append({"element": "constraint_coefficient", "constraint_id": nc["id"], "var": t["var"]})
            if not terms:
                continue
            val, sp = ref_value(nc.get("rhs"), nc["span"])
            con |= {"terms": terms, "rhs": {"value": val, "span": sp}}
            if sp == "<candidate answer>":
                slots.append({"element": "constraint_rhs", "constraint_id": nc["id"], "var": None})
        elif ty in ("bound", "ratio"):
            if nc.get("var") not in vids:
                continue
            key, ref = ("rhs", nc.get("rhs")) if ty == "bound" else ("fraction", nc.get("fraction"))
            val, sp = ref_value(ref, nc["span"])
            con |= {"var": nc["var"], key: {"value": val, "span": sp}}
            if sp == "<candidate answer>":
                slots.append({"element": "constraint_rhs" if ty == "bound" else "ratio_fraction", "constraint_id": nc["id"], "var": None})
        elif ty == "multiple":
            if nc.get("lhs_var") not in vids or nc.get("rhs_var") not in vids:
                continue
            val, sp = ref_value(nc.get("factor"), nc["span"])
            con |= {"lhs_var": nc["lhs_var"], "rhs_var": nc["rhs_var"], "factor": {"value": val, "span": sp}}
            if sp == "<candidate answer>":
                slots.append({"element": "multiple_factor", "constraint_id": nc["id"], "var": None})
        else:
            continue
        m["constraints"].append(con)
        applied.append(nc["id"])
    # quantities that fill EXISTING slots of the R1 model
    existing = {c["id"] for c in (r1 or {}).get("constraints", [])}
    for q in good:
        role = q.get("parameter_role")
        if role not in ROLES:
            continue
        if q.get("mapping_confidence_type") != "UNIQUE_TEXTUAL_SUPPORT":
            ambiguous.append({"raw": q["raw"], "candidates": q.get("mapping_candidates"), "reason": q.get("ambiguity_reason") or q.get("mapping_confidence_type")})
            continue
        cid = q.get("constraint_reference")
        if role != "objective_coefficient" and cid not in existing:
            continue                          # handled through new_constraints
        slot = {"element": SLOT_OF_ROLE[role], "constraint_id": cid if role != "objective_coefficient" else None, "var": q.get("variable_reference")}
        if role == "variable_bound":
            slot["var"] = None
        r = slot_ref(m, slot)
        if r is None:
            ambiguous.append({"raw": q["raw"], "candidates": q.get("mapping_candidates"), "reason": "referenced slot not representable"})
            continue
        r[0][r[1]] = qval(q)
        r[0]["span"] = "<candidate answer>"
        slots.append(slot)
        applied.append(q["raw"])
    sense = rec.get("objective_sense") or {}
    if sense.get("value") in ("minimize", "maximize") and verbatim(sense.get("span"), answer) and ML.stated_sense(answer) in ("minimize", "maximize"):
        m["objective"]["sense"] = sense["value"]
        m["objective"]["sense_span"] = "<candidate answer>"
        slots.append({"element": "objective_sense", "constraint_id": None, "var": None})
    m["asked_slots"] = slots
    n_param = sum(q.get("parameter_role") in ROLES for q in rec.get("quantities") or [])
    if slots and not ambiguous and not probs:
        status = "MAPPED"
    elif slots:
        status = "PARTIALLY_MAPPED"
    elif ambiguous:
        status = "AMBIGUOUS"
    else:
        status = "UNMAPPABLE"
    s0 = slots[0] if slots else {}
    spans = sorted({s for q in good for s in (q.get("source_spans") or []) + [q.get("answer_span")] if s})
    out = _mapping_record(status, "SEMANTIC_" + ("UNIQUE_TEXTUAL_SUPPORT" if status == "MAPPED" else ("MIXED" if slots else "AMBIGUOUS_OR_NONE")),
                          [c for q in good for c in (q.get("mapping_candidates") or [])], spans,
                          "; ".join(f"{a['raw']}: {a['reason']}" for a in ambiguous) or None, slots, s0.get("element"), s0.get("var"), s0.get("constraint_id"),
                          "2_semantic", {"applied": applied, "ambiguous": ambiguous, "validation_problems": probs, "n_parameter_quantities": n_param})
    return (m if slots else None), out


def map_answer(r1, prefix, question, answer, semantic_record=None, use_semantic=True):
    """Returns (model_with_answer or None, mapping record)."""
    m, rec, why = deterministic(r1, answer)
    if rec is not None:
        return m, rec
    if use_semantic and semantic_record is not None:
        m2, rec2 = apply_semantic(r1, semantic_record, prefix, question, answer)
        rec2["detail"]["deterministic_failure"] = why
        return m2, rec2
    return None, _mapping_record("UNMAPPABLE", "NONE", [], [], f"deterministic mapping failed ({why}); no semantic record used", [],
                                 stage="1_deterministic", detail={"deterministic_failure": why})
