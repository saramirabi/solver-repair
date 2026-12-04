"""Task D — build agent-side models from the blind reconstructions (R1 dialogue-only, R2 task-informed).

No Gold IR is read here. The candidate answer of a condition is inserted into the reconstructed model's asked slots
by a deterministic rule (documented in b4_policy_specification.md §2). Missing values stay missing (None).
"""

from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(T1))
from lib_c import ML, LinearModel  # noqa: E402  (ML: quantity extractor & sense detector; no Gold IR access here)

WORD = re.compile(r"[a-z]+")


def frac(v):
    return Fraction(str(v)) if v is not None else None


def span_ok(span, text):
    return span is None or (span.strip() in text) or (re.sub(r"\s+", " ", span.strip()) in re.sub(r"\s+", " ", text))


def validate_provenance(m, text):
    """Every non-null value must quote a verbatim span from the permitted text."""
    bad = []
    def chk(val, span, where):
        if val is not None and (not span or not span_ok(span, text)):
            bad.append(where)
    for c in m.get("objective", {}).get("coefficients", []):
        chk(c.get("value"), c.get("span"), f"obj:{c.get('var')}")
    if m.get("objective", {}).get("sense") and not span_ok(m["objective"].get("sense_span"), text):
        bad.append("sense_span")
    for c in m.get("constraints", []):
        for t in c.get("terms", []) or []:
            chk(t.get("value"), t.get("span"), f"{c['id']}:{t.get('var')}")
        for k in ("rhs", "fraction", "factor"):
            if isinstance(c.get(k), dict):
                chk(c[k].get("value"), c[k].get("span"), f"{c['id']}:{k}")
    return bad


def slot_ref(m, slot):
    """Return (container dict holding 'value', label) for an asked slot, or None."""
    el, cid, var = slot.get("element"), slot.get("constraint_id"), slot.get("var")
    if el == "objective_sense":
        return m["objective"], "sense"
    if el == "objective_coefficient":
        for c in m["objective"]["coefficients"]:
            if c["var"] == var:
                return c, "value"
        m["objective"]["coefficients"].append({"var": var, "value": None, "span": None})
        return m["objective"]["coefficients"][-1], "value"
    con = next((c for c in m["constraints"] if c["id"] == cid), None)
    if con is None:
        return None
    if el == "constraint_coefficient":
        for t in con.get("terms", []):
            if t["var"] == var:
                return t, "value"
        return None
    key = {"constraint_rhs": "rhs", "ratio_fraction": "fraction", "multiple_factor": "factor"}.get(el)
    return (con.get(key), "value") if key and isinstance(con.get(key), dict) else None


def var_names(m):
    return {v["id"]: set(WORD.findall((v.get("name") or "").lower())) - {"of", "the", "a", "per", "each"} for v in m["variables"]}


def insert_answer(model, answer):
    """Copy the reconstructed model and fill its asked slots from the candidate answer. Returns (model, evidence)."""
    m = json.loads(json.dumps(model))
    slots = m.get("asked_slots") or []
    ev = {"slots": slots, "assigned": [], "status": "OK"}
    if not slots:
        ev["status"] = "NO_ASKED_SLOT"
        return m, ev
    qs = ML.extract_quantities(answer)
    names = var_names(m)
    num_slots = [s for s in slots if s.get("element") != "objective_sense"]
    for s in slots:
        if s.get("element") == "objective_sense":
            sense = ML.stated_sense(answer)
            if sense in ("minimize", "maximize"):
                m["objective"]["sense"] = sense
                m["objective"]["sense_span"] = "<candidate answer>"
                ev["assigned"].append({"slot": s, "value": sense})
            else:
                ev["status"] = "SENSE_NOT_STATED_IN_ANSWER"
    if not num_slots:
        return m, ev
    low = answer.lower()

    def nearest_var(q):
        best, bd = None, 10 ** 9
        for vid, toks in names.items():
            for t in toks:
                for mm in re.finditer(r"\b" + re.escape(t) + r"\w*", low):
                    d = min(abs(mm.start() - q.span[0]), abs(mm.start() - q.span[1]))
                    if d < bd:
                        best, bd = vid, d
        return best

    if len(qs) == len(num_slots):
        pairs = list(zip(num_slots, qs))
        ev["rule"] = "positional (same count)"
    else:
        pairs, used = [], set()
        for s in num_slots:
            cands = [q for q in qs if id(q) not in used and nearest_var(q) == s.get("var")] if s.get("var") else []
            if len(cands) == 1:
                pairs.append((s, cands[0]))
                used.add(id(cands[0]))
        ev["rule"] = "nearest variable mention"
        if len(pairs) != len(num_slots):
            ev["status"] = "MAPPING_UNRESOLVED"
    for s, q in pairs:
        ref = slot_ref(m, s)
        if ref is None:
            ev["status"] = "SLOT_NOT_IN_MODEL"
            continue
        v = q.value / 100 if q.percent else q.value
        ref[0][ref[1]] = float(v)
        ref[0]["span"] = "<candidate answer>"
        ev["assigned"].append({"slot": s, "raw": q.raw, "value": float(v)})
    return m, ev


def slot_values(model, slots):
    out = []
    for s in slots:
        if s.get("element") == "objective_sense":
            out.append(model["objective"].get("sense"))
        else:
            r = slot_ref(json.loads(json.dumps(model)), s)
            out.append(r[0].get(r[1]) if r else None)
    return out


def to_linear(m):
    """Reconstructed JSON -> LinearModel, or (None, reason) if any required value is missing."""
    vars_ = [v["id"] for v in m["variables"]]
    if not vars_:
        return None, "no variables"
    idx = {v: i for i, v in enumerate(vars_)}
    sense = m["objective"].get("sense")
    if sense not in ("minimize", "maximize"):
        return None, "objective sense unknown"
    c = [0.0] * len(vars_)
    if not m["objective"]["coefficients"]:
        return None, "no objective coefficients"
    for t in m["objective"]["coefficients"]:
        if t.get("var") not in idx:
            return None, f"objective refers to unknown variable {t.get('var')}"
        if t.get("value") is None:
            return None, f"objective coefficient of {t['var']} missing"
        c[idx[t["var"]]] = float(t["value"])
    rows, lb, ub = [], [0.0] * len(vars_), [None] * len(vars_)
    for con in m["constraints"]:
        ty, op = con.get("type"), con.get("op")
        if op not in ("<=", ">=", "="):
            return None, f"{con.get('id')}: bad operator"
        if ty == "linear":
            a = [0.0] * len(vars_)
            for t in con.get("terms", []):
                if t.get("var") not in idx or t.get("value") is None:
                    return None, f"{con['id']}: coefficient missing"
                a[idx[t["var"]]] = float(t["value"])
            if (con.get("rhs") or {}).get("value") is None:
                return None, f"{con['id']}: rhs missing"
            rows.append((a, op, float(con["rhs"]["value"])))
        elif ty == "ratio":
            f = (con.get("fraction") or {}).get("value")
            if f is None or con.get("var") not in idx:
                return None, f"{con['id']}: fraction missing"
            a = [-float(f)] * len(vars_)
            a[idx[con["var"]]] += 1.0
            rows.append((a, op, 0.0))
        elif ty == "multiple":
            k = (con.get("factor") or {}).get("value")
            if k is None or con.get("lhs_var") not in idx or con.get("rhs_var") not in idx:
                return None, f"{con['id']}: factor missing"
            a = [0.0] * len(vars_)
            a[idx[con["lhs_var"]]] += 1.0
            a[idx[con["rhs_var"]]] -= float(k)
            rows.append((a, op, 0.0))
        elif ty == "bound":
            v = (con.get("rhs") or {}).get("value")
            if v is None or con.get("var") not in idx:
                return None, f"{con['id']}: bound missing"
            a = [0.0] * len(vars_)
            a[idx[con["var"]]] = 1.0
            rows.append((a, op, float(v)))
        else:
            return None, f"{con.get('id')}: unknown type {ty}"
    integ = [1 if v.get("integer") else 0 for v in m["variables"]]
    try:
        return LinearModel.build(c, sense, rows, lb=lb, ub=ub, integer=integ), None
    except Exception as e:  # noqa: BLE001
        return None, f"build error: {e}"
