"""Step 5C Task 3 — partial-model representation and consequence reasoning (B5 methods P / R / S, evidence E).

POLICY-SIDE MODULE. Permitted inputs only:
  * the frozen Task 2 R1 dialogue-only reconstruction of a conversation (built blind from the dialogue prefix + agent
    question; every value has a verbatim span; unknown values are None),
  * the condition's own dialogue prefix, agent question and candidate answer.
It never reads Gold IR, the problem statement, injection specifications, outcome labels or later dialogue turns.
The Step 5B v1.2 evaluator is used only as a solver-based loss function between two AGENT-SIDE models.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
sys.path.insert(0, str(T2))
from d1_models import ML, insert_answer, slot_ref, slot_values, to_linear  # noqa: E402  (Task 2, frozen, read-only)
from consequence import EvalConfig, NumericBackend, evaluate  # noqa: E402  (Step 5B evaluator; agent-side models only)

FAST = EvalConfig(exact="off", certify=False, sweep=(1.0,))
TIE_LOSS = 0.5                       # loss assigned when the evaluator returns TIE_DEPENDENT / UNDETERMINED
P_GRID = [-0.9, -0.5, -0.25, -0.1, -0.05, -0.01, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 9.0]   # sensitivity probe (NOT a distribution)
R_FACTORS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.5, 1.75, 2.0]                         # H_R = [theta/2, 2 theta] (HYPOTHETICAL)
S_MAX_CONFUSION = 6
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}

ASSUME = {
    "CWA": "closed-world: the constraints known at the target turn are the whole problem (later-elicited constraints ignored)",
    "NONNEG": "decision variables are non-negative (standard LP convention, not stated in the dialogue)",
    "INTEGRALITY": "integrality flags asserted by the reconstructor without a verbatim span",
    "H_R": "HYPOTHETICAL range: the true value of the answered parameter lies in [theta/2, 2*theta]",
    "H_S": "HYPOTHETICAL error scenarios: order-of-magnitude slip (x10, /10), confusion with another value the user stated earlier, sense flip",
    "OPEN_WORLD_INFEASIBILITY": "adding constraints cannot restore feasibility (valid for every completion; needs only NONNEG + INTEGRALITY)",
}


# ------------------------------------------------------------------------------------------- text evidence
def text_signals(prefix, answer):
    """Subset of the Task 1 B2 rule signals that constitute OBSERVABLE EVIDENCE of an error (same code as Task 1 s5_policies.b2).
    'hedge', 'magnitude_outlier' and lexical 'conflict:' are NOT evidence here (unusualness / noisy lexical match)."""
    sig = []
    users = [t["user"] for t in prefix]
    if re.search(r"\btotal(?:ling|ing)?\b", answer, re.I):
        qs = [q.value for q in ML.extract_quantities(answer)]
        if len(qs) >= 3 and sum(qs[:-1]) != qs[-1]:
            sig.append("arithmetic_inconsistency")
    s_ans = ML.stated_sense(answer)
    if s_ans in ("minimize", "maximize"):
        prev = [ML.stated_sense(x) for x in users + [t["agent"] or "" for t in prefix]]
        if any(p in ("minimize", "maximize") and p != s_ans for p in prev):
            sig.append("goal_reversal_vs_earlier")
    for q in ML.extract_quantities(answer):
        if q.value < 0:
            sig.append("negative_value")
        if q.percent and q.value > 100:
            sig.append("percent_over_100")
    return sorted(set(sig))


def user_numbers(prefix):
    out = []
    for t in prefix:
        for q in ML.extract_quantities(t["user"]):
            v = float(q.value / 100 if q.percent else q.value)
            if v not in out:
                out.append(v)
    return out


# ------------------------------------------------------------------------------------------- partial model
def entries(m):
    """Flat list of model elements with KNOWN / UNKNOWN status and span."""
    out = [{"element": "objective_sense", "ref": "obj:sense", "status": "KNOWN" if m["objective"].get("sense") in ("minimize", "maximize") else "UNKNOWN",
            "value": m["objective"].get("sense"), "span": m["objective"].get("sense_span")}]
    for c in m["objective"].get("coefficients", []):
        out.append({"element": "objective_coefficient", "ref": f"obj:{c['var']}", "status": "KNOWN" if c.get("value") is not None else "UNKNOWN",
                    "value": c.get("value"), "span": c.get("span")})
    for con in m.get("constraints", []):
        ty = con.get("type")
        if ty == "linear":
            for t in con.get("terms", []):
                out.append({"element": "constraint_coefficient", "ref": f"{con['id']}:{t.get('var')}", "status": "KNOWN" if t.get("value") is not None else "UNKNOWN",
                            "value": t.get("value"), "span": t.get("span")})
            r = con.get("rhs") or {}
            out.append({"element": "constraint_rhs", "ref": f"{con['id']}:rhs", "status": "KNOWN" if r.get("value") is not None else "UNKNOWN", "value": r.get("value"), "span": r.get("span")})
        else:
            key = {"bound": "rhs", "ratio": "fraction", "multiple": "factor"}.get(ty)
            r = con.get(key) or {}
            el = {"bound": "variable_bound", "ratio": "ratio_fraction", "multiple": "multiple_factor"}.get(ty, ty)
            out.append({"element": el, "ref": f"{con['id']}:{key}", "status": "KNOWN" if r.get("value") is not None else "UNKNOWN", "value": r.get("value"), "span": r.get("span")})
    return out


def row_of(m, con, idx):
    """(a, op, b) for one constraint, or None if any value is missing."""
    ty, op = con.get("type"), con.get("op")
    n = len(idx)
    if op not in ("<=", ">=", "="):
        return None
    a = [0.0] * n
    if ty == "linear":
        for t in con.get("terms", []):
            if t.get("var") not in idx or t.get("value") is None:
                return None
            a[idx[t["var"]]] = float(t["value"])
        b = (con.get("rhs") or {}).get("value")
        return None if b is None else (a, op, float(b))
    if ty == "ratio":
        f = (con.get("fraction") or {}).get("value")
        if f is None or con.get("var") not in idx:
            return None
        a = [-float(f)] * n
        a[idx[con["var"]]] += 1.0
        return (a, op, 0.0)
    if ty == "multiple":
        k = (con.get("factor") or {}).get("value")
        if k is None or con.get("lhs_var") not in idx or con.get("rhs_var") not in idx:
            return None
        a[idx[con["lhs_var"]]] += 1.0
        a[idx[con["rhs_var"]]] -= float(k)
        return (a, op, 0.0)
    if ty == "bound":
        v = (con.get("rhs") or {}).get("value")
        if v is None or con.get("var") not in idx:
            return None
        a[idx[con["var"]]] = 1.0
        return (a, op, float(v))
    return None


def subsystem_status(m, drop_ids=()):
    """Feasibility of the KNOWN constraint rows (zero objective). Returns (status, n_rows)."""
    from d1_models import LinearModel  # same class as used by to_linear
    vars_ = [v["id"] for v in m["variables"]]
    if not vars_:
        return "NO_VARIABLES", 0
    idx = {v: i for i, v in enumerate(vars_)}
    rows = [r for con in m["constraints"] if con["id"] not in drop_ids for r in [row_of(m, con, idx)] if r is not None]
    if not rows:
        return "NO_KNOWN_ROWS", 0
    integ = [1 if v.get("integer") else 0 for v in m["variables"]]
    lin = LinearModel.build([0.0] * len(vars_), "minimize", rows, integer=integ)
    return NumericBackend().minimize(lin.canonical_problem()).status, len(rows)


def set_slot(model, slot, value):
    m = json.loads(json.dumps(model))
    if slot.get("element") == "objective_sense":
        m["objective"]["sense"] = value
    else:
        r = slot_ref(m, slot)
        r[0][r[1]] = value
    return m


def loss_of(res):
    cls = res.get("consequence_class", "UNDETERMINED")
    if cls == "HARMLESS":
        return 0.0, cls
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = (res.get("regret") or {}).get("R_min_rel")
        rr = rr.get("float") if isinstance(rr, dict) else rr
        return min(1.0, float(rr or 0)), cls
    if cls in SAFETY:
        return 1.0, cls
    return TIE_LOSS, cls


def consequence(m_alt, lin_cand):
    """Loss of acting on the candidate model when the alternative model is the truth (agent-side models only)."""
    lin_alt, why = to_linear(m_alt)
    if lin_alt is None:
        return None, f"alt incomplete: {why}"
    return loss_of(evaluate(lin_alt, lin_cand, FAST))


def alt_value(slot, theta, factor):
    if slot.get("element") == "objective_sense":
        return "maximize" if theta == "minimize" else "minimize"
    return float(theta) * factor


# ------------------------------------------------------------------------------------------- information state
def information_state(base, prefix, answer, use_mapping=True):
    """base: R1 model (WITHOUT the answer) or None. Everything here is computable by the deployed agent.
    use_mapping=False is the answer-to-slot-mapping ablation (the answer is never inserted into the model)."""
    st = {"text_signals": text_signals(prefix, answer), "assumptions_available": sorted(ASSUME)}
    if base is None or not base.get("variables"):
        st.update(applicability="NO_MODEL", slots=[], insertion={"status": "NO_MODEL"}, evidence={"text": st["text_signals"]})
        st["evidence_any"] = bool(st["text_signals"])
        return st, None
    slots = base.get("asked_slots") or []
    before = slot_values(base, slots)
    m_a, ins = insert_answer(base, answer) if use_mapping else (base, {"status": "MAPPING_ABLATED"})
    st["slots"] = slots
    st["insertion"] = {k: ins.get(k) for k in ("status", "rule", "assigned")}
    ent = entries(m_a if ins["status"] == "OK" else base)
    st["unknown_elements"] = [e["ref"] for e in ent if e["status"] == "UNKNOWN"]
    st["n_known"], st["n_unknown"] = sum(e["status"] == "KNOWN" for e in ent), len(st["unknown_elements"])
    ev = {"text": st["text_signals"], "prior_value_conflict": [], "subsystem_infeasible_implicating_answer": False}
    if ins["status"] != "OK":
        st["applicability"] = "NOT_MAPPED"
        st["evidence"] = ev
        st["evidence_any"] = bool(ev["text"])
        return st, None
    after = slot_values(m_a, slots)
    for s, b, a in zip(slots, before, after):
        if b is not None and a is not None and (str(b) != str(a) if isinstance(a, str) or isinstance(b, str) else abs(float(a) - float(b)) > 1e-9 * max(1, abs(float(b)))):
            ev["prior_value_conflict"].append({"slot": s, "earlier": b, "answer": a})
    row_ids = {s.get("constraint_id") for s in slots if s.get("constraint_id")}
    sub_with, n_rows = subsystem_status(m_a)
    sub_without, _ = subsystem_status(m_a, drop_ids=row_ids) if row_ids else (None, 0)
    ev["subsystem_status_with_answer"], ev["subsystem_status_without_answer_rows"] = sub_with, sub_without
    if sub_with == "INFEASIBLE" and row_ids and sub_without in ("OPTIMAL", "NO_KNOWN_ROWS"):
        ev["subsystem_infeasible_implicating_answer"] = True
    st["evidence"] = ev
    st["evidence_any"] = bool(ev["text"] or ev["prior_value_conflict"] or ev["subsystem_infeasible_implicating_answer"])
    lin, why = to_linear(m_a)
    st["incomplete_reason"] = why
    idx = {v["id"]: i for i, v in enumerate(m_a["variables"])}
    answer_rows_known = [cid for cid in row_ids if (c := next((c for c in m_a["constraints"] if c["id"] == cid), None)) and row_of(m_a, c, idx) is not None]
    if lin is not None:
        st["applicability"] = "FULL"
    elif answer_rows_known:
        st["applicability"] = "SUBSYSTEM"
    else:
        st["applicability"] = "STRUCTURAL"
    st["answer_rows_known"] = sorted(answer_rows_known)
    return st, m_a


# ------------------------------------------------------------------------------------------- methods
def method_P(st, m_a):
    """Partial-model sensitivity: which perturbations of the answered parameter change the decision / feasibility."""
    out = {"method": "B5-P", "applicability": st["applicability"], "missing": st.get("unknown_elements", [])}
    if st["applicability"] in ("NO_MODEL", "NOT_MAPPED"):
        return out | {"status": "UNIDENTIFIABLE", "reason": "answer not mapped to a model parameter" if st["applicability"] == "NOT_MAPPED" else "no model"}
    slots = st["slots"]
    if st["applicability"] == "FULL":
        lin = to_linear(m_a)[0]
        cand = NumericBackend().minimize(lin.canonical_problem()).status
        if cand != "OPTIMAL":
            return out | {"status": "COMPUTED", "sensitivity": "CANDIDATE_NO_DECISION", "candidate_status": cand, "assumptions": ["CWA", "NONNEG", "INTEGRALITY"]}
        grid, rho = [], math.inf
        for s, th in zip(slots, slot_values(m_a, slots)):
            if th is None:
                continue
            probes = [("flip", None)] if s.get("element") == "objective_sense" else [(r, 1 + r) for r in P_GRID]
            for r, f in probes:
                L, cls = consequence(set_slot(m_a, s, alt_value(s, th, f)), lin)
                grid.append({"slot": s, "rel": r, "class": cls, "loss": L})
                if cls != "HARMLESS":
                    rho = min(rho, 0.0 if r == "flip" else abs(r))
        sens = "FRAGILE" if rho <= 0.10 else ("MODERATE" if rho <= 1.0 else "ROBUST")
        return out | {"status": "COMPUTED", "sensitivity": sens, "rho": None if rho == math.inf else rho, "grid": grid,
                      "assumptions": ["CWA", "NONNEG", "INTEGRALITY"], "note": "probe grid measures sensitivity, it is NOT a probability distribution"}
    if st["applicability"] == "SUBSYSTEM":
        base_status = st["evidence"]["subsystem_status_with_answer"]
        flips, grid = math.inf, []
        for s, th in zip(slots, slot_values(m_a, slots)):
            if th is None or s.get("element") == "objective_sense" or s.get("constraint_id") not in st["answer_rows_known"]:
                continue
            for r in P_GRID:
                stt, _ = subsystem_status(set_slot(m_a, s, float(th) * (1 + r)))
                grid.append({"slot": s, "rel": r, "subsystem_status": stt})
                if stt != base_status:
                    flips = min(flips, abs(r))
        sens = "FEASIBILITY_FRAGILE" if flips <= 0.10 else ("FEASIBILITY_MODERATE" if flips <= 1.0 else "FEASIBILITY_STABLE")
        return out | {"status": "COMPUTED_FEASIBILITY_ONLY", "sensitivity": sens, "rho_feasibility": None if flips == math.inf else flips, "grid": grid,
                      "assumptions": ["NONNEG", "INTEGRALITY"], "reason": "objective or other rows unknown: only feasibility of the known rows is analysable"}
    if any(s.get("element") == "objective_sense" for s in slots):
        return out | {"status": "STRUCTURAL", "sensitivity": "DECISION_CRITICAL_BY_CONSTRUCTION", "assumptions": [],
                      "reason": "a sense error reverses the optimisation direction; the decision changes unless the objective is constant on the feasible set. Magnitude UNIDENTIFIABLE."}
    return out | {"status": "UNIDENTIFIABLE", "reason": f"model incomplete ({st.get('incomplete_reason')}); answered parameter not in a fully known row"}


def method_R(st, m_a):
    """Robust bounds on the loss of ACCEPTING the answer if it is wrong."""
    out = {"method": "B5-R", "applicability": st["applicability"]}
    if st["evidence"].get("subsystem_infeasible_implicating_answer"):
        return out | {"status": "CERTAIN_LOWER_BOUND", "lower": 1.0, "upper": 1.0, "assumptions": ["NONNEG", "INTEGRALITY", "OPEN_WORLD_INFEASIBILITY"],
                      "reason": "known rows with the answer are infeasible (and feasible without it): accepting yields no feasible decision under EVERY completion"}
    if st["applicability"] != "FULL":
        return out | {"status": "UNIDENTIFIABLE", "reason": f"admissible completions of unknown parameters cannot be justified ({st.get('incomplete_reason') or st['applicability']})"}
    lin = to_linear(m_a)[0]
    cand = NumericBackend().minimize(lin.canonical_problem()).status
    if cand != "OPTIMAL":
        return out | {"status": "BOUNDED", "lower": 1.0, "upper": 1.0, "candidate_status": cand, "assumptions": ["CWA", "NONNEG", "INTEGRALITY"],
                      "reason": f"candidate model has no decision ({cand}) under the closed-world assumption"}
    worst, pts = 0.0, []
    for s, th in zip(st["slots"], slot_values(m_a, st["slots"])):
        if th is None:
            continue
        facs = [None] if s.get("element") == "objective_sense" else R_FACTORS
        for f in facs:
            L, cls = consequence(set_slot(m_a, s, alt_value(s, th, f)), lin)
            pts.append({"slot": s, "factor": f, "loss": L, "class": cls})
            worst = max(worst, L if L is not None else TIE_LOSS)
    return out | {"status": "BOUNDED", "lower": 0.0, "upper": worst, "points": pts, "assumptions": ["CWA", "NONNEG", "INTEGRALITY", "H_R"],
                  "note": "lower bound 0 = the answer is correct; upper = max over a grid on H_R (exact at the endpoints for objective coefficients, grid approximation otherwise)"}


def method_S(st, m_a, prefix):
    """Scenario analysis under EXPLICITLY HYPOTHETICAL error mechanisms (no probabilities attached)."""
    out = {"method": "B5-S", "applicability": st["applicability"]}
    if st["applicability"] != "FULL":
        return out | {"status": "UNIDENTIFIABLE", "reason": f"model incomplete ({st.get('incomplete_reason') or st['applicability']}); scenario losses need a complete agent model"}
    lin = to_linear(m_a)[0]
    cand = NumericBackend().minimize(lin.canonical_problem()).status
    if cand != "OPTIMAL":
        return out | {"status": "COMPUTED", "mean_loss": 1.0, "max_loss": 1.0, "candidate_status": cand, "scenarios": [], "assumptions": ["CWA"]}
    nums = user_numbers(prefix)
    by_type = {}
    sc = []
    for s, th in zip(st["slots"], slot_values(m_a, st["slots"])):
        if th is None:
            continue
        if s.get("element") == "objective_sense":
            alts = [("sense_flip", alt_value(s, th, None))]
        else:
            t = float(th)
            alts = [("magnitude_x10", t * 10), ("magnitude_div10", t / 10)] if t != 0 else []
            conf = sorted({v for v in nums if v > 0 and t > 0 and v != t}, key=lambda v: abs(math.log(v / t)))[:S_MAX_CONFUSION]
            alts += [("confusion_with_stated_value", v) for v in conf]
        for typ, v in alts:
            L, cls = consequence(set_slot(m_a, s, v), lin)
            L = TIE_LOSS if L is None else L
            sc.append({"slot": s, "type": typ, "alt_value": v, "loss": L, "class": cls})
            by_type.setdefault(typ, []).append(L)
    if not sc:
        return out | {"status": "UNIDENTIFIABLE", "reason": "no scenario applicable (zero value and no other stated values)"}
    type_means = {k: sum(v) / len(v) for k, v in by_type.items()}
    return out | {"status": "COMPUTED", "mean_loss": sum(type_means.values()) / len(type_means), "max_loss": max(x["loss"] for x in sc),
                  "type_means": type_means, "scenarios": sc, "assumptions": ["CWA", "NONNEG", "INTEGRALITY", "H_S"],
                  "note": "mean = equal weight per scenario TYPE; the weights are a declared convention, not estimated probabilities"}


def released_state(release_base, answer, e1_state):
    """E2 — state at the information-release point. release_base: the predefined release model (all OTHER parameters);
    the candidate answer is inserted into its asked slot(s), overwriting whatever the release held there. Dialogue
    evidence is carried over from the target-turn state; the release adds only feasibility evidence of the assembled model."""
    st = {"text_signals": e1_state.get("text_signals", []), "release": True}
    if release_base is None or not release_base.get("variables"):
        return st | {"applicability": "NO_MODEL", "slots": [], "insertion": {"status": "NO_MODEL"}, "evidence": e1_state.get("evidence", {}),
                     "evidence_any": e1_state.get("evidence_any", False)}, None
    slots = release_base.get("asked_slots") or []
    m_a, ins = insert_answer(release_base, answer)
    st |= {"slots": slots, "insertion": {k: ins.get(k) for k in ("status", "rule", "assigned")}}
    ev = dict(e1_state.get("evidence", {}))
    ev["subsystem_infeasible_implicating_answer"] = bool(ev.get("subsystem_infeasible_implicating_answer"))
    if ins["status"] != "OK":
        return st | {"applicability": "NOT_MAPPED", "evidence": ev, "evidence_any": e1_state.get("evidence_any", False)}, None
    row_ids = {s.get("constraint_id") for s in slots if s.get("constraint_id")}
    sw, _ = subsystem_status(m_a)
    so, _ = subsystem_status(m_a, drop_ids=row_ids) if row_ids else (None, 0)
    if sw == "INFEASIBLE" and row_ids and so in ("OPTIMAL", "NO_KNOWN_ROWS"):
        ev["subsystem_infeasible_implicating_answer"] = True
    lin, why = to_linear(m_a)
    idx = {v["id"]: i for i, v in enumerate(m_a["variables"])}
    known = [cid for cid in row_ids if (c := next((c for c in m_a["constraints"] if c["id"] == cid), None)) and row_of(m_a, c, idx) is not None]
    app = "FULL" if lin is not None else ("SUBSYSTEM" if known else "STRUCTURAL")
    ent = entries(m_a)
    return st | {"applicability": app, "incomplete_reason": why, "answer_rows_known": sorted(known), "evidence": ev,
                 "evidence_any": bool(e1_state.get("evidence_any") or ev["subsystem_infeasible_implicating_answer"]),
                 "unknown_elements": [e["ref"] for e in ent if e["status"] == "UNKNOWN"]}, m_a
