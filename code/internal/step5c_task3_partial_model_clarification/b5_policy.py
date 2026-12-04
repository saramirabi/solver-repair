"""B5 — partial-model consequence-aware clarification policies (FROZEN; see b5_policy_specification.md).

decide(r1_model, prefix, question, answer) -> {state, methods, decisions}. Inputs are agent-facing only.
Actions: ACCEPT | CLARIFY | DEFER. A DEFER always carries a deferral record; it is never counted as a clarification and
never silently becomes verified: at the final optimisation decision an unresolved DEFER becomes FORCED_VERIFY.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm5  # noqa: E402

# ---------------------------------------------------------------- frozen parameters (declared a priori, not estimated)
RHO_FRAGILE = 0.10          # B5-P: decision changes within +/-10 % of the answered value
TAU_R = 0.10                # B5-R / B5-H: worst-case loss on H_R that is worth a question
P_REF = {"no_evidence": 0.10, "evidence": 0.50}   # B5-V: DECLARED risk-attitude parameters, NOT estimated error probabilities
R_DECISION = 1.0            # recovery probability assumed AT DECISION TIME (evaluation varies r separately)
COST = 0.05                 # clarification cost, normalised loss units
P_SENS_GRID = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
LATEST_POINT = "before the final optimisation solve / recommendation; an unresolved deferral then requires an explicit verification question (FORCED_VERIFY)"
VARIANTS = ["B5-E", "B5-P", "B5-R", "B5-V", "B5-H"]
ABLATIONS = {"B5-H-no_sensitivity": dict(use_sensitivity=False), "B5-H-no_evidence": dict(use_evidence=False),
             "B5-H-no_robust": dict(use_robust=False), "B5-H-no_value": dict(use_value=False), "B5-H-no_defer": dict(use_defer=False)}


def defer_record(st, slot_hint, reason):
    missing = st.get("unknown_elements") or ([] if st.get("applicability") != "NOT_MAPPED" else ["answer-to-parameter mapping"])
    if st.get("applicability") == "NO_MODEL":
        missing = ["decision variables / any model structure"]
    trig = ("the answer can be mapped to a model parameter (variables and asked slot identified)" if st.get("applicability") in ("NOT_MAPPED", "NO_MODEL")
            else "all of the missing elements become known, or new evidence about the answered value appears")
    return {"parameter": slot_hint or "UNMAPPED", "source_answer": st.get("answer_text"), "reason": reason, "missing_information": missing,
            "trigger": trig, "latest_resolution_point": LATEST_POINT}


def rule_E(st, P, R, S):
    return ("CLARIFY", "observable evidence of an error") if st["evidence_any"] else ("ACCEPT", "no observable evidence")


def rule_P(st, P, R, S):
    s = P.get("sensitivity")
    if s in ("FRAGILE", "CANDIDATE_NO_DECISION", "DECISION_CRITICAL_BY_CONSTRUCTION", "FEASIBILITY_FRAGILE"):
        return "CLARIFY", f"sensitivity {s}"
    if P.get("status") == "COMPUTED":
        return "ACCEPT", f"sensitivity {s}"
    return "DEFER", f"sensitivity {P.get('status')}: {P.get('reason', s)}"


def rule_R(st, P, R, S):
    if R["status"] == "CERTAIN_LOWER_BOUND":
        return "CLARIFY", "certain loss lower bound 1"
    if R["status"] == "BOUNDED":
        return ("CLARIFY", f"upper bound {R['upper']:.3f} >= {TAU_R}") if R["upper"] >= TAU_R else ("ACCEPT", f"upper bound {R['upper']:.3f} < {TAU_R}")
    return "DEFER", f"bounds unidentifiable: {R.get('reason')}"


def value(st, R, S):
    """Clarification value: E[L_accept] - E[L_clarify] - C = p * r * L_err - C, with p a DECLARED reference level."""
    L = S["mean_loss"] if S.get("status") == "COMPUTED" else (1.0 if R.get("status") == "CERTAIN_LOWER_BOUND" else None)
    if L is None:
        return None
    p = P_REF["evidence" if st["evidence_any"] else "no_evidence"]
    return {"L_err_conditional": L, "p_ref": p, "p_ref_status": "DECLARED_DECISION_PARAMETER_NOT_AN_ESTIMATE", "r": R_DECISION, "c": COST,
            "net_value": p * R_DECISION * L - COST, "p_star": (COST / (R_DECISION * L)) if L > 0 else None,
            "action_by_p": {str(q): ("CLARIFY" if q * R_DECISION * L > COST else "ACCEPT") for q in P_SENS_GRID}}


def rule_V(st, P, R, S):
    v = value(st, R, S)
    if v is None:
        return "DEFER", "conditional consequence unidentifiable"
    return ("CLARIFY" if v["net_value"] > 0 else "ACCEPT"), f"p_ref*L={v['p_ref'] * v['L_err_conditional']:.4f} vs c={COST}"


def rule_H(st, P, R, S, use_evidence=True, use_sensitivity=True, use_robust=True, use_value=True, use_defer=True):
    if use_evidence and st["evidence_any"]:
        return "CLARIFY", "H1 observable evidence"
    if use_robust and R["status"] == "CERTAIN_LOWER_BOUND":
        return "CLARIFY", "H2 certain loss"
    if st["applicability"] == "FULL" and R["status"] == "BOUNDED":
        if use_robust and R["upper"] < TAU_R:
            return "ACCEPT", f"H3 robustly low loss (upper {R['upper']:.3f})"
        if use_value:
            d, why = rule_V(st, P, R, S)
            if d != "DEFER":
                return d, "H3 " + why
        else:
            return (("CLARIFY", "H3' upper bound high") if (use_robust and R["upper"] >= TAU_R) else ("ACCEPT", "H3' no value step"))
    if use_sensitivity and P.get("sensitivity") == "DECISION_CRITICAL_BY_CONSTRUCTION":
        return "CLARIFY", "H4 sense answer is decision-critical by construction"
    return ("DEFER", "H5 consequence unidentifiable") if use_defer else ("ACCEPT", "H5' provisional accept (no deferral)")


RULES = {"B5-E": rule_E, "B5-P": rule_P, "B5-R": rule_R, "B5-V": rule_V, "B5-H": rule_H}


def apply_rules(st, P, R, S):
    out = {}
    for k, f in RULES.items():
        out[k] = f(st, P, R, S)
    for k, kw in ABLATIONS.items():
        out[k] = rule_H(st, P, R, S, **kw)
    return out


def run_methods(st, m_a, prefix):
    t = {}
    t0 = time.perf_counter(); P = pm5.method_P(st, m_a); t["B5-P"] = time.perf_counter() - t0
    t0 = time.perf_counter(); R = pm5.method_R(st, m_a); t["B5-R"] = time.perf_counter() - t0
    t0 = time.perf_counter(); S = pm5.method_S(st, m_a, prefix); t["B5-S"] = time.perf_counter() - t0
    return P, R, S, t


def package(st, P, R, S, answer):
    st = dict(st, answer_text=answer)
    dec = {}
    slot = (st.get("slots") or [None])[0]
    for k, (d, why) in apply_rules(st, P, R, S).items():
        rec = {"action": d, "reason": why}
        if d == "DEFER":
            rec["deferral"] = defer_record(st, slot, why)
        dec[k] = rec
    return dec


def decide(r1_model, prefix, question, answer):
    """Target-turn (E1) decision. question is accepted for interface completeness; the asked slot comes from the R1 model."""
    t0 = time.perf_counter()
    st, m_a = pm5.information_state(r1_model, prefix, answer)
    t_state = time.perf_counter() - t0
    P, R, S, t = run_methods(st, m_a, prefix)
    dec = package(st, P, R, S, answer)
    st_nm, _ = pm5.information_state(r1_model, prefix, answer, use_mapping=False)
    nm_P, nm_R, nm_S, _ = run_methods(st_nm, None, prefix)
    d, why = rule_H(st_nm, nm_P, nm_R, nm_S)
    dec["B5-H-no_mapping"] = {"action": d, "reason": why} | ({"deferral": defer_record(dict(st_nm, answer_text=answer), None, why)} if d == "DEFER" else {})
    V = value(st, R, S)
    return {"state": st, "methods": {"B5-P": P, "B5-R": R, "B5-S": S, "B5-V": V}, "decisions": dec, "runtime_s": t | {"state": t_state}}


def reevaluate(release_model, answer, e1_state, prefix):
    """E2 — re-evaluate at the predefined information-release point."""
    st, m_a = pm5.released_state(release_model, answer, e1_state)
    P, R, S, _ = run_methods(st, m_a, prefix)
    dec = package(st, P, R, S, answer)
    return {"state": st, "methods": {"B5-P": P, "B5-R": R, "B5-S": S, "B5-V": value(st, R, S)}, "decisions": dec}


if __name__ == "__main__":
    print(json.dumps({"variants": VARIANTS, "ablations": list(ABLATIONS) + ["B5-H-no_mapping"]}))
