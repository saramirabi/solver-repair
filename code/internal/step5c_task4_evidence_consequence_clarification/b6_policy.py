"""B6 — Evidence-Grounded, Consequence-Weighted Clarification (EG-CWC). FROZEN (see b6_policy_specification.md).

decide(r1_model, prefix, question, answer, semantic_record) -> record. Agent-facing inputs only; reads no files.
Actions: ACCEPT_PROVISIONAL | CLARIFY_ANSWER | ASK_MISSING_INFORMATION | DEFER | ABSTAIN (always kept distinct).
Decision rule (conceptual):  CLARIFY iff P(error | E) * E[L | error, E, M] > c.
P(error | E) is NOT identifiable here: an ILLUSTRATIVE, DECLARED prior per evidence level is used and varied in a
sensitivity analysis. E[L | ...] is an INTERVAL from the consequence module ([0, 1] when unidentifiable).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import consequence_module as CM  # noqa: E402
import evidence_extractor as EX  # noqa: E402
import information_acquisition as IA  # noqa: E402
import semantic_mapper as SM  # noqa: E402

PRIOR = {"NONE": 0.02, "WEAK": 0.20, "STRONG": 0.60}      # ILLUSTRATIVE declared priors, NOT learned or calibrated
PRIOR_STATUS = "ILLUSTRATIVE_DECLARED_PRIOR_NOT_AN_ESTIMATE"
P_CONSEQUENCE_ONLY = 0.10                                  # B6-C: one declared prior for every answer
COST = 0.05                                                # cost of ANY question (clarification or information)
R_DECISION = 1.0
PRIOR_SCALES = [0.5, 2.0]                                  # sensitivity analysis only
VARIANTS = ["B6-E", "B6-C", "B6-EC", "B6-A", "B6-H", "B6-E+A", "B6-C+A"]
H_ABLATIONS = ["B6-H-no_semantic", "B6-H-no_contradiction", "B6-H-no_sensitivity", "B6-H-no_acquisition", "B6-H-no_defer"]


def interval_decision(p, lo, hi, c=COST, r=R_DECISION):
    if p * r * lo > c:
        return "CLARIFY", "determinate"
    if p * r * hi <= c:
        return "ACCEPT", "determinate"
    reg_acc, reg_cla = p * r * hi - c, c - p * r * lo
    return ("CLARIFY" if reg_acc > reg_cla else "ACCEPT"), "indeterminate (minimax regret)"


def _act(action, why, q=None):
    return {"action": action, "reason": why, "question": q}


def rule_E(ev, cons, mp, ctx):
    if ev["incorrectness_evidence"] in ("STRONG", "WEAK"):
        return _act("CLARIFY_ANSWER", f"evidence {ev['incorrectness_evidence']}", IA.verification(ev, mp, COST))
    return _act("ACCEPT_PROVISIONAL", "no incorrectness evidence")


def rule_C(ev, cons, mp, ctx, acquire=False):
    lo, hi = cons["severity_interval"]
    d, how = interval_decision(P_CONSEQUENCE_ONLY, lo, hi)
    if how.startswith("indeterminate"):
        if acquire:
            if mp["mapping_status"] != "MAPPED" and ctx["has_numbers"]:
                return _act("ASK_MISSING_INFORMATION", "C+A: mapping unresolved", IA.disambiguation(mp, COST))
            return _act("ASK_MISSING_INFORMATION", "C+A: consequence unidentifiable", IA.model_completion(cons, mp, COST))
        return _act("DEFER", f"consequence unidentifiable (p_C*hi={P_CONSEQUENCE_ONLY * hi:.3f} > c >= p_C*lo)")
    return _act("CLARIFY_ANSWER", f"p_C*L={P_CONSEQUENCE_ONLY * lo:.3f} > c", IA.risk_confirmation(cons, mp, COST)) if d == "CLARIFY" \
        else _act("ACCEPT_PROVISIONAL", f"p_C*L_hi={P_CONSEQUENCE_ONLY * hi:.3f} <= c")


def rule_EC(ev, cons, mp, ctx, scale=1.0):
    lvl = ev["incorrectness_evidence"]
    p = min(1.0, PRIOR[lvl] * scale)
    lo, hi = cons["severity_interval"]
    d, how = interval_decision(p, lo, hi)
    if d == "CLARIFY":
        q = IA.verification(ev, mp, COST) if lvl != "NONE" else IA.risk_confirmation(cons, mp, COST)
        return _act("CLARIFY_ANSWER", f"p({lvl})={p:.2f}, L in [{lo:.3f},{hi:.3f}]: {how}", q), how
    return _act("ACCEPT_PROVISIONAL", f"p({lvl})={p:.2f}, L in [{lo:.3f},{hi:.3f}]: {how}"), how


def rule_A(ev, cons, mp, ctx, scale=1.0, defer=False, acquisition=True):
    base, how = rule_EC(ev, cons, mp, ctx, scale)
    lvl = ev["incorrectness_evidence"]
    if lvl == "STRONG" or not acquisition:
        if not acquisition and defer and how.startswith("indeterminate") and lvl == "WEAK":
            return _act("DEFER", "indeterminate; acquisition removed")
        return base
    if how.startswith("indeterminate"):                       # the missing information could change the decision
        if mp["mapping_status"] != "MAPPED" and ctx["has_numbers"]:
            return _act("ASK_MISSING_INFORMATION", "decision indeterminate; mapping unresolved", IA.disambiguation(mp, COST))
        if not cons["resolvable_by_information"]:
            return base
        if defer:
            when, why = IA.ask_now_or_wait(cons, mp)
            if when == "WAIT":
                return _act("DEFER", f"decision indeterminate; {why}")
        return _act("ASK_MISSING_INFORMATION", "decision indeterminate; missing element obtainable", IA.model_completion(cons, mp, COST))
    if base["action"] == "ACCEPT_PROVISIONAL" and mp["mapping_status"] != "MAPPED" and ctx["has_numbers"]:
        return _act("ASK_MISSING_INFORMATION", "value cannot be placed in the model (needed for modelling, not error clarification)", IA.disambiguation(mp, COST))
    return base


def rule_H(ev, cons, mp, ctx, scale=1.0, defer=True, acquisition=True):
    if ctx["no_structure"] and ev["incorrectness_evidence"] == "WEAK" and mp["mapping_status"] == "UNMAPPABLE":
        return _act("ABSTAIN", "no model structure and no interpretable mapping; weak evidence cannot be assessed")
    return rule_A(ev, cons, mp, ctx, scale, defer=defer, acquisition=acquisition)


def rule_EA(ev, cons, mp, ctx):
    lvl = ev["incorrectness_evidence"]
    if lvl == "STRONG":
        return _act("CLARIFY_ANSWER", "evidence STRONG", IA.verification(ev, mp, COST))
    if lvl == "WEAK":
        if not cons["identifiable"] and cons["resolvable_by_information"]:
            return _act("ASK_MISSING_INFORMATION", "weak evidence; consequence unidentifiable", IA.model_completion(cons, mp, COST))
        return _act("CLARIFY_ANSWER", "evidence WEAK", IA.verification(ev, mp, COST))
    if mp["mapping_status"] != "MAPPED" and ctx["has_numbers"]:
        return _act("ASK_MISSING_INFORMATION", "mapping unresolved", IA.disambiguation(mp, COST))
    return _act("ACCEPT_PROVISIONAL", "no incorrectness evidence")


def pipeline(r1, prefix, question, answer, sem, use_semantic=True, use_contradiction=True, use_sensitivity=True):
    t = {}
    t0 = time.perf_counter(); m_ext, mp = SM.map_answer(r1, prefix, question, answer, sem, use_semantic=use_semantic); t["mapping"] = time.perf_counter() - t0
    t0 = time.perf_counter(); ev = EX.extract(prefix, question, answer, r1, mp, m_ext, use_contradiction=use_contradiction); t["evidence"] = time.perf_counter() - t0
    t0 = time.perf_counter(); cons = CM.estimate(m_ext, mp.get("answer_slots") or [], prefix, use_sensitivity=use_sensitivity); t["consequence"] = time.perf_counter() - t0
    ctx = {"has_numbers": bool(EX.ML.extract_quantities(answer)), "no_structure": m_ext is None and not (r1 and r1.get("variables"))}
    return m_ext, mp, ev, cons, ctx, t


def decide(r1_model, prefix, question, answer, semantic_record=None):
    m_ext, mp, ev, cons, ctx, t = pipeline(r1_model, prefix, question, answer, semantic_record)
    dec = {"B6-E": rule_E(ev, cons, mp, ctx), "B6-C": rule_C(ev, cons, mp, ctx), "B6-EC": rule_EC(ev, cons, mp, ctx)[0],
           "B6-A": rule_A(ev, cons, mp, ctx), "B6-H": rule_H(ev, cons, mp, ctx), "B6-E+A": rule_EA(ev, cons, mp, ctx),
           "B6-C+A": rule_C(ev, cons, mp, ctx, acquire=True),
           "B6-H-no_acquisition": rule_H(ev, cons, mp, ctx, acquisition=False), "B6-H-no_defer": rule_H(ev, cons, mp, ctx, defer=False)}
    for s in PRIOR_SCALES:
        dec[f"B6-H@prior_x{s}"] = rule_H(ev, cons, mp, ctx, scale=s)
        dec[f"B6-EC@prior_x{s}"] = rule_EC(ev, cons, mp, ctx, scale=s)[0]
    for name, kw in (("B6-H-no_semantic", {"use_semantic": False}), ("B6-H-no_contradiction", {"use_contradiction": False}),
                     ("B6-H-no_sensitivity", {"use_sensitivity": False})):
        _, mp2, ev2, cons2, ctx2, _ = pipeline(r1_model, prefix, question, answer, semantic_record, **kw)
        dec[name] = rule_H(ev2, cons2, mp2, ctx2)
        if name == "B6-H-no_semantic":
            dec["B6-H-no_semantic"]["mapping_status"] = mp2["mapping_status"]
    return {"mapping": mp, "evidence": ev, "consequence": cons, "decisions": dec, "model_with_answer": m_ext, "runtime_s": t,
            "prior_status": PRIOR_STATUS}


def reevaluate(m_release, slots, carried_evidence, prefix, variant):
    """After the simulated user's information arrives (F2): decide ACCEPT / CLARIFY on the completed model with the
    evidence carried from the target turn. No further ASK is allowed; an unidentifiable result is decided by minimax."""
    cons = CM.estimate(m_release, slots, prefix)
    lvl = carried_evidence["incorrectness_evidence"]
    if cons["conditional_loss"] and cons["conditional_loss"].get("R_status") == "CERTAIN_LOWER_BOUND":
        lvl = "STRONG"                     # E2: the assembled model is infeasible only because of the answer
    if variant.startswith("B6-C"):
        d, how = interval_decision(P_CONSEQUENCE_ONLY, *cons["severity_interval"])
    else:
        d, how = interval_decision(PRIOR[lvl], *cons["severity_interval"])
    return {"action": "CLARIFY_ANSWER" if d == "CLARIFY" else "ACCEPT_PROVISIONAL", "reason": f"after information: {how}",
            "severity_interval": cons["severity_interval"], "identifiable": cons["identifiable"]}
