"""LIVE SIDE — one-at-a-time sensitivity evaluator and the pre-registered ranking rule.

Independent of the frozen consequence evaluator: it uses only the live model (src/live_model.py) and HiGHS.
Perturbation settings (-10%, -5%, +5%, +10%) are initial exploratory settings, not validated values.
The ranking constants below were fixed in AUDIT_AND_PLAN.md §6 BEFORE any comparison with gold answers.
"""

from __future__ import annotations

import math

from live_model import FEAS_TOL, Built, max_scaled_violation, objective_of, solve, with_value

DELTAS = (-0.10, -0.05, 0.05, 0.10)
W_STATUS, W_FEAS, W_DECISION = 3.0, 2.0, 1.0
REL_TOL = 1e-6


def eligible(b: Built):
    """User-supplied numeric parameters: verbatim span found in a USER message."""
    return [p for p in b.params if p.speaker == "user"]


def perturbed_value(p, d):
    """Return (new_value, note) or (None, skip_reason). Never changes sign; keeps fractions in [0, 1]."""
    v = p.value
    if v == 0:
        return None, "zero base value: relative perturbation undefined"
    new = v * (1 + d)
    note = None
    if p.kind == "ratio_fraction":
        if not (0 <= new <= 1):
            return None, "fraction would leave [0, 1]"
    if p.kind == "bound" and p.integer_var_bound:
        step = round(v * d)
        if step == 0:
            step = 1 if d > 0 else -1
            note = "integer-variable bound: rounded step to +/-1"
        else:
            note = "integer-variable bound: rounded to an integer step"
        new = v + step
        if (v > 0 and new < 0) or (v < 0 and new > 0):
            return None, "integer step would change sign"
    if (v > 0 and new < 0) or (v < 0 and new > 0):
        return None, "sign change"
    return new, note


def assess(b: Built, base, p, d):
    """Signals for one perturbation. base = Solve of the unperturbed model."""
    new, note = perturbed_value(p, d)
    row = {"pid": p.pid, "kind": p.kind, "delta": d, "base_value": p.value, "new_value": new, "note": note,
           "unit": p.unit, "msg": p.msg}
    if new is None:
        return row | {"skipped": True, "reason": note}
    pb = with_value(b, p.pid, new)
    ps = solve(pb)
    row |= {"skipped": False, "status": ps.status}
    s1 = int(ps.status != base.status)
    s2 = s3 = 0
    s4 = 0.0
    viol = None
    if base.status == "OPTIMAL":
        viol = max_scaled_violation(pb, base.x)
        s2 = int(viol > FEAS_TOL)
        if ps.status == "OPTIMAL":
            # decision change: is the base plan still optimal in the perturbed model? (alternative optima tolerated)
            if s2:
                s3 = 1
            else:
                gap = abs(objective_of(pb, base.x) - ps.objective) / max(1.0, abs(ps.objective))
                s3 = int(gap > REL_TOL)
            # objective impact on the BASE objective (consistent reference), relative to the base optimum
            base_obj_of_new = objective_of(b, ps.x)
            loss = (base.objective - base_obj_of_new) if b.sense == "maximize" else (base_obj_of_new - base.objective)
            s4 = min(1.0, max(0.0, loss) / max(1.0, abs(base.objective)))
            row |= {"base_feasible_in_base_model_of_new_plan": max_scaled_violation(b, ps.x) <= FEAS_TOL,
                    "base_objective_of_new_plan": base_obj_of_new}
    elif ps.status == "OPTIMAL":
        s4 = 1.0
    return row | {"S1_status_change": s1, "S2_base_plan_infeasible": s2, "S3_decision_change": s3, "S4_objective_impact": s4,
                  "base_plan_scaled_violation_in_perturbed": viol}


def score(rows, ablation=None):
    live = [r for r in rows if not r["skipped"]]
    if not live:
        return 0.0
    ws = W_STATUS * (ablation != "no_feasibility")
    wf = W_FEAS * (ablation != "no_feasibility")
    wd = W_DECISION * (ablation != "no_decision")
    discrete = max(ws * r["S1_status_change"] + wf * r["S2_base_plan_infeasible"] + wd * r["S3_decision_change"] for r in live)
    cont = 0.0 if ablation == "no_objective" else sum(r["S4_objective_impact"] for r in live) / len(live)
    return discrete + cont


def run(b: Built):
    """All perturbations for all eligible parameters. Returns (base Solve, per-perturbation rows)."""
    base = solve(b)
    rows = []
    for p in eligible(b):
        for d in DELTAS:
            rows.append(assess(b, base, p, d))
    return base, rows


def rank(b: Built, rows, ablation=None):
    """Pre-registered ranking: score desc, then earliest message, then parameter id."""
    by = {}
    for r in rows:
        by.setdefault(r["pid"], []).append(r)
    msg = {p.pid: (p.msg if p.msg is not None else math.inf) for p in b.params}
    ranked = sorted(by, key=lambda pid: (-score(by[pid], ablation), msg[pid], pid))
    return [{"pid": pid, "rank": i + 1, "score": round(score(by[pid], ablation), 6)} for i, pid in enumerate(ranked)]
