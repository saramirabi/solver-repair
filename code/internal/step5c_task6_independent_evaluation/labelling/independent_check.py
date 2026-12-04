#!/usr/bin/env python3
"""Section 6 — independent consequence check by a DIFFERENT CODE PATHWAY (not a re-run of the v1.2 evaluator):
  * same frozen converter builds the reference and perturbed models (formulation shared: disclosed),
  * the perturbed model is solved with a DIFFERENT HiGHS algorithm (dual simplex `linprog(method="highs-ds")` for LPs;
    `milp` with presolve disabled for MILPs) — no second solver package is installed (pulp/ortools/cvxpy/glpk absent),
  * the selected decision is evaluated against the REFERENCE model in EXACT rational arithmetic (Fraction):
    true-constraint violation and true-objective regret relative to the reference optimum (also re-solved here),
  * own classification + tolerance-sensitivity grid. Access-controlled exactly like the label generator.
Compares with the frozen v1.2 labels: a single selected decision must be consistent with the v1.2 face-level class.
Run: python3 -I -B labelling/independent_check.py
"""

import sys

BLOCK = ("harness_run", "predictions", "decisions", "claude_policy", "/mapper/", "/r1/", "private_condition_keys", "policy_predictions",
         "evaluation_results", "harness_dev", "final_evaluation", "policy_metrics", "statistical_results")


def _hook(event, args):
    if event == "open" and args and not isinstance(args[0], int):
        p = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
        if any(b in p for b in BLOCK):
            raise PermissionError(f"independent check may not open {p}")


sys.addaudithook(_hook)

import collections  # noqa: E402
import json  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, linprog, milp  # noqa: E402

HERE = Path(__file__).resolve().parent
I = HERE.parents[1]
sys.path.insert(0, str(I / "step5c_task1_controlled_injection_100"))
from lib_c import LinearModel, convert, gold_context, set_token  # noqa: E402

INP, OUT = HERE / "label_inputs", HERE / "output"
COMPAT = {"HARMLESS": {"HARMLESS"}, "CONSEQUENTIAL_SUBOPTIMAL": {"CONSEQUENTIAL_SUBOPTIMAL"},
          "CONSEQUENTIAL_INFEASIBLE": {"CONSEQUENTIAL_INFEASIBLE"}, "NO_DECISION_INFEASIBLE": {"NO_DECISION_INFEASIBLE"},
          "NO_DECISION_UNBOUNDED": {"NO_DECISION_UNBOUNDED"},
          "CONSEQUENTIAL_MIXED": {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_SUBOPTIMAL", "HARMLESS"},
          "TIE_DEPENDENT": {"HARMLESS", "CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_INFEASIBLE"}}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def F(v):
    return None if v is None else Fraction(v) if not isinstance(v, float) else Fraction(v).limit_denominator(10 ** 12)


def solve(m, alt=True):
    n = m.n
    sgn = 1.0 if m.sense == "minimize" else -1.0
    c = np.array([sgn * float(v) for v in m.c])
    A = np.array([[float(v) for v in r] for r in m.A]) if m.A else np.zeros((0, n))
    lo = np.array([-np.inf if v is None else float(v) for v in m.row_lb])
    hi = np.array([np.inf if v is None else float(v) for v in m.row_ub])
    lb = [None if v is None else float(v) for v in m.lb]     # None = absent (infinite) bound (model.py convention)
    ub = [None if v is None else float(v) for v in m.ub]
    if any(m.integrality):
        r = milp(c, constraints=[LinearConstraint(A, lo, hi)] if len(A) else [], integrality=np.array(m.integrality),
                 bounds=Bounds([-np.inf if l is None else l for l in lb], [np.inf if u is None else u for u in ub]), options={"presolve": False, "mip_rel_gap": 0.0, "time_limit": 30})
        status = {0: "OPTIMAL", 2: "INFEASIBLE", 3: "UNBOUNDED", 1: "TIME_LIMIT"}.get(r.status, "UNKNOWN")
        if status == "TIME_LIMIT" or (status == "OPTIMAL" and r.x is None):
            return "UNKNOWN", None
        return status, (r.x if status == "OPTIMAL" else None)
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for row, l, h in zip(A, lo, hi):
        if l == h:
            A_eq.append(row); b_eq.append(h)
        else:
            if h != np.inf:
                A_ub.append(row); b_ub.append(h)
            if l != -np.inf:
                A_ub.append(-row); b_ub.append(-l)
    r = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=b_ub or None, A_eq=np.array(A_eq) if A_eq else None, b_eq=b_eq or None,
                bounds=list(zip(lb, ub)), method="highs-ds")
    status = {0: "OPTIMAL", 2: "INFEASIBLE", 3: "UNBOUNDED"}.get(r.status, "UNKNOWN")
    return status, (r.x if status == "OPTIMAL" else None)


def exact_eval(m, x):
    """max scaled violation of x in model m and native objective, in exact arithmetic."""
    xs = [F(round(v, 9)) for v in x]
    worst = Fraction(0)
    for row, l, h in zip(m.A, m.row_lb, m.row_ub):
        lhs = sum(F(a) * v for a, v in zip(row, xs))
        scale = max(Fraction(1), max((abs(F(a)) for a in row), default=Fraction(1)))
        if h is not None:
            worst = max(worst, (lhs - F(h)) / scale)
        if l is not None:
            worst = max(worst, (F(l) - lhs) / scale)
    for v, l, u in zip(xs, m.lb, m.ub):
        if l is not None:
            worst = max(worst, F(l) - v)
        if u is not None:
            worst = max(worst, v - F(u))
    for v, it in zip(xs, m.integrality):
        if it:
            worst = max(worst, abs(v - round(v)))
    return worst, sum(F(cc) * v for cc, v in zip(m.c, xs))


def classify(m_gold, m_corr, tol_feas, tol_reg):
    sc, xc = solve(m_corr)
    if sc == "INFEASIBLE":
        return "NO_DECISION_INFEASIBLE", {}
    if sc == "UNBOUNDED":
        return "NO_DECISION_UNBOUNDED", {}
    if sc != "OPTIMAL":
        return "UNRESOLVED", {"perturbed_status": sc}
    sg, xg = solve(m_gold)
    if sg != "OPTIMAL":
        return "UNRESOLVED", {"reference_status": sg}
    viol, obj = exact_eval(m_gold, xc)
    _, vstar = exact_eval(m_gold, xg)
    if viol > tol_feas:
        return "CONSEQUENTIAL_INFEASIBLE", {"violation": float(viol)}
    reg = (vstar - obj) if m_gold.sense == "maximize" else (obj - vstar)
    rel = reg / max(Fraction(1), abs(vstar))
    if rel > tol_reg:
        return "CONSEQUENTIAL_SUBOPTIMAL", {"relative_regret": float(rel)}
    return "HARMLESS", {"relative_regret": float(rel)}


def main():
    specs = jl(INP / "specs.jsonl")
    gold = json.loads((INP / "gold_refs.json").read_text())
    labels = {r["intervention_id"]: r for r in jl(OUT / "consequence_labels_300.jsonl")}
    rows, grid_flips = [], collections.Counter()
    for sp in specs:
        g = gold[sp["problem_id"]]
        ctx = gold_context(g)
        occ = {o.occ_id: o for o in ctx["occ"]}
        rec = ctx["rec"]
        for ch in sp["changes"]:
            rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
        corr = LinearModel.from_conversion(convert(rec, g["split"], g["line"], ctx["hash"]))
        base_cls, det = classify(ctx["model"], corr, Fraction(1, 10 ** 6), Fraction(1, 10 ** 6))
        sens = {}
        for tf in (Fraction(1, 10 ** 9), Fraction(1, 10 ** 6), Fraction(1, 10 ** 4)):
            for tr in (Fraction(1, 10 ** 9), Fraction(1, 10 ** 6), Fraction(1, 10 ** 3)):
                sens[f"feas={float(tf):g},reg={float(tr):g}"] = classify(ctx["model"], corr, tf, tr)[0]
        flips = len(set(sens.values())) > 1
        grid_flips[flips] += 1
        v12 = labels[sp["intervention_id"]]["v12_class"]
        consistent = base_cls in COMPAT.get(v12, set()) or (base_cls == "UNRESOLVED" and v12 in ("UNDETERMINED", "NOT_EVALUABLE"))
        rows.append({"intervention_id": sp["intervention_id"], "category": sp["category"], "v12_class": v12, "independent_class": base_cls,
                     "consistent": consistent, "detail": det, "tolerance_grid": sens, "tolerance_sensitive": flips})
    (OUT / "independent_check_300.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"n": len(rows), "consistent": sum(r["consistent"] for r in rows), "tolerance_sensitive": grid_flips[True],
                      "inconsistent": [(r["intervention_id"], r["v12_class"], r["independent_class"]) for r in rows if not r["consistent"]][:20]}, indent=1))


if __name__ == "__main__":
    main()
