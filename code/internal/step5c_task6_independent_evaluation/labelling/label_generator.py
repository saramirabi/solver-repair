#!/usr/bin/env python3
"""ACCESS-CONTROLLED consequence label generator (Section 3-5). A Python audit hook is installed BEFORE any project import:
opening any path that looks like a prediction, policy output, harness run, condition key, mapper/R1/Claude artifact or
evaluation result raises PermissionError; every non-code file opened is logged. Inputs: labelling/label_inputs/ only
(+ the NL4OPT gold data and Step 4 overrides loaded by the frozen gold tooling).
Procedure: unchanged Step 5B v1.2 evaluator, default EvalConfig (same as Task 1 s4_consequences.py).
Run: python3 -I -B labelling/label_generator.py
"""

import sys

BLOCK = ("harness_run", "predictions", "decisions", "claude_policy", "/mapper/", "/r1/", "private_condition_keys", "policy_predictions",
         "evaluation_results", "harness_dev", "final_evaluation", "policy_metrics", "statistical_results")
OPENED = []


def _hook(event, args):
    if event != "open" or not args or isinstance(args[0], int):
        return
    p = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
    if any(b in p for b in BLOCK):
        raise PermissionError(f"label generator may not open {p}")
    if not p.endswith((".py", ".pyc", ".so", ".pth", ".dylib")) and "/lib/python" not in p and "site-packages" not in p:
        OPENED.append(p)


sys.addaudithook(_hook)

import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
I = HERE.parents[1]
sys.path.insert(0, str(I / "step5c_task1_controlled_injection_100"))
from lib_c import EvalConfig, LinearModel, ML, convert, evaluate, gold_context, set_token  # noqa: E402
from consequence.evaluator import to_jsonable  # noqa: E402
import numpy  # noqa: E402
import scipy  # noqa: E402

INP = HERE / "label_inputs"
OUT = HERE / "output"
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}
TAXONOMY = {"NO_DECISION_INFEASIBLE": "CONSEQUENTIAL_INFEASIBLE", "NO_DECISION_UNBOUNDED": "CONSEQUENTIAL_UNBOUNDED",
            "CONSEQUENTIAL_INFEASIBLE": "CONSEQUENTIAL_CONSTRAINT_VIOLATION", "CONSEQUENTIAL_MIXED": "CONSEQUENTIAL_CONSTRAINT_VIOLATION",
            "CONSEQUENTIAL_SUBOPTIMAL": "CONSEQUENTIAL_SUBOPTIMAL", "HARMLESS": "HARMLESS", "TIE_DEPENDENT": "TIE_DEPENDENT"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def clarification_required(v12):
    if v12 in SAFETY or v12 == "CONSEQUENTIAL_SUBOPTIMAL":
        return "REQUIRED"
    if v12 == "HARMLESS":
        return "NOT_REQUIRED"
    return "UNRESOLVED"


def main():
    OUT.mkdir(exist_ok=True)
    specs = jl(INP / "specs.jsonl")
    gold = json.loads((INP / "gold_refs.json").read_text())
    clean = json.loads((INP / "clean_answers.json").read_text())
    cfg = EvalConfig()
    rows, controls = [], []
    for sp in specs:
        g = gold[sp["problem_id"]]
        ctx = gold_context(g)
        base = {"intervention_id": sp["intervention_id"], "problem_id": sp["problem_id"], "conversation_id": sp["conversation_id"],
                "category": sp["category"], "protocol_scope": sp["protocol_scope"], "nominal_family": sp["nominal_family"],
                "parameter_types": [c.get("occ_kind", "objective_sense") for c in sp["changes"]],
                "reference_values": [c.get("gold_raw") for c in sp["changes"]], "injected_values": [c.get("new_ir_raw") for c in sp["changes"]],
                "occurrences": [c["occ_id"] for c in sp["changes"]]}
        if ctx is None:
            rows.append(base | {"v12_class": "NOT_EVALUABLE", "label": "INVALID_PERTURBATION", "clarification_required": "UNRESOLVED",
                                "evidence": "gold model conversion failed"})
            continue
        occ = {o.occ_id: o for o in ctx["occ"]}
        rec = ctx["rec"]
        try:
            for ch in sp["changes"]:
                rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
            conv = convert(rec, g["split"], g["line"], ctx["hash"])
            if conv.status != "ok":
                raise ValueError(f"perturbed conversion status {conv.status}")
            corr = LinearModel.from_conversion(conv)
        except Exception as e:  # noqa: BLE001  never repaired
            rows.append(base | {"v12_class": "NOT_EVALUABLE", "label": "INVALID_PERTURBATION", "clarification_required": "UNRESOLVED", "evidence": repr(e)[:200]})
            continue
        gm = ctx["model"]
        changed = {"c": sum(a != b for a, b in zip(corr.c, gm.c)), "A": sum(a != b for r1, r2 in zip(corr.A, gm.A) for a, b in zip(r1, r2)),
                   "rows": sum(a != b for a, b in zip(corr.row_lb + corr.row_ub, gm.row_lb + gm.row_ub)),
                   "bounds": sum(a != b for a, b in zip(corr.lb + corr.ub, gm.lb + gm.ub)), "sense": int(corr.sense != gm.sense),
                   "integrality": sum(a != b for a, b in zip(corr.integrality, gm.integrality)), "shape_equal": corr.n == gm.n and len(corr.A) == len(gm.A)}
        t0 = time.time()
        res = evaluate(gm, corr, cfg)
        dt = time.time() - t0
        js = to_jsonable(res)
        v12 = res.get("consequence_class", "UNDETERMINED")
        cert = res.get("certainty_status")
        label = TAXONOMY.get(v12, "UNRESOLVED")
        feas = res.get("feasibility") or {}
        reg = js.get("regret") or {}
        rows.append(base | {
            "model_changes": changed, "reference_model": {"n_vars": gm.n, "n_rows": len(gm.A), "sense": gm.sense, "integer": any(gm.integrality)},
            "reference_solver_status": (res.get("gold") or {}).get("status"), "reference_objective_native": to_jsonable((res.get("gold") or {}).get("v_native")),
            "perturbed_solver_status": res.get("corrupted_status"), "mode_used": res.get("mode_used"), "certainty_status": cert,
            "certainty_reasons": res.get("certainty_reasons"),
            "perturbed_decision_true_feasibility": feas.get("profile") or feas.get("nominal_profile"),
            "max_true_constraint_violation": to_jsonable(feas.get("V_max")), "min_true_constraint_violation": to_jsonable(feas.get("V_min")),
            "true_objective_regret": reg, "optimal_value_shift_between_models": js.get("optimal_value_shift"),
            "observed_hiGHS_decision_outcome": js.get("observed_outcome"),
            "v12_class": v12, "label": label, "clarification_required": clarification_required(v12),
            "tie_dependent": v12 in ("TIE_DEPENDENT", "CONSEQUENTIAL_MIXED"),
            "evidence": f"v1.2 evaluator over the perturbed optimal face; feasibility profile={feas.get('profile') or feas.get('nominal_profile')}, regret kind={reg.get('kind')}",
            "seconds": round(dt, 3)})
        ok = True
        for ch in sp["changes"]:
            ok &= any(q.value == Fraction(ch["stated_value"]) for q in ML.extract_quantities(clean[sp["conversation_id"]])) if "stated_value" in ch \
                else ML.stated_sense(clean[sp["conversation_id"]]) == ctx["gold_sense"]
        idr = evaluate(gm, gm, cfg)
        controls.append({"intervention_id": sp["intervention_id"], "clean_answer_values_equal_reference": ok, "identity_class": idr.get("consequence_class")})
        print(sp["intervention_id"], sp["category"][:8], v12, cert, round(dt, 2), flush=True)
    (OUT / "consequence_labels_300.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    (OUT / "clean_controls_300.json").write_text(json.dumps(controls, indent=1) + "\n")
    tol = cfg.tolerances
    (OUT / "solver_provenance.json").write_text(json.dumps({
        "solver": "HiGHS via SciPy optimize.milp (NumericBackend, Step 5B) + exact rational verification (ExactBackend) where supported",
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__},
        "parameters": {"mip_rel_gap": 0.0, "presolve": True, "time_limit_s": cfg.time_limit, "exact_mode": cfg.exact, "certify": cfg.certify,
                       "robustness_sweep_tolerance_multipliers": list(cfg.sweep)},
        "tolerances": {"tau_feas_scaled_violation": tol.tau_feas, "tau_int": tol.tau_int, "tau_opt_rel": tol.tau_opt_rel, "tau_R_rel": tol.tau_R_rel,
                       "band_factor": tol.band_factor, "eps_scale": tol.eps_scale},
        "random_seed": "not applicable (deterministic HiGHS; no randomisation used)",
        "status_handling": "timeouts / numerical errors are never treated as infeasible: they yield NOT_EVALUABLE/UNDETERMINED -> UNRESOLVED",
        "evaluator_sha256": {f: hashlib.sha256((I / "step5b/src/consequence" / f).read_bytes()).hexdigest() for f in ("evaluator.py", "backends.py", "model.py")},
        "total_seconds": round(sum(r.get("seconds", 0) for r in rows), 1)}, indent=1) + "\n")
    (OUT / "label_access_log.json").write_text(json.dumps({"blocked_patterns": BLOCK, "data_files_opened": sorted(set(OPENED))}, indent=1) + "\n")
    print(dict(collections.Counter(r["label"] for r in rows)))


if __name__ == "__main__":
    main()
