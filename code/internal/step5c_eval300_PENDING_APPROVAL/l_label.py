#!/usr/bin/env python3
"""Offline consequence labelling of the 300 perturbations (EVALUATOR SIDE), identical procedure to Task 1
s4_consequences.py: unchanged Step 5B v1.2 evaluator, default EvalConfig, gold model vs perturbed model, plus clean-control
identity checks. REFUSES to run unless the policy predictions were frozen first (predictions_freeze_manifest_300.json)
and every earlier freeze is intact. Writes evaluator_only/consequence_labels.jsonl (+ solver results, validation).
Run: python3 -I -B l_label.py
"""

import collections
import hashlib
import json
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
T1 = I / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(T1))
from lib_c import EvalConfig, LinearModel, ML, convert, evaluate, gold_context, set_token  # noqa: E402
from consequence.evaluator import to_jsonable  # noqa: E402
import numpy  # noqa: E402
import scipy  # noqa: E402

CONSEQUENTIAL = {"CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_MIXED", "CONSEQUENTIAL_INFEASIBLE"}
EO = HERE / "evaluator_only"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    for man in ("injection_dataset_freeze_manifest_300.json", "upstream_freeze_manifest_300.json", "predictions_freeze_manifest_300.json"):
        m = json.loads((HERE / man).read_text())
        bad = [f for f, h in m["files"].items() if sha(HERE / f) != h]
        if bad:
            raise SystemExit(f"{man}: frozen files changed {bad[:3]}")
    gp = {s["problem_id"]: s["gold_problem"] for f in ("selected_300.jsonl", "reserve_300.jsonl") for s in jl(EO / f)}
    specs = jl(EO / "injection_specifications_300.jsonl")
    clean = {r["conversation_id"]: r for r in jl(HERE / "clean_control_conversations.jsonl")}
    cfg = EvalConfig()
    labels, solves, controls = [], [], []
    for sp in specs:
        g = gp[sp["problem_id"]]
        ctx = gold_context(g)
        gold = ctx["model"]
        occ = {o.occ_id: o for o in ctx["occ"]}
        rec = ctx["rec"]
        for ch in sp["changes"]:
            rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
        corr = LinearModel.from_conversion(convert(rec, g["split"], g["line"], ctx["hash"]))
        t0 = time.time()
        res = evaluate(gold, corr, cfg)
        dt = time.time() - t0
        js = to_jsonable(res)
        cls = res.get("consequence_class", "UNDETERMINED")
        solves.append({"intervention_id": sp["intervention_id"], "mode_used": res.get("mode_used"), "corrupted_status": res.get("corrupted_status"),
                       "numeric_class": (res.get("numeric") or {}).get("class"), "exact_class": (res.get("exact") or {}).get("class") if res.get("exact") else None,
                       "exact_unavailable": res.get("exact_unavailable"), "robustness_sweep": res.get("robustness_sweep"),
                       "disagreements": js.get("disagreements"), "seconds": round(dt, 3)})
        labels.append({"intervention_id": sp["intervention_id"], "conversation_id": sp["conversation_id"], "problem_id": sp["problem_id"],
                       "category": sp["category"], "nominal_family": sp["nominal_family"],
                       "max_abs_relative_change": max((abs(c["relative_change"]) for c in sp["changes"] if "relative_change" in c), default=None),
                       "integer_model": sp["integer_model"], "protocol_scope": sp["protocol_scope"], "consequence_class": cls,
                       "certainty_status": res.get("certainty_status"), "not_evaluable_reason": res.get("not_evaluable_reason") or res.get("reason"),
                       "consequential": cls in CONSEQUENTIAL, "feasibility_profile": (res.get("feasibility") or {}).get("profile"),
                       "regret": js.get("regret") or {}, "optimal_value_shift": js.get("optimal_value_shift")})
        cr = clean[sp["conversation_id"]]
        ok = True
        for ch in sp["changes"]:
            ok &= any(q.value == Fraction(ch["stated_value"]) for q in ML.extract_quantities(cr["answer"])) if "stated_value" in ch \
                else ML.stated_sense(cr["answer"]) == ctx["gold_sense"]
        idr = evaluate(gold, gold, cfg)
        controls.append({"intervention_id": sp["intervention_id"], "clean_answer_values_equal_gold": ok, "identity_class": idr.get("consequence_class")})
    w = lambda p, rows: p.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))  # noqa: E731
    w(EO / "consequence_labels.jsonl", labels)
    w(EO / "solver_execution_results_300.jsonl", solves)
    dist = collections.Counter(r["consequence_class"] for r in labels)
    (EO / "consequence_validation_300.json").write_text(json.dumps({
        "protocol": "Step 5B v1.2 evaluator, unchanged; identical procedure to Task 1 s4_consequences.py",
        "evaluator_sha256": {f: sha(I / "step5b/src/consequence" / f) for f in ("evaluator.py", "backends.py", "model.py")},
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__},
        "labelled_after_predictions_frozen": True, "class_distribution": dict(dist),
        "class_distribution_strict_v12": dict(collections.Counter(r["consequence_class"] for r in labels if r["category"] != "MULTI_PARAMETER")),
        "certainty_distribution": dict(collections.Counter(r["certainty_status"] for r in labels)),
        "clean_controls": {"n": len(controls), "values_equal_gold": sum(c["clean_answer_values_equal_gold"] for c in controls),
                           "identity_harmless": sum(c["identity_class"] == "HARMLESS" for c in controls)},
        "numeric_exact_disagreements": [r["intervention_id"] for r in solves if r["disagreements"]],
        "total_seconds": round(sum(r["seconds"] for r in solves), 1)}, indent=1) + "\n")
    print(dict(dist))


if __name__ == "__main__":
    main()
