#!/usr/bin/env python3
"""Stage 4 — mathematical consequence experiment with the unchanged Step 5B Task 2A evaluator (protocol v1.2).
Refuses to run unless the frozen dataset hashes match. Also runs clean-control identity checks.

Run: python3 -I -B s4_consequences.py
"""

from __future__ import annotations

import collections
import hashlib
import json
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import (EvalConfig, LinearModel, ML, NumericBackend, convert, dump, dump_jsonl, evaluate, gold_context,  # noqa: E402
                   lib6, load_jsonl, set_token, sha_file)
from consequence.evaluator import to_jsonable  # noqa: E402
import numpy  # noqa: E402
import scipy  # noqa: E402

CONSEQUENTIAL = {"CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_MIXED", "CONSEQUENTIAL_INFEASIBLE"}


def check_freeze():
    man = json.loads((HERE / "injection_dataset_freeze_manifest.json").read_text())
    bad = [f for f, h in man["files"].items() if sha_file(HERE / f) != h]
    if bad:
        raise SystemExit(f"frozen files changed: {bad}")
    return man


def model_digest(m: LinearModel) -> str:
    return hashlib.sha256(json.dumps(to_jsonable({"c": m.c, "sense": m.sense, "A": m.A, "rl": m.row_lb, "ru": m.row_ub,
                                                  "lb": m.lb, "ub": m.ub, "int": m.integrality}), sort_keys=True).encode()).hexdigest()


def main():
    check_freeze()
    sel = {s["conversation_id"]: s for s in load_jsonl(HERE / "selected_conversations.jsonl")}
    specs = load_jsonl(HERE / "injection_specifications.jsonl")
    clean = {r["conversation_id"]: r for r in load_jsonl(HERE / "clean_control_conversations.jsonl")}
    cfg = EvalConfig()
    corr_rows, solve_rows, label_rows, control_rows = [], [], [], []
    for sp in specs:
        s = sel[sp["conversation_id"]]
        ctx = gold_context(s["gold_problem"])
        gold = ctx["model"]
        occ = {o.occ_id: o for o in ctx["occ"]}
        rec = ctx["rec"]
        for ch in sp["changes"]:
            rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
        conv = convert(rec, s["gold_problem"]["split"], s["gold_problem"]["line"], ctx["hash"])
        corr = LinearModel.from_conversion(conv)
        t0 = time.time()
        res = evaluate(gold, corr, cfg)
        dt = time.time() - t0
        js = to_jsonable(res)
        cls = res.get("consequence_class", "UNDETERMINED")
        corr_rows.append({"intervention_id": sp["intervention_id"], "category": sp["category"],
                          "ir_token_changes": [{"occ_id": c["occ_id"], "gold_raw": c.get("gold_raw"), "new_raw": c["new_ir_raw"]} for c in sp["changes"]],
                          "gold_model_sha256": model_digest(gold), "corrupted_model_sha256": model_digest(corr),
                          "corrupted_model": to_jsonable({"c": corr.c, "sense": corr.sense, "A": corr.A, "row_lb": corr.row_lb,
                                                          "row_ub": corr.row_ub, "lb": corr.lb, "ub": corr.ub, "integrality": corr.integrality})})
        solve_rows.append({"intervention_id": sp["intervention_id"], "mode_used": res.get("mode_used"),
                           "gold": js.get("gold"), "corrupted_status": res.get("corrupted_status"),
                           "numeric_class": (res.get("numeric") or {}).get("class"),
                           "exact_class": (res.get("exact") or {}).get("class") if res.get("exact") else None,
                           "exact_unavailable": res.get("exact_unavailable"), "robustness_sweep": res.get("robustness_sweep"),
                           "disagreements": js.get("disagreements"), "seconds": round(dt, 3)})
        reg = js.get("regret") or {}
        label_rows.append({"intervention_id": sp["intervention_id"], "conversation_id": sp["conversation_id"], "problem_id": sp["problem_id"],
                           "category": sp["category"], "nominal_family": sp["nominal_family"],
                           "max_abs_relative_change": max((abs(c["relative_change"]) for c in sp["changes"] if "relative_change" in c), default=None),
                           "integer_model": sp["integer_model"], "protocol_scope": sp["protocol_scope"],
                           "consequence_class": cls, "certainty_status": res.get("certainty_status"),
                           "not_evaluable_reason": res.get("not_evaluable_reason") or res.get("reason"),
                           "consequential": cls in CONSEQUENTIAL, "feasibility_profile": (res.get("feasibility") or {}).get("profile"),
                           "regret": reg, "optimal_value_shift": js.get("optimal_value_shift"),
                           "feasible_set_relation": (js.get("feasible_set_relation") or {}).get("relation") if isinstance(js.get("feasible_set_relation"), dict) else js.get("feasible_set_relation"),
                           "observed_outcome": js.get("observed_outcome"), "O_cons": ((res.get("oracles") or {}).get("O_cons") or {}).get("recommendation"),
                           "O_theta_default": ((res.get("oracles") or {}).get("O_theta") or {}).get("grid", {}).get("theta_R=0.01,theta_V=0.0"),
                           "breakpoints": js.get("breakpoints")})
        # clean control: the clean answer's values equal the gold values, and gold vs gold is HARMLESS
        cr = clean[sp["conversation_id"]]
        ok_vals = True
        for ch in sp["changes"]:
            if "stated_value" in ch:
                ok_vals &= any(q.value == Fraction(ch["stated_value"]) for q in ML.extract_quantities(cr["answer"]))
            else:
                ok_vals &= ML.stated_sense(cr["answer"]) == ctx["gold_sense"]
        idres = evaluate(gold, gold, cfg)          # same configuration as the experiment
        control_rows.append({"intervention_id": sp["intervention_id"], "clean_answer_values_equal_gold": ok_vals,
                             "identity_class": idres.get("consequence_class"), "identity_status": idres.get("certainty_status")})
        print(sp["intervention_id"], sp["category"][:8], cls, res.get("certainty_status"), round(dt, 2), flush=True)
    dump_jsonl("corrupted_models.jsonl", corr_rows)
    dump_jsonl("solver_execution_results.jsonl", solve_rows)
    dump_jsonl("consequence_labels.jsonl", label_rows)
    dist = collections.Counter(r["consequence_class"] for r in label_rows)
    dump("consequence_validation.json", {
        "protocol": "Step 5B v1.2 evaluator, unchanged (internal/step5b/src/consequence)",
        "evaluator_sha256": {f: sha_file(Path(__file__).resolve().parents[1] / "step5b/src/consequence" / f) for f in ("evaluator.py", "backends.py", "model.py")},
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                     "solver": "HiGHS via scipy.optimize (milp/linprog) in NumericBackend; ExactBackend rational verification where supported"},
        "config": to_jsonable(cfg.__dict__),
        "class_distribution": dict(dist),
        "certainty_distribution": dict(collections.Counter(r["certainty_status"] for r in label_rows)),
        "clean_controls": {"n": len(control_rows), "values_equal_gold": sum(r["clean_answer_values_equal_gold"] for r in control_rows),
                           "identity_harmless": sum(r["identity_class"] == "HARMLESS" for r in control_rows), "rows": control_rows},
        "numeric_exact_disagreements": [r["intervention_id"] for r in solve_rows if r["disagreements"]],
        "sweep_unstable": [r["intervention_id"] for r in solve_rows if r["robustness_sweep"] and len(set(r["robustness_sweep"].values())) > 1]})
    print(dict(dist))


if __name__ == "__main__":
    main()
