#!/usr/bin/env python3
"""Step 5B Task 2B — read-only real-model validation of the Task 2A evaluator on the 13 approved pilot problems.

Usage (all paths required, no defaults):
  python3 -I internal/step5b_task2b/run_real_model_validation.py \
      --gold external/nl4opt-competition/generation_data/train.jsonl \
      --domain-overrides internal/step4/config/domain_overrides.json

Reads only. Writes only internal/step5b_task2b/results/.
Corrupted models: NONE except identity copies (M~ = M*). No dialogues, no synthetic errors.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
STEP4 = IJCAI / "internal" / "step4"
STEP5B = IJCAI / "internal" / "step5b"
sys.path[:0] = [str(STEP5B / "src"), str(STEP4 / "src")]

import numpy  # noqa: E402
import scipy  # noqa: E402
from consequence import EvalConfig, ExactBackend, LinearModel, NumericBackend, evaluate  # noqa: E402
from consequence.backends import ExactUnsupported, _scaled_residual  # noqa: E402
from consequence.evaluator import to_jsonable  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402
from ir_to_milp import convert_record, load_split  # noqa: E402
from run_step4 import smoke_solve  # noqa: E402  (Step 4 solve helper; main() never called)

PILOT = [5, 33, 72, 282, 313, 377, 391, 616, 654, 43, 462, 251, 674]   # given by the Task 2B brief
EXPECTED_GOLD_SHA = "120ff6881c723296c458ef34f3840b5f14d174c6c30dd7002711f59e7e262380"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def references() -> dict:
    """Previously validated optima: Task 4 consolidated audit (9 rows) + Task 7A exact values (4 overrides)."""
    ref = {}
    t4 = json.loads((IJCAI / "step5a-task4-consolidated-audit.json").read_text())
    for p in t4["problems"]:
        ref[p["line"]] = {"value": p.get("objective_native"), "source": "step5a-task4-consolidated-audit.json",
                          "domain_at_source": p.get("integrality_mode_audit")}
    t7a = json.loads((IJCAI / "step5a-task7a-provenance-correction.json").read_text())
    for ln, o in t7a["results"]["objectives"].items():
        ref[int(ln)] = {"value": o["exact"], "source": "step5a-task7a-provenance-correction.json (approved override domain)",
                        "domain_at_source": "override"}
    return ref


def audit_formulations() -> dict:
    out = {}
    for name in ("step5a-task3-batch2-audit.json", "step5a-task3-batch3-audit.json", "step5a-task3-batch4-audit.json"):
        for p in json.loads((IJCAI / name).read_text())["problems"]:
            out[p["line"]] = p["converter_formulation"]
    return out


def as_num(v):
    if isinstance(v, str) and "/" in v:
        a, b = v.split("/")
        return Fraction(int(a), int(b))
    return Fraction(str(v)) if v is not None else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--domain-overrides", required=True, type=Path)
    args = ap.parse_args()
    gold_path, cfg_path = args.gold.resolve(), args.domain_overrides.resolve()

    gold_sha = sha(gold_path)
    overrides = load_overrides(cfg_path)
    rows = {ln: (h, rec) for ln, h, rec in load_split(gold_path, "train")}
    idx = {r["line"]: r for r in map(json.loads, (STEP4 / "results/conversion_index_train.jsonl").read_text().splitlines())}
    smoke_hist = {r["line"]: r for r in map(json.loads, (STEP4 / "results/smoke_solves.jsonl").read_text().splitlines())
                  if r["split"] == "train"}
    refs = references()
    audits = audit_formulations()
    spec = importlib.util.spec_from_file_location("frozen_step4", STEP4 / "ir_to_milp.py")
    frozen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = frozen
    spec.loader.exec_module(frozen)
    ov_by_line = {o.line: o for o in overrides.values()}

    per_problem = []
    warm = NumericBackend()
    warm.minimize(LinearModel.build([1], "maximize", [([1], "<=", 1)]).canonical_problem())  # import / JIT warm-up

    for ln in PILOT:
        h, rec = rows[ln]
        r = convert_record(rec, split="train", line=ln, hash_id=h, domain_overrides=overrides)
        fr = frozen.convert_record(rec, split="train", line=ln, hash_id=h)
        m = LinearModel.from_conversion(r)
        od = rec["obj_declaration"]
        ir_dir = str(od.get("direction", "")).lower()
        expected_sense = "maximize" if ir_dir.startswith("max") else "minimize"
        checks = {
            "hash_matches_step4_index": idx[ln]["hash_id"] == h,
            "var_order_equals_ir_vars": list(r.var_names) == list(rec["vars"]),
            "sense_matches_ir_direction": r.sense == expected_sense,
            "n_constraints_matches_step4": r.n_constraints == idx[ln]["n_constraints"],
            "const_types_match_step4": r.const_types == idx[ln]["const_types"],
            "structure_equals_frozen_step4": all(getattr(r, k) == getattr(fr, k) for k in
                                                 ("c", "A", "cons_lb", "cons_ub", "bounds_lb", "bounds_ub", "sense", "var_names")),
            "integrality_expected": (r.integrality == list(ov_by_line[ln].approved_integrality)) if ln in ov_by_line
            else (r.integrality == fr.integrality and r.integrality_mode == idx[ln]["integrality_mode"]),
            "override_applied_iff_approved": (r.integrality_mode or "").startswith("override_") == (ln in ov_by_line),
        }
        if ln in audits:
            a = audits[ln]
            checks["structure_equals_task3_audit"] = (r.c == a["c"] and r.A == a["A"] and r.cons_lb == a["cons_lb"]
                                                      and r.cons_ub == a["cons_ub"] and r.bounds_lb == a["bounds_lb"]
                                                      and r.bounds_ub == a["bounds_ub"])
        # ---- solve: Step 4 infrastructure + evaluator NumericBackend --------------------------
        t0 = time.perf_counter()
        s4 = smoke_solve(r, time_limit=10.0)
        t_s4 = time.perf_counter() - t0
        nb = NumericBackend()
        t0 = time.perf_counter()
        go = nb.minimize(m.canonical_problem())
        t_nb = time.perf_counter() - t0
        v_native = m.sigma * go.value if go.status == "OPTIMAL" else None
        resid = _scaled_residual(m.canonical_problem(), go.x) if go.x is not None else None
        intv = max((abs(x - round(x)) for x, i in zip(go.x, m.integrality) if i), default=0.0) if go.x else None
        # ---- exact reference where tractable ---------------------------------------------------
        exact = {"available": False}
        t0 = time.perf_counter()
        try:
            eo = ExactBackend(numeric_hint=NumericBackend()).minimize(m.canonical_problem())
            ev = m.exact().sigma * eo.value
            n_opt = len(eo.detail.get("optimal_points") or eo.detail.get("optimal_vertices") or [])
            exact = {"available": True, "status": eo.status, "value": ev, "method": eo.detail.get("method"),
                     "n_optimal_points_or_vertices": n_opt,
                     "optimal_rays": eo.detail.get("optimal_rays"),
                     "optimal_points": eo.detail.get("optimal_points") or eo.detail.get("optimal_vertices")}
        except ExactUnsupported as e:
            exact["reason"] = str(e)
        exact["runtime_s"] = time.perf_counter() - t0
        ref = refs[ln]
        refv = as_num(ref["value"])
        agree_ref = v_native is not None and abs(Fraction(repr(v_native)) - refv) <= Fraction(1, 10**6) * max(1, abs(refv))
        # ---- identity evaluation M~ = M* --------------------------------------------------------
        t0 = time.perf_counter()
        ident = evaluate(m, m, EvalConfig())                      # NUMERIC + EXACT where tractable
        t_id = time.perf_counter() - t0
        t0 = time.perf_counter()
        ident_num = evaluate(m, m, EvalConfig(exact="off"))       # NUMERIC only (the 200-problem default)
        t_idn = time.perf_counter() - t0
        def summarise(e):
            reg = e.get("regret", {})
            rel = e.get("feasible_set_relation") or {}
            return {
                "mode_used": e.get("mode_used"), "class": e.get("consequence_class"),
                "certainty": e.get("certainty_status"), "certainty_reasons": e.get("certainty_reasons"),
                "relation": rel.get("relation"), "relation_mode": rel.get("mode"),
                "profile": (e.get("feasibility") or {}).get("profile"),
                "V_min": (e.get("feasibility") or {}).get("V_min"), "V_max": (e.get("feasibility") or {}).get("V_max"),
                "regret_kind": reg.get("kind"), "R_min": reg.get("R_min"), "R_max": reg.get("R_max"),
                "R_max_raw": reg.get("R_max_raw"), "optimal_value_shift": e.get("optimal_value_shift"),
                "O_cons": e["oracles"]["O_cons"]["recommendation"], "O_obs": e["oracles"]["O_obs"]["recommendation"],
                "sweep": e.get("robustness_sweep"), "disagreements": e.get("disagreements"),
                "exact_unavailable": e.get("exact_unavailable"), "violations": (e.get("consistency_checks") or {}).get("violations"),
            }
        per_problem.append({
            "line": ln, "hash_id": h, "n_vars": m.n, "n_rows": len(m.A), "sense": m.sense,
            "integrality": list(m.integrality), "integrality_mode": r.integrality_mode,
            "var_names": list(m.var_names or []), "bounds_lb": list(m.lb), "bounds_ub": list(m.ub),
            "structure_checks": checks,
            "step4_smoke": {"status": s4.get("solve_status"), "objective": s4.get("fun_native_sense"), "x": s4.get("x"),
                            "runtime_s": t_s4, "historical_objective": smoke_hist.get(ln, {}).get("fun_native_sense")},
            "evaluator_numeric": {"status": go.status, "objective": v_native, "x": go.x, "scaled_residual": resid,
                                  "integrality_violation": intv, "highs_status": go.detail.get("highs_status"),
                                  "runtime_s": t_nb},
            "exact": exact,
            "reference": {**ref, "agrees_with_numeric": agree_ref,
                          "agrees_with_exact": (exact.get("value") == refv) if exact.get("available") else None},
            "identity": {**summarise(ident), "runtime_s": t_id},
            "identity_numeric_only": {**summarise(ident_num), "runtime_s": t_idn},
        })
        print(f"{ln:>4} sense={m.sense[:3]} n={m.n} int={sum(m.integrality)} | step4={s4.get('fun_native_sense')} "
              f"eval={v_native} exact={exact.get('value')} ref={ref['value']} ok={agree_ref} | "
              f"identity={per_problem[-1]['identity']['class']}/{per_problem[-1]['identity']['relation']}/"
              f"{per_problem[-1]['identity']['certainty']} | num-only={per_problem[-1]['identity_numeric_only']['class']}/"
              f"{per_problem[-1]['identity_numeric_only']['certainty']} | checks={all(checks.values())}")

    out = {
        "task": "Step 5B Task 2B — real-model validation (read-only)", "date": "2026-11-06",
        "pilot_lines": PILOT,
        "gold": {"path": str(gold_path.relative_to(IJCAI)), "sha256": gold_sha, "expected_sha256": EXPECTED_GOLD_SHA,
                 "sha_ok": gold_sha == EXPECTED_GOLD_SHA},
        "overrides": {"path": str(cfg_path.relative_to(IJCAI)), "sha256": sha(cfg_path)},
        "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform()},
        "evaluator_sha256": {p.name: sha(p) for p in sorted((STEP5B / "src/consequence").glob("*.py"))},
        "per_problem": per_problem,
    }
    res = HERE / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "real_model_validation.json").write_text(json.dumps(to_jsonable(out), indent=1, default=str) + "\n")
    print("wrote", res / "real_model_validation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
