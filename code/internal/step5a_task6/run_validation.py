#!/usr/bin/env python3
"""Step 5A Task 6 — validate the four audited domain overrides.

Reads (read-only): internal/step4/config/domain_overrides.json,
                   internal/step4/tests/fixtures/gold_subset_train.jsonl (+ manifest),
                   internal/step4/results/{smoke_solves,conversion_index_train}.jsonl,
                   internal/step4/ir_to_milp.py (frozen Step 4 snapshot, for comparison).
Writes ONLY:       internal/step5a_task6/results/
No LLM, no regret, no conversations.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP4 = HERE.parent / "step4"
sys.path[:0] = [str(STEP4 / "src"), str(STEP4 / "tests")]

import numpy  # noqa: E402
import scipy  # noqa: E402
from conftest import load_fixture  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402
from exact_reference import ilp_optimal_set, is_feasible_float, lp_optimal_vertices  # noqa: E402
from ir_to_milp import convert_record  # noqa: E402
from run_step4 import smoke_solve  # noqa: E402

CONFIG = STEP4 / "config" / "domain_overrides.json"
OUT = HERE / "results"
N_REPEATS = 5
TIME_LIMIT = 10.0
EXPECTED = {43: "540000", 462: "260000", 251: "60/11", 674: "360/29"}
STRUCT = ("sense", "c", "A", "cons_lb", "cons_ub", "bounds_lb", "bounds_ub", "var_names", "n_constraints")
PROTECTED = [STEP4 / "ir_to_milp.py", STEP4 / "src" / "run_step4.py",
             *sorted((STEP4 / "results").glob("*")), *sorted((STEP4 / "reports").glob("*"))]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact(r, integer: bool):
    if integer:
        obj, opt = ilp_optimal_set(r.c, r.A, r.cons_lb, r.cons_ub, r.sense)
        return obj, [list(p) for p in opt]
    obj, opt = lp_optimal_vertices(r.c, r.A, r.cons_lb, r.cons_ub, r.sense)
    return obj, [[str(v) for v in p] for p in opt]


def main() -> None:
    before = {str(p.relative_to(STEP4)): sha(p) for p in PROTECTED}
    spec = importlib.util.spec_from_file_location("frozen_step4", STEP4 / "ir_to_milp.py")
    frozen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = frozen
    spec.loader.exec_module(frozen)

    overrides = load_overrides(CONFIG)
    by_line = {ov.line: ov for ov in overrides.values()}
    smoke = {d["line"]: d for d in map(json.loads, open(STEP4 / "results/smoke_solves.jsonl")) if d["split"] == "train"}
    index = {d["line"]: d for d in map(json.loads, open(STEP4 / "results/conversion_index_train.jsonl"))}

    override_rows, other_rows = [], []
    for line, h, rec in load_fixture():
        base = convert_record(rec, split="train", line=line, hash_id=h)
        new = convert_record(rec, split="train", line=line, hash_id=h, domain_overrides=overrides)
        frz = frozen.convert_record(rec, split="train", line=line, hash_id=h)
        if line not in by_line:
            s = smoke_solve(new, time_limit=TIME_LIMIT)
            old = smoke[line]
            other_rows.append({
                "line": line, "hash_id": h,
                "identical_to_frozen_converter": asdict(new) == asdict(frz),
                "integrality_mode": new.integrality_mode,
                "matches_step4_index": new.integrality_mode == index[line]["integrality_mode"] and new.notes == index[line]["notes"],
                "solve_status": s["solve_status"], "step4_solve_status": old["solve_status"],
                "objective": s.get("fun_native_sense"), "step4_objective": old.get("fun_native_sense"),
                "objective_matches_step4": (s.get("fun_native_sense") == old.get("fun_native_sense")) or (
                    s.get("fun_native_sense") is not None and old.get("fun_native_sense") is not None
                    and abs(s["fun_native_sense"] - old["fun_native_sense"]) <= 1e-9 * max(1, abs(old["fun_native_sense"]))),
                "x": s.get("x"), "step4_x": old.get("x"),
            })
            continue

        ov = by_line[line]
        integer = ov.approved_domain == "integer"
        solves = [smoke_solve(convert_record(rec, split="train", line=line, hash_id=h,
                                             domain_overrides=load_overrides(CONFIG)), time_limit=TIME_LIMIT)
                  for _ in range(N_REPEATS)]
        objs = [s["fun_native_sense"] for s in solves]
        xs = [s["x"] for s in solves]
        ex_obj, ex_opt = exact(new, integer)
        orig_obj, orig_opt = exact(base, not integer)
        base_solve = smoke_solve(base, time_limit=TIME_LIMIT)
        override_rows.append({
            "line": line, "hash_id": h, "split": "train",
            "approved_domain": ov.approved_domain,
            "original_integrality": base.integrality, "original_mode": base.integrality_mode,
            "applied_integrality": new.integrality, "applied_mode": new.integrality_mode,
            "solver_integrality_vector": [int(v) for v in new.to_milp_kwargs()["integrality"]],
            "default_path_identical_to_frozen": asdict(base) == asdict(frz),
            "structure_unchanged": {k: getattr(base, k) == getattr(new, k) for k in STRUCT},
            "changed_fields": sorted(k for k in asdict(base) if asdict(base)[k] != asdict(new)[k]),
            "formulation": {k: getattr(new, k) for k in ("sense", "c", "A", "cons_lb", "cons_ub", "bounds_lb", "bounds_ub")},
            "highs": {"status": solves[0]["solve_status"], "objective": objs[0], "x": xs[0],
                      "repeat_objectives": objs, "repeat_x": xs,
                      "objectives_identical": len(set(objs)) == 1, "x_identical": all(x == xs[0] for x in xs)},
            "x_feasible": all(is_feasible_float(x, new.A, new.cons_lb, new.cons_ub, new.bounds_lb, new.bounds_ub) for x in xs),
            "exact": {"objective": str(ex_obj), "objective_float": float(ex_obj), "optimal_set": ex_opt,
                      "optimal_set_size": len(ex_opt), "unique": len(ex_opt) == 1},
            "expected_objective": EXPECTED[line],
            "matches_expected": str(ex_obj) == EXPECTED[line] and abs(objs[0] - float(ex_obj)) <= 1e-9 * abs(float(ex_obj)),
            "original_domain_reference": {"domain": base.integrality_mode, "highs_objective": base_solve.get("fun_native_sense"),
                                          "highs_x": base_solve.get("x"), "exact_objective": str(orig_obj),
                                          "exact_optimal_set": orig_opt, "step4_recorded_objective": smoke[line]["fun_native_sense"],
                                          "step4_recorded_x": smoke[line]["x"]},
        })

    after = {str(p.relative_to(STEP4)): sha(p) for p in PROTECTED}
    summary = {
        "task": "Step 5A Task 6 — domain override validation",
        "date": "2026-11-06",
        "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform(), "time_limit_s": TIME_LIMIT, "repeats": N_REPEATS},
        "config": {"path": str(CONFIG.relative_to(HERE.parent.parent)), "sha256": sha(CONFIG)},
        "converter_src_sha256": sha(STEP4 / "src/ir_to_milp.py"),
        "domain_overrides_module_sha256": sha(STEP4 / "src/domain_overrides.py"),
        "fixture_sha256": sha(STEP4 / "tests/fixtures/gold_subset_train.jsonl"),
        "protected_step4_files": {"before": before, "after": after, "unchanged": before == after},
        "overrides": override_rows,
        "non_overridden": other_rows,
        "checks": {
            "all_overrides_applied": all(r["applied_integrality"] == r["solver_integrality_vector"] for r in override_rows),
            "all_expected_objectives": all(r["matches_expected"] for r in override_rows),
            "all_structure_unchanged": all(all(r["structure_unchanged"].values()) for r in override_rows),
            "only_integrality_fields_changed": all(set(r["changed_fields"]) <= {"integrality", "integrality_mode", "integrality_rationale", "notes"} for r in override_rows),
            "all_repeat_objectives_identical": all(r["highs"]["objectives_identical"] for r in override_rows),
            "non_overridden_identical_to_frozen": all(r["identical_to_frozen_converter"] for r in other_rows),
            "non_overridden_match_step4": all(r["matches_step4_index"] and r["objective_matches_step4"]
                                              and r["solve_status"] == r["step4_solve_status"] for r in other_rows),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "domain_override_validation.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    with open(OUT / "override_solves.jsonl", "w") as f:
        for r in override_rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(summary["checks"], indent=1))
    print("protected unchanged:", summary["protected_step4_files"]["unchanged"])
    for r in override_rows:
        print(r["line"], r["approved_domain"], r["highs"]["objective"], r["exact"]["objective"], r["exact"]["optimal_set"],
              "| orig", r["original_domain_reference"]["exact_objective"], r["original_domain_reference"]["highs_x"],
              "step4 x", r["original_domain_reference"]["step4_recorded_x"])


if __name__ == "__main__":
    main()
