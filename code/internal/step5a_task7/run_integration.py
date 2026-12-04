#!/usr/bin/env python3
"""Step 5A Task 7 — full-split integration of the four audited domain overrides.

Usage (both paths REQUIRED; no defaults, no hidden fallback):
  python3 -I internal/step5a_task7/run_integration.py \
      --gold external/nl4opt-competition/generation_data \
      --domain-overrides internal/step4/config/domain_overrides.json

Reads only. Writes only internal/step5a_task7/results/.
Does not import or modify run_step4.main(); historical Step 4 outputs are checksummed
before and after. Re-solves ONLY the overridden problems. No LLM, regret, or conversations.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
STEP4 = IJCAI / "internal" / "step4"
sys.path[:0] = [str(STEP4 / "src"), str(STEP4 / "tests")]

import numpy  # noqa: E402
import scipy  # noqa: E402
from domain_overrides import DomainOverrideError, load_overrides  # noqa: E402
from exact_reference import ilp_optimal_set, is_feasible_float, lp_optimal_vertices  # noqa: E402
from ir_to_milp import convert_split, load_split  # noqa: E402
from run_step4 import smoke_solve  # noqa: E402  (solve helper only; main() never called)

OUT = HERE / "results"
EXPECTED = {43: F(540000), 462: F(260000), 251: F(60, 11), 674: F(360, 29)}
INDEX_FIELDS = ("hash_id", "status", "error", "n_vars", "sense", "obj_type",
                "integrality_mode", "n_constraints", "const_types", "notes")
STRUCT_FIELDS = ("split", "line", "hash_id", "status", "error", "n_vars", "var_names", "sense", "obj_type",
                 "const_types", "n_constraints", "n_bound_constraints", "c", "A", "cons_lb", "cons_ub",
                 "bounds_lb", "bounds_ub")
OVERRIDE_MUTABLE = {"integrality", "integrality_mode", "integrality_rationale", "notes"}
REPEATS = 3
TIME_LIMIT = 10.0


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def check(checks, cid, desc, ok, detail):
    checks.append({"id": cid, "check": desc, "result": "PASS" if ok else "FAIL", "detail": detail})
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, type=Path, help="dir with official {train,dev,test}.jsonl")
    ap.add_argument("--domain-overrides", required=True, type=Path)
    args = ap.parse_args()
    gold = args.gold.resolve()
    cfg_path = args.domain_overrides.resolve()

    protected = [STEP4 / "ir_to_milp.py", STEP4 / "src" / "run_step4.py",
                 *sorted((STEP4 / "results").glob("*")), *sorted((STEP4 / "reports").glob("*"))]
    before = {str(p.relative_to(IJCAI)): sha(p) for p in protected}
    gold_files = {s: gold / f"{s}.jsonl" for s in ("train", "dev", "test")}
    gold_sha_before = {s: sha(p) for s, p in gold_files.items()}

    spec = importlib.util.spec_from_file_location("ir_to_milp_frozen_step4", STEP4 / "ir_to_milp.py")
    frozen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = frozen
    spec.loader.exec_module(frozen)

    hist_index = {r["line"]: r for r in jl(STEP4 / "results" / "conversion_index_train.jsonl")}
    hist_summary = json.loads((STEP4 / "results" / "step4_summary.json").read_text())
    hist_smoke = {r["line"]: r for r in jl(STEP4 / "results" / "smoke_solves.jsonl") if r["split"] == "train"}

    checks: list = []
    train_path = gold_files["train"]

    # ------------------------------------------------------------------ G0 provenance gate
    rows = load_split(train_path, "train")
    hashes = [h for _, h, _ in rows]
    g = check(checks, "G0.1", "Official train.jsonl present with 713 records",
              len(rows) == 713 == hist_summary["splits"]["train"]["n"], {"n_records": len(rows), "path": str(train_path)})
    hash_mism = [ln for ln, h, _ in rows if hist_index.get(ln, {}).get("hash_id") != h]
    g &= check(checks, "G0.2", "Per-line hash_id equals historical Step 4 index (713/713)",
               not hash_mism and len(hist_index) == len(rows), {"mismatched_lines": hash_mism})
    frozen_res = frozen.convert_split(train_path, "train")
    idx_mism = [r.line for r in frozen_res
                if any(getattr(r, f) != hist_index[r.line][f] for f in INDEX_FIELDS)]
    g &= check(checks, "G0.3", "Frozen Step 4 converter on this clone reproduces historical conversion index for every record",
               not idx_mism, {"fields": list(INDEX_FIELDS), "mismatched_lines": idx_mism})
    # G0.4 (tightened in Task 7A): EXACT record equality, byte-identical lines, all keys.
    # The Task 7 version compared only keys the fixture carried and so could not detect
    # missing top-level keys; that version FAILED on 5 rows (historical finding, see 7A report).
    fx_path = STEP4 / "tests/fixtures/gold_subset_train.jsonl"
    fx_manifest = json.loads((STEP4 / "tests/fixtures/gold_subset_train.manifest.json").read_text())
    fx_raw = fx_path.read_bytes().split(b"\n")
    if fx_raw and fx_raw[-1] == b"":
        fx_raw = fx_raw[:-1]
    fx_lines = fx_manifest["line_order"]
    gold_raw = train_path.read_bytes().split(b"\n")
    by_line = {ln: (h, rec) for ln, h, rec in rows}
    fx_diff, fx_detail = [], {}
    for ln, line in zip(fx_lines, fx_raw):
        (h, rec), = json.loads(line).items()
        oh, orec = by_line[ln]
        d = {"byte_identical": line == gold_raw[ln - 1], "hash_equal": h == oh, "record_equal": rec == orec,
             "key_order_equal": list(rec) == list(orec),
             "missing_keys": sorted(set(orec) - set(rec)), "extra_keys": sorted(set(rec) - set(orec)),
             "constraint_direction_keys": [sum("direction" in c for c in rec.get("const_declarations", [])),
                                           sum("direction" in c for c in orec.get("const_declarations", []))]}
        fx_detail[ln] = d
        if not (d["byte_identical"] and d["hash_equal"] and d["record_equal"] and d["key_order_equal"]):
            fx_diff.append(ln)
    check(checks, "G0.4", "Task 6 test fixture: all 15 records exactly equal official records (byte-identical lines, all keys and values)",
          not fx_diff and len(fx_raw) == len(fx_lines) == 15,
          {"mismatched_lines": fx_diff, "n_records": len(fx_raw), "per_line": fx_detail})
    check(checks, "G0.4c", "Fixture manifest checksum and source match the files on disk",
          fx_manifest.get("fixture_sha256") == sha(fx_path)
          and fx_manifest.get("source", {}).get("sha256") == sha(train_path),
          {"manifest_fixture_sha256": fx_manifest.get("fixture_sha256"), "actual_fixture_sha256": sha(fx_path),
           "manifest_source_sha256": fx_manifest.get("source", {}).get("sha256"), "actual_source_sha256": sha(train_path)})
    # Diagnostic (kept from Task 7): any remaining fixture difference must not change conversion.
    diag = {}
    for ln, line in zip(fx_lines, fx_raw):
        (h, rec), = json.loads(line).items()
        diag[ln] = asdict(frozen.convert_record(rec, split="train", line=ln, hash_id=h)) == \
            asdict(frozen.convert_record(by_line[ln][1], split="train", line=ln, hash_id=h))
    check(checks, "G0.4b", "Diagnostic: frozen converter output on each fixture record equals output on its official record",
          all(diag.values()), {"per_line_conversion_identical": diag, "n_records_with_differences": len(fx_diff)})
    if not g:
        print("PROVENANCE GATE FAILED — integration not run")
        _write(OUT, {"provenance_gate": "FAIL", "checks": checks}, [])
        return 2

    # ------------------------------------------------------------------ integration
    try:
        overrides = load_overrides(cfg_path)
        cfg_ok = True
        cfg_err = None
    except DomainOverrideError as e:
        overrides, cfg_ok, cfg_err = {}, False, str(e)
    check(checks, "C1", "Approved override configuration loads (4 entries, schema valid)",
          cfg_ok and len(overrides) == 4, {"path": str(cfg_path.relative_to(IJCAI)), "sha256": sha(cfg_path), "error": cfg_err})

    try:
        new_res = convert_split(train_path, "train", domain_overrides=overrides)
        unknown_err = None
    except DomainOverrideError as e:
        new_res, unknown_err = [], str(e)
    check(checks, "C2", "convert_split(..., domain_overrides=...) completes on full train split with no unknown override targets",
          unknown_err is None and len(new_res) == 713, {"error": unknown_err, "n": len(new_res)})

    frozen_by_line = {r.line: r for r in frozen_res}
    overridden = [r for r in new_res if (r.integrality_mode or "").startswith("override_")]
    cfg_targets = sorted((ov.line, ov.hash_id) for ov in overrides.values())
    got_targets = sorted((r.line, r.hash_id) for r in overridden)
    check(checks, "C3", "Exactly the four approved problems receive overrides",
          got_targets == cfg_targets and len(overridden) == 4,
          {"expected": cfg_targets, "overridden": got_targets})

    hash_counts = Counter(hashes)
    dup_hashes = {h: c for h, c in hash_counts.items() if c > 1}
    match_detail = []
    for ov in overrides.values():
        hits = [ln for ln, h, _ in rows if h == ov.hash_id]
        match_detail.append({"hash_id": ov.hash_id, "split": ov.split, "config_line": ov.line, "lines_with_hash": hits})
    check(checks, "C4", "Each override matched by (split, stable hash): split=train, hash occurs exactly once, at the recorded line",
          all(m["split"] == "train" and m["lines_with_hash"] == [m["config_line"]] for m in match_detail),
          {"matches": match_detail})
    check(checks, "C5", "No missing or duplicate override targets (config keys unique; target hashes unique in split)",
          len(overrides) == len({(o.split, o.hash_id) for o in overrides.values()}) == 4
          and all(hash_counts[o.hash_id] == 1 for o in overrides.values()),
          {"duplicate_hashes_anywhere_in_train": dup_hashes,
           "note": "duplicates elsewhere in the split (if any) do not affect override keys"})

    applied = []
    for r in overridden:
        ov = overrides[("train", r.hash_id)]
        applied.append({"line": r.line, "hash_id": r.hash_id, "approved": list(ov.approved_integrality),
                        "result_integrality": r.integrality,
                        "solver_integrality": [int(v) for v in r.to_milp_kwargs()["integrality"]],
                        "original": frozen_by_line[r.line].integrality, "mode": r.integrality_mode})
    check(checks, "C6", "Approved integrality vectors applied (result and solver kwargs)",
          len(applied) == 4 and all(a["approved"] == a["result_integrality"] == a["solver_integrality"] for a in applied),
          {"applied": applied})

    ov_lines = {ln for ln, _ in cfg_targets}
    non_ov_diff = [r.line for r in new_res if r.line not in ov_lines and asdict(r) != asdict(frozen_by_line[r.line])]
    check(checks, "C7", "All 709 non-overridden records identical to frozen Step 4 converter (full ConversionResult)",
          not non_ov_diff and len(new_res) - len(ov_lines) == 709, {"n_compared": len(new_res) - len(ov_lines), "differing_lines": non_ov_diff})
    non_ov_idx = [r.line for r in new_res if r.line not in ov_lines
                  and any(getattr(r, f) != hist_index[r.line][f] for f in INDEX_FIELDS)]
    check(checks, "C8", "All 709 non-overridden records match historical Step 4 conversion_index_train.jsonl",
          not non_ov_idx, {"differing_lines": non_ov_idx})

    struct_diff = {}
    for r in new_res:
        a, b = asdict(r), asdict(frozen_by_line[r.line])
        bad = [f for f in STRUCT_FIELDS if a[f] != b[f]]
        if bad:
            struct_diff[r.line] = bad
    extra_change = {r.line: sorted(k for k in asdict(r) if asdict(r)[k] != asdict(frozen_by_line[r.line])[k]
                                   and k not in OVERRIDE_MUTABLE) for r in overridden}
    notes_append_only = all(r.notes[:-1] == frozen_by_line[r.line].notes for r in overridden)
    check(checks, "C9", "No objective coefficients, constraints, bounds, variable names or sense change on any of 713 records",
          not struct_diff and not any(extra_change.values()) and notes_append_only,
          {"fields": list(STRUCT_FIELDS), "records_with_structural_change": struct_diff,
           "overridden_non_integrality_changes": extra_change, "override_notes_append_only": notes_append_only})

    st_new = Counter(r.status for r in new_res)
    st_hist = hist_summary["splits"]["train"]["status_counts"]
    check(checks, "C10", "Conversion status counts identical to Step 4",
          dict(st_new) == st_hist, {"with_overrides": dict(st_new), "step4": st_hist})

    mode_new = Counter(r.integrality_mode for r in new_res if r.status == "ok")
    mode_hist = hist_summary["splits"]["train"]["integrality_mode_ok"]
    shift = Counter()
    for ov in overrides.values():
        shift[ov.original_integrality_mode] -= 1
        shift[f"override_{ov.approved_domain}"] += 1
    expected_modes = {k: v for k, v in (Counter(mode_hist) + Counter()).items()}
    for k, v in shift.items():
        expected_modes[k] = expected_modes.get(k, 0) + v
    eff = Counter()
    for r in new_res:
        if r.status == "ok":
            eff["integer" if all(r.integrality) else "continuous" if not any(r.integrality) else "mixed"] += 1
    check(checks, "C11", "Integrality-mode counts equal Step 4 counts shifted by exactly the four overrides",
          dict(mode_new) == {k: v for k, v in expected_modes.items() if v}, {
              "step4": mode_hist, "with_overrides": dict(mode_new), "effective_domain_counts": dict(eff)})

    leak = {}
    for s in ("dev", "test"):
        a = convert_split(gold_files[s], s, domain_overrides=overrides)
        b = frozen.convert_split(gold_files[s], s)
        leak[s] = {"n": len(a), "differing": [x.line for x, y in zip(a, b) if asdict(x) != asdict(y)],
                   "override_modes": sum((x.integrality_mode or "").startswith("override_") for x in a)}
    check(checks, "C12", "Dev and test splits unaffected (overrides keyed to split=train do not leak)",
          all(not v["differing"] and v["override_modes"] == 0 for v in leak.values()), leak)

    no_ov = convert_split(train_path, "train")
    check(checks, "C13", "Negative control: omitting domain_overrides reproduces Step 4 defaults (0 overrides applied)",
          all(asdict(x) == asdict(frozen_by_line[x.line]) for x in no_ov)
          and not any((x.integrality_mode or "").startswith("override_") for x in no_ov),
          {"note": "overrides are opt-in; a runner that forgets the argument silently gets Step 4 domains — see runner contract"})

    # ------------------------------------------------------------------ re-solve the four only
    solves = []
    for r in sorted(overridden, key=lambda x: x.line):
        integer = all(r.integrality)
        runs = [smoke_solve(r, time_limit=TIME_LIMIT) for _ in range(REPEATS)]
        if integer:
            ex_obj, ex_opt = ilp_optimal_set(r.c, r.A, r.cons_lb, r.cons_ub, r.sense)
            ex_opt_s = [list(p) for p in ex_opt]
        else:
            ex_obj, ex_opt = lp_optimal_vertices(r.c, r.A, r.cons_lb, r.cons_ub, r.sense)
            ex_opt_s = [[str(v) for v in p] for p in ex_opt]
        objs = [x["fun_native_sense"] for x in runs]
        exp = EXPECTED[r.line]
        solves.append({
            "line": r.line, "hash_id": r.hash_id, "domain": "integer" if integer else "continuous",
            "highs_status": [x["solve_status"] for x in runs], "highs_objectives": objs, "highs_x": [x["x"] for x in runs],
            "x_feasible": all(is_feasible_float(x["x"], r.A, r.cons_lb, r.cons_ub, r.bounds_lb, r.bounds_ub) for x in runs),
            "exact_objective": str(ex_obj), "exact_optimal_set": ex_opt_s, "optimal_set_size": len(ex_opt),
            "expected_objective": str(exp),
            "exact_matches_expected": ex_obj == exp,
            "highs_matches_expected": all(abs(o - float(exp)) <= 1e-9 * abs(float(exp)) for o in objs),
            "repeat_identical": len(set(objs)) == 1,
            "step4_historical_objective": hist_smoke[r.line]["fun_native_sense"],
            "step4_historical_domain": frozen_by_line[r.line].integrality_mode,
        })
    check(checks, "C14", "Re-solved four overridden problems hit exact expected objectives (exact rationals + HiGHS, 3 repeats)",
          len(solves) == 4 and all(s["exact_matches_expected"] and s["highs_matches_expected"] and s["repeat_identical"]
                                   and s["x_feasible"] and all(st == "success" for st in s["highs_status"]) for s in solves),
          {"lines": [s["line"] for s in solves]})

    after = {str(p.relative_to(IJCAI)): sha(p) for p in protected}
    gold_sha_after = {s: sha(p) for s, p in gold_files.items()}
    check(checks, "C15", "Historical Step 4 outputs, frozen converter and run_step4.py unchanged (sha256 before = after)",
          before == after, {"files": after})
    check(checks, "C16", "Official gold files unchanged during run (sha256 before = after)",
          gold_sha_before == gold_sha_after, {"sha256": gold_sha_after})

    try:
        commit = subprocess.run(["git", "-C", str(gold.parent), "log", "-1", "--format=%H %cI"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # pragma: no cover
        commit = f"unavailable: {e}"
    summary = {
        "task": "Step 5A Task 7 — full-split override integration",
        "date": "2026-11-06",
        "provenance_gate": "PASS",
        "gold": {"dir": str(gold.relative_to(IJCAI)), "source": "https://github.com/nl4opt/nl4opt-competition",
                 "commit": commit, "sha256": gold_sha_after},
        "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform()},
        "code_sha256": {"src/ir_to_milp.py": sha(STEP4 / "src/ir_to_milp.py"),
                        "src/domain_overrides.py": sha(STEP4 / "src/domain_overrides.py"),
                        "frozen ir_to_milp.py": sha(STEP4 / "ir_to_milp.py")},
        "coverage": {
            "train_records": len(new_res), "status_counts": dict(st_new),
            "ok_records": st_new.get("ok", 0), "overridden": 4, "non_overridden_compared": len(new_res) - 4,
            "integrality_modes_with_overrides": dict(mode_new), "integrality_modes_step4": mode_hist,
            "effective_domains_with_overrides": dict(eff),
            "dev_records_checked": leak["dev"]["n"], "test_records_checked": leak["test"]["n"],
            "records_re_solved": 4,
        },
        "checks": checks,
        "n_pass": sum(c["result"] == "PASS" for c in checks),
        "n_fail": sum(c["result"] == "FAIL" for c in checks),
        "re_solves": solves,
    }
    _write(OUT, summary, solves)
    for c in checks:
        print(f'{c["result"]:4} {c["id"]:5} {c["check"]}')
    print(json.dumps(summary["coverage"], indent=1))
    for s in solves:
        print(s["line"], s["domain"], s["exact_objective"], s["highs_objectives"], s["optimal_set_size"])
    return 0 if summary["n_fail"] == 0 else 1


def _write(out: Path, summary, solves) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "full_split_integration.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    with open(out / "override_resolves.jsonl", "w") as f:
        for s in solves:
            f.write(json.dumps(s, default=str) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
