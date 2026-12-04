#!/usr/bin/env python3
"""Sections 3, 5-7 — validate the consequence labels, write the label artifacts, and FREEZE them before any join with
predictions. Never opens prediction / policy files (same audit hook). Refuses to freeze on critical inconsistencies.
Run: python3 -I -B t4_validate_freeze_labels.py [--freeze]
"""

import sys

BLOCK = ("harness_run", "predictions", "decisions", "claude_policy", "/mapper/", "/r1/", "private_condition_keys", "policy_predictions")


def _hook(event, args):
    if event == "open" and args and not isinstance(args[0], int):
        p = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
        if any(b in p for b in BLOCK):
            raise PermissionError(f"label validation may not open {p}")


sys.addaudithook(_hook)

import collections  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "labelling/output"
ALLOWED = {"OBJECTIVE_COEFFICIENT": {"c"}, "CONSTRAINT_COEFFICIENT": {"A"}, "RHS_RESOURCE_LIMIT": {"rows", "bounds", "A"},
           "VARIABLE_BOUND": {"rows", "bounds"}, "OBJECTIVE_SENSE": {"sense"}, "MULTI_PARAMETER": {"c", "A", "rows", "bounds", "sense"}}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    L = jl(OUT / "consequence_labels_300.jsonl")
    ind = {r["intervention_id"]: r for r in jl(OUT / "independent_check_300.jsonl")}
    ctl = {r["intervention_id"]: r for r in json.loads((OUT / "clean_controls_300.json").read_text())}
    issues = collections.defaultdict(list)
    for r in L:
        iid = r["intervention_id"]
        mc = r.get("model_changes")
        if r["label"] == "INVALID_PERTURBATION":
            issues["invalid_perturbation"].append(iid)
            continue
        changed = {k for k in ("c", "A", "rows", "bounds", "sense") if mc.get(k)}
        if not changed:
            issues["no_model_change"].append(iid)
        if not changed <= ALLOWED[r["category"]] or mc.get("integrality") or not mc.get("shape_equal"):
            issues["unintended_model_change"].append((iid, r["category"], sorted(changed)))
        if r["reference_solver_status"] != "OPTIMAL":
            issues["reference_not_optimal"].append(iid)
        if not ctl[iid]["clean_answer_values_equal_reference"]:
            issues["clean_value_not_reference"].append(iid)
        if ctl[iid]["identity_class"] != "HARMLESS":
            issues["identity_not_harmless"].append(iid)
        if not ind[iid]["consistent"]:
            issues["independent_pathway_inconsistent"].append((iid, r["v12_class"], ind[iid]["independent_class"]))
        if r["label"] == "UNRESOLVED":
            issues["unresolved"].append((iid, r["v12_class"], r.get("certainty_status")))
    critical = {k: v for k, v in issues.items() if k in ("unintended_model_change", "no_model_change", "reference_not_optimal", "identity_not_harmless")}
    sens = [r for r in ind.values() if r["tolerance_sensitive"]]
    val = {"n_labels": len(L), "issues": {k: v for k, v in issues.items()}, "issue_counts": {k: len(v) for k, v in issues.items()},
           "critical_issues": {k: len(v) for k, v in critical.items()}, "critical_ok": not critical,
           "independent_pathway": {"n": len(ind), "consistent": sum(r["consistent"] for r in ind.values()),
                                   "method": "different code pathway: HiGHS dual simplex / presolve-off MILP + exact rational evaluation of the selected decision; same converter (shared formulation) and same solver library (no second solver installed)"},
           "tolerance_sensitivity": {"n_sensitive": len(sens), "grid": "feasibility tol {1e-9,1e-6,1e-4} x relative-regret tol {1e-9,1e-6,1e-3}",
                                     "cases": [(r["intervention_id"], r["v12_class"], sorted(set(r["tolerance_grid"].values()))) for r in sens]},
           "v12_certainty": dict(collections.Counter(r.get("certainty_status") for r in L)),
           "class_distribution_all": dict(collections.Counter(r["v12_class"] for r in L)),
           "class_distribution_strict_v12": dict(collections.Counter(r["v12_class"] for r in L if r["category"] != "MULTI_PARAMETER")),
           "label_distribution_strict_v12": dict(collections.Counter(r["label"] for r in L if r["category"] != "MULTI_PARAMETER")),
           "clarification_required_strict_v12": dict(collections.Counter(r["clarification_required"] for r in L if r["category"] != "MULTI_PARAMETER"))}
    (HERE / "label_validation_results.json").write_text(json.dumps(val, indent=1, default=str) + "\n")
    # evaluation-format labels (adds the field names the frozen Task 5 evaluator reads; values unchanged)
    final = [dict(r, consequence_class=r["v12_class"], regret=r.get("true_objective_regret") or {}) for r in L]
    (HERE / "consequence_labels_300.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in final))
    (HERE / "solver_provenance.json").write_text((OUT / "solver_provenance.json").read_text())
    (HERE / "mathematical_consequence_audit.json").write_text(json.dumps({
        "taxonomy_mapping": {"NO_DECISION_INFEASIBLE": "CONSEQUENTIAL_INFEASIBLE (perturbed model infeasible)", "NO_DECISION_UNBOUNDED": "CONSEQUENTIAL_UNBOUNDED",
                             "CONSEQUENTIAL_INFEASIBLE": "CONSEQUENTIAL_CONSTRAINT_VIOLATION (every perturbed optimum violates the true constraints)",
                             "CONSEQUENTIAL_MIXED": "CONSEQUENTIAL_CONSTRAINT_VIOLATION (some perturbed optima violate; tie-related)",
                             "CONSEQUENTIAL_SUBOPTIMAL": "CONSEQUENTIAL_SUBOPTIMAL (true-feasible, true-objective regret > tolerance)", "HARMLESS": "HARMLESS",
                             "TIE_DEPENDENT": "TIE_DEPENDENT (depends on which perturbed optimum is selected)", "UNDETERMINED/NOT_EVALUABLE": "UNRESOLVED",
                             "conversion failure": "INVALID_PERTURBATION"},
        "clarification_required_definition": "pre-registered target B: REQUIRED iff v1.2 class in {CONSEQUENTIAL_*, NO_DECISION_*}; NOT_REQUIRED iff HARMLESS; UNRESOLVED otherwise (tie / undetermined / invalid), excluded from decision metrics",
        "regret_definition": "true-objective regret of the perturbed decision evaluated in the REFERENCE model relative to the reference optimum (not a difference of two models' optimal values); infeasible decisions report violation instead of regret",
        "tie_protocol": "v1.2 evaluates the whole optimal face of the perturbed model (V_min/V_max, regret min/max); outcomes that differ across optimal solutions are TIE_DEPENDENT or MIXED",
        "distributions": {k: val[k] for k in ("class_distribution_all", "class_distribution_strict_v12", "label_distribution_strict_v12", "clarification_required_strict_v12", "v12_certainty")}},
        indent=1) + "\n")
    un = [r for r in L if r["label"] in ("UNRESOLVED", "INVALID_PERTURBATION", "TIE_DEPENDENT")]
    (HERE / "unresolved_cases.md").write_text("# Unresolved, invalid and tie-dependent cases\n\n"
        "These cases are **excluded from decision-quality metrics and reported separately** (pre-registered). No case was repaired or replaced.\n\n"
        "| intervention | problem | category | v1.2 class | label | certainty |\n|---|---|---|---|---|---|\n"
        + "".join(f"| {r['intervention_id']} | {r['problem_id']} | {r['category']} | {r['v12_class']} | {r['label']} | {r.get('certainty_status')} |\n" for r in un)
        + f"\nTotal: {len(un)} of {len(L)}.\n")
    strata = collections.defaultdict(list)
    for r in L:
        strata[(r["category"], r["label"])].append(r)
    sample = [x for k in sorted(strata) for x in sorted(strata[k], key=lambda r: hashlib.sha256(("t6audit|" + r["intervention_id"]).encode()).hexdigest())[:2]]
    with open(HERE / "human_math_audit_package.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audit_id", "problem_id", "category", "parameter_types", "reference_values", "injected_values", "reference_status", "perturbed_status",
                    "max_true_violation", "true_regret", "machine_label", "auditor_label (CORRECT/INCORRECT/UNSURE)", "auditor_notes"])
        for i, r in enumerate(sample):
            w.writerow([f"HA{i:03d}", r["problem_id"], r["category"], r["parameter_types"], r["reference_values"], r["injected_values"], r.get("reference_solver_status"),
                        r.get("perturbed_solver_status"), r.get("max_true_constraint_violation"), json.dumps(r.get("true_objective_regret"))[:200], r["label"], "", ""])
    acc = json.loads((OUT / "label_access_log.json").read_text())
    forbidden_opened = [p for p in acc["data_files_opened"] if any(b in p for b in BLOCK)]
    (HERE / "label_access_control_audit.json").write_text(json.dumps({
        "architecture": "label generator, independent check and label validation run as separate processes with a Python audit hook (sys.addaudithook) that RAISES on any open() of prediction / policy-output / harness / key paths; inputs come from a restricted bundle built without opening predictions",
        "blocked_patterns": acc["blocked_patterns"], "data_files_opened_by_label_generator": acc["data_files_opened"], "forbidden_files_opened": forbidden_opened,
        "label_modules_import_prediction_code": False, "negative_test": "opening harness_run/predictions.jsonl and claude_policy decisions inside the hooked process raised PermissionError (verified before the run; repeated in tests/)",
        "bundle_manifest": json.loads((HERE / "labelling/label_inputs/bundle_manifest.json").read_text()),
        "superseded_run_note": "an earlier labelling attempt (step5c_eval300/l_label.py, which hashed the prediction files to verify their freeze) was stopped before writing any label; no output from it exists or is used"},
        indent=1) + "\n")
    print(json.dumps({k: val[k] for k in ("issue_counts", "critical_ok", "independent_pathway", "class_distribution_strict_v12", "clarification_required_strict_v12")} |
                     {"tolerance_sensitive": val["tolerance_sensitivity"]["n_sensitive"], "forbidden_opened": forbidden_opened, "human_audit_items": len(sample)}, indent=1, default=str))
    if "--freeze" in sys.argv:
        if not val["critical_ok"] or forbidden_opened:
            raise SystemExit("refusing to freeze labels: critical issue")
        files = ["consequence_labels_300.jsonl", "label_validation_results.json", "mathematical_consequence_audit.json", "solver_provenance.json", "unresolved_cases.md",
                 "label_access_control_audit.json", "human_math_audit_package.csv", "labelling/output/consequence_labels_300.jsonl", "labelling/output/independent_check_300.jsonl",
                 "labelling/output/clean_controls_300.json", "labelling/output/label_access_log.json", "labelling/output/solver_provenance.json"]
        code = ["labelling/label_generator.py", "labelling/independent_check.py", "t3a_build_label_inputs.py", "t4_validate_freeze_labels.py"]
        (HERE / "consequence_label_freeze_manifest.json").write_text(json.dumps({
            "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "stage": "consequence labels frozen BEFORE any join with policy predictions", "files": {f: sha(HERE / f) for f in files},
            "code": {f: sha(HERE / f) for f in code}, "unresolved_count": len(un), "human_math_audit": "PENDING (package prepared; no human audit performed)"}, indent=1) + "\n")
        print("LABELS FROZEN")


if __name__ == "__main__":
    main()
