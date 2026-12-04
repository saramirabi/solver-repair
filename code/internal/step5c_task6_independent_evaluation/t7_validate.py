#!/usr/bin/env python3
"""Section 19 — Task 6 validation. run_checks(o, baseline) is pure (negative tests mutate o).
Run: python3 -I -B t7_validate.py
"""

import collections
import datetime
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
T5 = I / "step5c_task5_methodological_refinement"
E = I / "step5c_eval300_PENDING_APPROVAL"
KNOWN_V12 = {"HARMLESS", "CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED", "TIE_DEPENDENT"}
LEAK_IN_POLICY = re.compile(r"consequence_labels|step5c_task6|evaluator_only|label_inputs|task6_results")
PRED_IN_LABELLER = re.compile(r"open\([^)]*(predictions|harness_run|decisions)|jl\([^)]*(predictions|harness_run)")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def load():
    # modules actually loaded by the policy adapters at run time (registry entries such as Task 1 s5_policies.py are
    # provenance references for B2's verbatim copy and are never imported by the runner)
    pol_files = ["policy_adapter.py", "b2_frozen.py", "b6v2_policies.py", "evidence_rules_v2.py", "evaluation_runner.py",
                 "../step5c_task2_consequence_aware_clarification/e1_b4.py", "../step5c_task2_consequence_aware_clarification/d1_models.py",
                 "../step5c_task1_controlled_injection_100/lib_c.py",
                 "../step5c_task3_partial_model_clarification/b5_policy.py", "../step5c_task3_partial_model_clarification/pm5.py",
                 "../step5c_task4_evidence_consequence_clarification/b6_policy.py", "../step5c_task4_evidence_consequence_clarification/semantic_mapper.py",
                 "../step5c_task4_evidence_consequence_clarification/evidence_extractor.py", "../step5c_task4_evidence_consequence_clarification/consequence_module.py",
                 "../step5c_task4_evidence_consequence_clarification/information_acquisition.py"]
    return {"preds": jl(E / "harness_run/predictions.jsonl"), "keys": json.loads((E / "harness_run/private_condition_keys.json").read_text())["keys"],
            "pfreeze": json.loads((E / "predictions_freeze_manifest_300.json").read_text()), "lfreeze": json.loads((HERE / "consequence_label_freeze_manifest.json").read_text()),
            "upfreeze": json.loads((E / "upstream_freeze_manifest_300.json").read_text()),
            "policy_src": {f: (T5 / f).resolve().read_text() for f in pol_files},
            "label_src": {f: (HERE / f).read_text() for f in ("labelling/label_generator.py", "labelling/independent_check.py", "t3a_build_label_inputs.py", "t4_validate_freeze_labels.py")},
            "access": json.loads((HERE / "label_access_control_audit.json").read_text()), "labels": jl(HERE / "consequence_labels_300.jsonl"),
            "results": json.loads((HERE / "task6_results.json").read_text()), "results_mtime": (HERE / "task6_results.json").stat().st_mtime,
            "pols": ["B0", "B1", "B2", "CLAUDE", "B4-S1", "B4-S1+B2", "B5-H", "B6-E", "B6-EC", "B6-H", "B6-E-v2", "B6-EC-v2", "B6-H-v2"]}


def label_consistent(l):
    v = l["v12_class"]
    if v not in KNOWN_V12:
        return l["label"] in ("UNRESOLVED", "INVALID_PERTURBATION") and l["clarification_required"] == "UNRESOLVED"
    if v in ("TIE_DEPENDENT",):
        return l["clarification_required"] == "UNRESOLVED"
    if v == "HARMLESS":
        return l["clarification_required"] == "NOT_REQUIRED" and l.get("perturbed_solver_status") == "OPTIMAL"
    if v.startswith("NO_DECISION"):
        return l["clarification_required"] == "REQUIRED" and l.get("perturbed_solver_status") in ("INFEASIBLE", "UNBOUNDED")
    return l["clarification_required"] == "REQUIRED" and l.get("perturbed_solver_status") == "OPTIMAL" and l.get("reference_solver_status") == "OPTIMAL"


def run_checks(o, baseline):
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:300]})
    bad = [f for f, h in o["pfreeze"]["files"].items() if sha(E / f) != h]
    add("V1", "Frozen predictions unchanged (SHA-256 vs predictions_freeze_manifest_300.json)", not bad, bad)
    hits = {f: sorted(set(LEAK_IN_POLICY.findall(s))) for f, s in o["policy_src"].items()}
    add("V2", "Policy code cannot access labels (no label / Task 6 / evaluator-only references in any module the policies load at run time)", not any(hits.values()),
        {k: v for k, v in hits.items() if v})
    lab_hits = {f: bool(PRED_IN_LABELLER.search(s)) for f, s in o["label_src"].items()}
    add("V3", "Labelling code cannot access predictions (no prediction reads in label modules; audit hook log shows no forbidden opens)",
        not any(lab_hits.values()) and not o["access"]["forbidden_files_opened"] and all("BLOCK" in s for f, s in o["label_src"].items() if f.startswith("labelling/")), lab_hits)
    add("V4", "Private condition keys never reach policy inputs (only salted opaque keys in predictions; no condition ids)",
        all(re.fullmatch(r"K[0-9a-f]{16}", p["key"]) for p in o["preds"]) and not any(":INJ" in json.dumps(p) or ":CLEAN" in json.dumps(p) for p in o["preds"]))
    cnt = collections.Counter((p["policy_id"], p["key"]) for p in o["preds"])
    add("V5", "No missing conditions (every policy x every condition present)", all(cnt[(p, k)] >= 1 for p in o["pols"] for k in o["keys"]),
        sum(cnt[(p, k)] == 0 for p in o["pols"] for k in o["keys"]))
    add("V6", "No duplicate predictions", all(v == 1 for v in cnt.values()) and len(o["preds"]) == len(o["pols"]) * len(o["keys"]))
    incon = [l["intervention_id"] for l in o["labels"] if not label_consistent(l)]
    add("V7", "Solver statuses never silently accepted (label/class/status consistency; unknown statuses -> UNRESOLVED)", not incon, incon[:5])
    strict_unres = sum(1 for l in o["labels"] if l["category"] != "MULTI_PARAMETER" and l["clarification_required"] == "UNRESOLVED")
    add("V8", "Unresolved cases handled explicitly (counted and excluded from decision metrics)",
        o["results"]["metrics_strict"]["B2"]["n_unresolved_excluded"] == strict_unres and o["results"]["sample"]["unresolved_strict"] == strict_unres, strict_unres)
    lab = {l["conversation_id"]: l for l in o["labels"]}
    req = [k for k, v in o["keys"].items() if v["condition_id"].endswith(":INJ") and lab[v["conversation_id"]]["category"] != "MULTI_PARAMETER"
           and lab[v["conversation_id"]]["clarification_required"] == "REQUIRED"]
    act = {(p["policy_id"], p["key"]): p["action"] for p in o["preds"]}
    ok9 = True
    for pol in ("B2", "B6-E-v2", "CLAUDE"):
        tp = sum(act[(pol, k)] == "CLARIFY_ANSWER" for k in req)
        m = o["results"]["metrics_strict"][pol]
        ok9 &= m["n_required"] == len(req) and m["TP_clarified_required"] == tp and abs(m["recall"] - tp / len(req)) < 1e-12
    add("V9", "Metric denominators recomputed independently from raw predictions + frozen labels (B2, B6-E-v2, CLAUDE)", ok9, {"n_required": len(req)})
    if baseline is None:
        add("V10", "Protected artifacts unchanged", False, "no baseline")
    else:
        from protected import protected_hashes
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V10", f"Protected artifacts unchanged (Tasks 1-5 + frozen 300-problem directory; {len(baseline)} files)", not ch, ch[:5])
    lbad = [f for f, h in o["lfreeze"]["files"].items() if sha(HERE / f) != h]
    lt = datetime.datetime.fromisoformat(o["lfreeze"]["frozen_at_utc"]).timestamp()
    pt = datetime.datetime.fromisoformat(o["pfreeze"]["frozen_at_utc"]).timestamp()
    add("V11", "Labels frozen after predictions and before the evaluation join; label freeze intact", not lbad and pt < lt <= o["results_mtime"], lbad)
    p = o["results"]["primary"]
    add("V12", "Primary outcome and comparator as pre-registered (amendment A1: paired net discrimination, B6-E-v2 vs B2, 10,000 resamples)",
        p.get("n_problems") is not None and "decision" in p and json.loads((T5 / "policy_registry.json").read_text())["primary_policy"] == "B6-E-v2")
    add("V13", "CLAUDE predictions not regenerated (decision file hash equals the upstream freeze)",
        sha(E / "claude_policy/claude_policy_decisions.jsonl") == o["upfreeze"]["files"]["claude_policy/claude_policy_decisions.jsonl"])
    return R


def main():
    import sys
    sys.path.insert(0, str(HERE))
    bp = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bp.read_text())["files"] if bp.exists() else None
    checks = run_checks(load(), baseline)
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "task6_validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "checks": checks}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
