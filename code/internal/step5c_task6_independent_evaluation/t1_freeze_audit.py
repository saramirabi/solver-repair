#!/usr/bin/env python3
"""Section 1 — freeze integrity and chronology audit. Recomputes prediction properties from the RAW files (does not trust
predictions_validation_300.json), verifies SHA-256 against every freeze manifest, and audits the chronology of policy
freeze, first test-input access, upstream freeze, prediction freeze and labelling. Reads predictions only to audit
structure (counts, keys, statuses) — no outcome exists. Writes freeze_integrity_audit.json.
Run: python3 -I -B t1_freeze_audit.py
"""

import collections
import datetime
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
E = I / "step5c_eval300_PENDING_APPROVAL"
T5 = I / "step5c_task5_methodological_refinement"
ACTIONS = {"ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def t(s):
    return datetime.datetime.fromisoformat(s)


def manifest_check(base, man):
    m = json.loads((base / man).read_text())
    bad = [f for f, h in m["files"].items() if sha((base / f).resolve()) != h]
    code_bad = [f for f, h in (m.get("code") or {}).items() if sha((base / f).resolve()) != h]
    return {"manifest": man, "n_files": len(m["files"]), "mismatched_files": bad, "mismatched_code": code_bad, "intact": not bad and not code_bad}


def main():
    preds = jl(E / "harness_run/predictions.jsonl")
    keys = json.loads((E / "harness_run/private_condition_keys.json").read_text())["keys"]
    fails = (E / "harness_run/failures.jsonl").read_text().strip()
    inj = jl(E / "injected_conversations.jsonl")
    cln = jl(E / "clean_control_conversations.jsonl")
    pols = sorted({p["policy_id"] for p in preds})
    cnt = collections.Counter((p["policy_id"], p["key"]) for p in preds)
    conds = [v["condition_id"] for v in keys.values()]
    by_problem = collections.defaultdict(list)
    for v in keys.values():
        by_problem[v["problem_id"]].append(v["condition_id"])
    recomputed = {
        "distinct_problems": len({v["problem_id"] for v in keys.values()}),
        "conditions": len(keys), "injected": sum(c.endswith(":INJ") for c in conds), "clean": sum(c.endswith(":CLEAN") for c in conds),
        "policies": len(pols), "policy_ids": pols, "predictions": len(preds),
        "execution_errors": sum(p["status"] != "OK" for p in preds), "failure_log_empty": fails == "",
        "duplicates": sum(v > 1 for v in cnt.values()),
        "complete_coverage": all(cnt[(pol, k)] == 1 for pol in pols for k in keys),
        "valid_actions": all(p["action"] in ACTIONS for p in preds),
        "opaque_keys": all(re.fullmatch(r"K[0-9a-f]{16}", p["key"]) for p in preds) and not any(":INJ" in json.dumps(p) or ":CLEAN" in json.dumps(p) for p in preds),
        "every_problem_has_pair": all(sorted(x[-3:] for x in v) == ["EAN", "INJ"] for v in by_problem.values()) and len(by_problem) == 300,
        "condition_files_match_keys": {c["condition_id"] for c in inj + cln} == set(conds),
        "labels_present_now": any((E / "evaluator_only").glob("consequence_labels*")) or any(HERE.glob("**/consequence_labels*")),
    }
    expected = {"distinct_problems": 300, "conditions": 600, "injected": 300, "clean": 300, "policies": 13, "predictions": 7800,
                "execution_errors": 0, "duplicates": 0}
    mism = {k: (recomputed[k], v) for k, v in expected.items() if recomputed[k] != v}
    pf = json.loads((E / "predictions_freeze_manifest_300.json").read_text())
    manifests = [manifest_check(E, "predictions_freeze_manifest_300.json"), manifest_check(E, "upstream_freeze_manifest_300.json"),
                 manifest_check(E, "injection_dataset_freeze_manifest_300.json"), manifest_check(T5, "experiment_freeze_manifest.json")]
    reg = json.loads((T5 / "policy_registry.json").read_text())
    reg_bad = [(p["policy_id"], f) for p in reg["policies"] for f, h in (p.get("source_hashes") or {}).items() if sha((T5 / f).resolve()) != h]
    acc = jl(E / "evaluator_only/sealed_access_log.jsonl")
    times = {"task5_policy_and_protocol_freeze": json.loads((T5 / "experiment_freeze_manifest.json").read_text())["created_utc"],
             "evidence_v2_and_hypotheses_freeze": json.loads((T5 / "evidence_freeze.json").read_text())["frozen_at_utc"],
             "first_sealed_test_access": min(a["utc"] for a in acc), "last_sealed_test_access": max(a["utc"] for a in acc),
             "dataset_freeze": json.loads((E / "injection_dataset_freeze_manifest_300.json").read_text())["frozen_at_utc"],
             "upstream_freeze": json.loads((E / "upstream_freeze_manifest_300.json").read_text())["frozen_at_utc"],
             "predictions_freeze": pf["frozen_at_utc"]}
    order = ["evidence_v2_and_hypotheses_freeze", "task5_policy_and_protocol_freeze", "first_sealed_test_access", "dataset_freeze", "upstream_freeze", "predictions_freeze"]
    chrono_ok = all(t(times[a]) <= t(times[b]) for a, b in zip(order, order[1:]))
    policy_files = sorted({f for p in reg["policies"] for f in (p.get("source_hashes") or {})})
    mtimes_before_access = all(datetime.datetime.fromtimestamp((T5 / f).resolve().stat().st_mtime, datetime.timezone.utc) <= t(times["first_sealed_test_access"])
                               for f in policy_files)
    out = {"recomputed_from_raw_files": recomputed, "mismatches_vs_expected": mism,
           "prediction_freeze_timestamp": pf["frozen_at_utc"], "prediction_freeze_stage": pf["stage"],
           "prediction_freeze_matches_expected": pf["frozen_at_utc"] == "2026-11-09T09:27:15+00:00" and pf["stage"] == "policy predictions frozen BEFORE consequence labelling of the 300 perturbations",
           "manifest_checks": manifests, "policy_registry_source_mismatches": reg_bad, "chronology": times, "chronology_order_ok": chrono_ok,
           "policy_source_mtimes_before_first_test_access": mtimes_before_access,
           "strong_independence": {"policies_frozen_before_test_inputs_examined": chrono_ok and not reg_bad and mtimes_before_access,
                                   "basis": "Task 5 registry source hashes (verified now and by the runner at run time) were fixed at 2026-11-08T13:01Z; the first sealed test access was 2026-11-08T23:24Z; no registered source changed since",
                                   "residual_risks": ["the same Claude Code session that developed the policies also ran selection/perturbation (scripts printed counts only, no dialogue text)",
                                                      "upstream agent-side stages (R1, mapper, Claude policy) were model-executed on test inputs after the freeze with frozen prompts (prompt identity verified by diff)",
                                                      "the Task 5 freeze is CONDITIONAL (human mapping validation pending; priors illustrative)"]},
           "critical_violation": bool(mism) or not all(m["intact"] for m in manifests) or bool(reg_bad) or not chrono_ok or recomputed["labels_present_now"]}
    (HERE / "freeze_integrity_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"mismatches": mism, "manifests_intact": [m["intact"] for m in manifests], "registry_mismatch": reg_bad, "chrono_ok": chrono_ok,
                      "mtimes_ok": mtimes_before_access, "labels_present": recomputed["labels_present_now"], "critical_violation": out["critical_violation"],
                      "pairs": recomputed["every_problem_has_pair"]}, indent=1))


if __name__ == "__main__":
    main()
