#!/usr/bin/env python3
"""Audits of the consequence module, question selection and the simulator (no labels read).
Writes consequence_module_validation.json, question_type_audit.json, simulation_validation.json.
Run: python3 -I -B h_audits.py
"""

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import consequence_module as CM  # noqa: E402
import information_acquisition as IA  # noqa: E402

PREFIX = [{"client_turn": 1, "agent": "What do you make?", "user": "Chairs and tables. Each chair makes $3 profit and I want to maximize profit."}]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def toy(c2=2.0, rhs=4):
    return {"variables": [{"id": "x1", "name": "chairs", "integer": False}, {"id": "x2", "name": "tables", "integer": False}],
            "objective": {"sense": "maximize", "sense_span": "maximize profit",
                          "coefficients": [{"var": "x1", "value": 3, "span": "$3"}, {"var": "x2", "value": c2, "span": "<candidate answer>"}]},
            "constraints": [{"id": "c1", "type": "linear", "terms": [{"var": "x1", "value": 1, "span": "1"}, {"var": "x2", "value": 1, "span": "1"}], "op": "<=", "rhs": {"value": rhs, "span": "4"}},
                            {"id": "c2", "type": "bound", "var": "x1", "op": "<=", "rhs": {"value": 3, "span": "3"}}], "asked_slots": []}


def main():
    slot = [{"element": "objective_coefficient", "constraint_id": None, "var": "x2"}]
    full = CM.estimate(toy(), slot, PREFIX)
    miss = CM.estimate(toy(rhs=None), slot, PREFIX)
    inf_model = toy()
    inf_model["constraints"].append({"id": "c3", "type": "bound", "var": "x1", "op": ">=", "rhs": {"value": 10, "span": "<candidate answer>"}})
    inf = CM.estimate(inf_model, [{"element": "constraint_rhs", "constraint_id": "c3", "var": None}], PREFIX)
    src = (HERE / "consequence_module.py").read_text()
    est = jl(HERE / "consequence_estimates.jsonl")
    unit = {"full_model_identifiable": full["identifiable"], "full_model_robust_upper_equals_3_16": abs(full["conditional_loss"]["robust_upper"] - 3 / 16) < 1e-6,
            "missing_rhs_unidentifiable_interval_0_1": (not miss["identifiable"]) and miss["severity_interval"] == [0.0, 1.0] and miss["conditional_loss"]["S_status"] == "UNIDENTIFIABLE",
            "missing_rhs_lists_missing_element": "c1:rhs" in miss["resolvable_by_information"],
            "open_world_infeasibility_certain_1": inf["severity_interval"] == [1.0, 1.0] and "CWA" not in inf["conditional_loss"].get("R_status", "")}
    bad = [e["condition_id"] for e in est if (not e["identifiable"]) and e["severity_interval"] != [0.0, 1.0]]
    cv = {"unit_checks": unit, "all_unit_checks_pass": all(unit.values()),
          "independence": {"imports_evidence_module": bool(re.search(r"import\s+evidence_extractor|from\s+evidence_extractor", src)),
                           "reads_evidence_fields": "incorrectness_evidence" in src},
          "coverage": {"n": len(est), "identifiable": sum(e["identifiable"] for e in est),
                       "status": dict(collections.Counter(e["status"] for e in est)), "basis": dict(collections.Counter(e["severity_basis"].split(" (")[0] for e in est)),
                       "can_change_decision": dict(collections.Counter(str(e["can_change_decision"]) for e in est)),
                       "can_change_feasibility": dict(collections.Counter(str(e["can_change_feasibility"]) for e in est))},
          "no_numeric_loss_when_unidentifiable": not bad, "violations": bad[:5],
          "note": "scenario severity is CONDITIONAL on an error (hypothetical H_S, closed world); it is never a probability of error"}
    (HERE / "consequence_module_validation.json").write_text(json.dumps(cv, indent=1) + "\n")
    # question types
    qs = jl(HERE / "question_selection_results.jsonl")
    ev = {e["condition_id"]: e for e in jl(HERE / "evidence_results.jsonl")}
    mp = {m["condition_id"]: m for m in jl(HERE / "semantic_mapping_results.jsonl")}
    cs = {e["condition_id"]: e for e in est}
    by = collections.defaultdict(collections.Counter)
    viol = []
    for r in qs:
        cid = r["condition_id"]
        for var, q in r["questions"].items():
            by[var][q["type"]] += 1
            a = r["actions"][var]
            if IA.QTYPE_ACTION[q["type"]] != a:
                viol.append((cid, var, "type/action mismatch"))
            if q["type"] == "VERIFICATION" and ev[cid]["incorrectness_evidence"] == "NONE" and "no_contradiction" not in var:
                viol.append((cid, var, "verification without evidence"))
            if q["type"] == "DISAMBIGUATION" and mp[cid]["mapping_status"] == "MAPPED" and "no_semantic" not in var:
                viol.append((cid, var, "disambiguation of a mapped answer"))
            if q["type"] == "MODEL_COMPLETION" and cs[cid]["identifiable"] and not any(s in var for s in ("no_semantic", "no_sensitivity", "no_contradiction")):
                viol.append((cid, var, "model completion although consequence identifiable"))
            if not q.get("reason"):
                viol.append((cid, var, "no selection reason"))
        for var, a in r["actions"].items():
            if a in ("CLARIFY_ANSWER", "ASK_MISSING_INFORMATION") and var not in r["questions"]:
                viol.append((cid, var, "question action without question record"))
    qa = {"counts_by_variant_and_type": {k: dict(v) for k, v in sorted(by.items())}, "n_violations": len(viol), "violations": viol[:10],
          "rules": {"VERIFICATION": "CLARIFY_ANSWER; requires incorrectness evidence", "RISK_CONFIRMATION": "CLARIFY_ANSWER; consequence-driven",
                    "MODEL_COMPLETION": "ASK_MISSING_INFORMATION; requires unidentifiable consequence", "DISAMBIGUATION": "ASK_MISSING_INFORMATION; requires an unresolved mapping"},
          "selection_heuristic": "decision relevance (indeterminate ACCEPT/CLARIFY interval) + missing-element ranking; no numerical information gain computed"}
    (HERE / "question_type_audit.json").write_text(json.dumps(qa, indent=1) + "\n")
    # simulator
    cont = jl(HERE / "dialogue_continuation_results.jsonl")
    pred = {p["condition_id"]: p for p in jl(HERE / "b6_policy_predictions.jsonl")}
    v2, rtypes, n_calls = [], collections.Counter(), 0
    for r in cont:
        for var, e in r["continuation"].items():
            a = pred[r["condition_id"]]["decisions"][var]["action"]
            log = e.get("simulator_log", [])
            n_calls += len(log)
            if a in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ABSTAIN") and log:
                v2.append((r["condition_id"], var, "simulator consulted without a question / release"))
            if a in ("ASK_MISSING_INFORMATION", "DEFER") and len(log) != 1:
                v2.append((r["condition_id"], var, "expected exactly one simulator response"))
            for l in log:
                if not set(l["revealed_keys"]) <= {"response_type", "completed_model", "answer_slots", "utterance"}:
                    v2.append((r["condition_id"], var, "simulator revealed a private field"))
            if e.get("response_type"):
                rtypes[e["response_type"]] += 1
            if e["final"] == "ACCEPT" and a in ("DEFER", "ASK_MISSING_INFORMATION") and "information" not in e["path"]:
                v2.append((r["condition_id"], var, "deferred/asked answer accepted without information"))
    pol_src = "".join((HERE / f).read_text() for f in ("b6_policy.py", "semantic_mapper.py", "evidence_extractor.py", "consequence_module.py", "information_acquisition.py"))
    sv = {"status": "SIMULATED USER — NOT OBSERVED HUMAN BEHAVIOUR; reference scenario = statement-based R2 reconstruction (counterfactual-assisted)",
          "n_simulator_calls": n_calls, "response_types": dict(rtypes), "n_violations": len(v2), "violations": v2[:10],
          "policy_imports_simulator": "simulated_user" in pol_src, "agent_visible_fields": ["response_type", "completed_model", "answer_slots", "utterance"],
          "private_fields_never_returned": ["reference model", "condition identity", "clean answer", "correction probability"]}
    (HERE / "simulation_validation.json").write_text(json.dumps(sv, indent=1) + "\n")
    print(json.dumps({"consequence_unit_ok": cv["all_unit_checks_pass"], "independence": cv["independence"], "q_violations": qa["n_violations"],
                      "sim_violations": sv["n_violations"], "rtypes": sv["response_types"], "q_by_type_H": qa["counts_by_variant_and_type"].get("B6-H")}, indent=1))


if __name__ == "__main__":
    main()
