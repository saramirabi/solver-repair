#!/usr/bin/env python3
"""Evidence rules v2 validation (run only AFTER evidence_freeze.json). Part 1: synthetic rule tests (no data).
Part 2: POST-HOC EXPLORATORY firing / pair / identifiability analysis on the 200 development conditions (labels read
here, after the freeze; results cannot validate v2 — only the independent evaluation can).
Run: python3 -I -B ev2_validate.py
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
T1, T3, T4 = I / "step5c_task1_controlled_injection_100", I / "step5c_task3_partial_model_clarification", I / "step5c_task4_evidence_consequence_clarification"
sys.path.insert(0, str(HERE))
from protected import sha  # noqa: E402

fz = json.loads((HERE / "evidence_freeze.json").read_text())
assert all(sha(HERE / f) == h for f, h in fz["files"].items()), "evidence v2 changed after freeze"
import b6v2_policies as V2  # noqa: E402
import evidence_rules_v2 as E2  # noqa: E402

P = [{"client_turn": 1, "agent": "Hi", "user": "We make chairs and tables. I want to maximize profit. Each table uses 4 hours of labour."}]
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def model(v=4):
    return {"variables": [{"id": "x1", "name": "chairs"}, {"id": "x2", "name": "tables"}],
            "objective": {"sense": "maximize", "sense_span": "I want to maximize profit", "coefficients": [{"var": "x1", "value": 3, "span": "3"}, {"var": "x2", "value": 5, "span": "5"}]},
            "constraints": [{"id": "c1", "type": "linear", "terms": [{"var": "x1", "value": 2, "span": "2"}, {"var": "x2", "value": v, "span": "Each table uses 4 hours of labour"}],
                             "op": "<=", "rhs": {"value": 40, "span": "40"}}], "asked_slots": []}


MP = {"mapping_status": "MAPPED", "answer_slots": [{"element": "constraint_coefficient", "constraint_id": "c1", "var": "x2"}], "source_spans": []}
SENSE = {"mapping_status": "MAPPED", "answer_slots": [{"element": "objective_sense"}], "source_spans": []}
SYN = [("capacity sentence is not a sum", "We can have at most 40 large and 35 medium, and at most 65 containers total.", MP, 4, "NONE"),
       ("'in total, with at least' is not a sum", "We need at least 100 workers in total, with at least 22 of them being interns.", MP, 4, "NONE"),
       ("explicit sum mismatch", "We have 20 vans and 15 trucks, for a total of 40 vehicles.", MP, 4, "CONTRADICTION"),
       ("explicit sum consistent", "We have 20 vans and 15 trucks, for a total of 35 vehicles.", MP, 4, "NONE"),
       ("same parameter, user-stated earlier value", "Each table uses 6 hours.", MP, 6, "CONTRADICTION"),
       ("explicit update", "Actually, each table uses 6 hours now.", MP, 6, "NONE"),
       ("goal reversal vs user", "I want to minimize cost.", SENSE, 4, "CONTRADICTION"),
       ("hedge attached to number", "It's about 4 hours per table.", MP, 4, "WEAK"),
       ("'about' without number", "Tell me about it, tables take 4 hours.", MP, 4, "NONE"),
       ("negative value", "Each table uses -4 hours.", MP, 4, "CONTRADICTION")]


def main():
    syn = []
    for name, ans, mp, v, exp in SYN:
        got = E2.extract_v2(P, "q", ans, model(), mp, model(v))["level"]
        syn.append({"case": name, "expected": exp, "got": got, "pass": got == exp})
    # ---- post-hoc development analysis (exploratory)
    pm = {p["conversation_id"]: p["model"] for p in jl(T3 / "partial_models.jsonl")}
    idmap = json.loads((T4 / "semantic_mapper_case_mapping.json").read_text())["mapping"]
    sem = {}
    for b in (1, 2):
        for r in json.loads((T4 / f"semantic_mapper_io/mapper_output_batch{b}.json").read_text())["cases"]:
            sem[idmap[r["case_id"]]] = r
    conds = jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl")
    ev2 = {}
    for c in conds:
        o = V2.decide_v2(pm.get(c["conversation_id"]), c["dialogue_prefix"], c["question"], c["answer"], sem.get(c["condition_id"]))
        ev2[c["condition_id"]] = o["evidence_v2"]
    t1 = {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")}
    lab = {l["conversation_id"]: l["consequence_class"] for l in jl(T1 / "consequence_labels.jsonl")}
    v1 = {e["condition_id"]: e for e in jl(T4 / "evidence_results.jsonl")}
    strict = [c for c in t1 if t1[c]["category"] != "MULTI_PARAMETER"]
    fire = collections.Counter(i["subtype"] for c in ev2 for i in ev2[c]["items"])
    pair = collections.defaultdict(collections.Counter)
    for cid in strict:
        if not cid.endswith(":INJ"):
            continue
        si = {i["subtype"] for i in ev2[cid]["items"] if i["class"] in ("DIRECT_CONTRADICTION", "WEAK_CUE")}
        sc = {i["subtype"] for i in ev2[cid.replace(":INJ", ":CLEAN")]["items"] if i["class"] in ("DIRECT_CONTRADICTION", "WEAK_CUE")}
        for s in si | sc:
            pair[s]["both" if (s in si and s in sc) else ("injected_only" if s in si else "clean_only")] += 1
    req = [c for c in strict if c.endswith(":INJ") and (lab[t1[c]["conversation_id"]] in SAFETY or lab[t1[c]["conversation_id"]] == "CONSEQUENTIAL_SUBOPTIMAL")]
    contra = lambda c: {i["subtype"] for i in ev2[c]["items"] if i["class"] == "DIRECT_CONTRADICTION"}  # noqa: E731
    disc = sum(bool(contra(c) - contra(c.replace(":INJ", ":CLEAN"))) for c in req)
    lvl = lambda grp: dict(collections.Counter(ev2[c]["level"] for c in grp))  # noqa: E731
    clean = [c for c in strict if c.endswith(":CLEAN")]
    harmless = [c for c in strict if c.endswith(":INJ") and lab[t1[c]["conversation_id"]] == "HARMLESS"]
    out = {"version": E2.VERSION, "freeze": "evidence_freeze.json verified before this run",
           "synthetic_rule_tests": syn, "synthetic_all_pass": all(s["pass"] for s in syn),
           "development_analysis_status": "POST-HOC EXPLORATORY: v2 was designed after the outcome-informed Task 4 failure analysis; development results cannot validate v2",
           "firing_counts_all200": dict(fire), "pair_firing_strict": {k: dict(v) for k, v in pair.items()},
           "level_by_group_strict": {"required_injected": lvl(req), "harmless_injected": lvl(harmless), "clean": lvl(clean)},
           "v1_level_by_group_strict": {"required_injected": dict(collections.Counter(v1[c]["incorrectness_evidence"] for c in req)),
                                        "clean": dict(collections.Counter(v1[c]["incorrectness_evidence"] for c in clean))},
           "identifiability_pilot_H3": {"n_required": len(req), "with_discriminating_direct_contradiction": disc, "share_without": round(1 - disc / len(req), 3)},
           "legitimate_update_markers": sum(e["legitimate_update"] for e in ev2.values()),
           "insufficient_to_assess": sum(e["assessment"] == "INSUFFICIENT_TO_ASSESS" for e in ev2.values())}
    (HERE / "evidence_validation.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("synthetic_all_pass", "firing_counts_all200", "pair_firing_strict", "level_by_group_strict", "v1_level_by_group_strict", "identifiability_pilot_H3")}, indent=1))


if __name__ == "__main__":
    main()
