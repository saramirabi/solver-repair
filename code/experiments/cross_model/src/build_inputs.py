#!/usr/bin/env python3
"""EVALUATION SIDE. Builds the blinded case file for the cross-model questioning-agent experiment.
Scope (user instruction): mathematical errors only = the 207 strict single-change NUMERIC problems of Eval300
(objective-direction reversals excluded), wrong + clean versions = 414 cases. Case format identical to Task 6.
Writes inputs/cases_numeric_414.jsonl (agent-facing) and evaluation_only/case_key.json (private map)."""
import hashlib, json, random
from pathlib import Path
I = Path("internal"); E = I/"step5c_eval300_PENDING_APPROVAL"; T = I/"step5c_task6_independent_evaluation"
HERE = Path(__file__).resolve().parents[1]
jl = lambda p: [json.loads(x) for x in open(p) if x.strip()]
labels = jl(T/"consequence_labels_300.jsonl")
inj = {r["condition_id"]: r for r in jl(E/"injected_conversations.jsonl")}
cln = {r["condition_id"]: r for r in jl(E/"clean_control_conversations.jsonl")}
cases, key = [], {}
for l in labels:
    if l["protocol_scope"] != "V1.2_SINGLE_CHANGE" or l["category"] == "OBJECTIVE_SENSE":
        continue
    for ver, src, suf in (("wrong", inj, ":INJ"), ("clean", cln, ":CLEAN")):
        c = src[l["intervention_id"] + suf]
        cid = "X" + hashlib.sha256(f"crossmodel-salt|{l['intervention_id']}|{ver}".encode()).hexdigest()[:12]
        cases.append({"case_id": cid,
                      "dialogue_so_far": [{"agent": t.get("agent"), "user": t.get("user")} for t in c["dialogue_prefix"]],
                      "agent_question": c["question"], "user_answer_to_evaluate": c["answer"]})
        key[cid] = {"problem_id": l["problem_id"], "intervention_id": l["intervention_id"], "version": ver}
random.Random(2027).shuffle(cases)          # twins are never adjacent by construction of the order; one case per call anyway
(HERE/"inputs"/"cases_numeric_414.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
(HERE/"evaluation_only"/"case_key.json").write_text(json.dumps(key, indent=1))
print(len(cases), "cases;", len({v['problem_id'] for v in key.values()}), "problems")
