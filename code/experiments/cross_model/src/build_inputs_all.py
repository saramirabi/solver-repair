#!/usr/bin/env python3
"""EVALUATION SIDE. Builds the blinded file for ALL 300 Eval300 problems (600 conditions): superset of cases_numeric_414.jsonl.
Case ids use the same hash formula, so completed calls on the 414 file are reused. Private map keeps scope + category."""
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
    for ver, src, suf in (("wrong", inj, ":INJ"), ("clean", cln, ":CLEAN")):
        c = src[l["intervention_id"] + suf]
        cid = "X" + hashlib.sha256(f"crossmodel-salt|{l['intervention_id']}|{ver}".encode()).hexdigest()[:12]
        cases.append({"case_id": cid, "dialogue_so_far": [{"agent": t.get("agent"), "user": t.get("user")} for t in c["dialogue_prefix"]],
                      "agent_question": c["question"], "user_answer_to_evaluate": c["answer"]})
        key[cid] = {"problem_id": l["problem_id"], "intervention_id": l["intervention_id"], "version": ver,
                    "scope": "STRICT" if l["protocol_scope"] == "V1.2_SINGLE_CHANGE" else "MULTI_PARAMETER", "category": l["category"]}
random.Random(2027).shuffle(cases)
old = {json.loads(x)["case_id"] for x in open(HERE/"inputs"/"cases_numeric_414.jsonl")}
assert old <= {c["case_id"] for c in cases}, "414 ids must be a subset"
(HERE/"inputs"/"cases_all_600.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
(HERE/"evaluation_only"/"case_key_all600.json").write_text(json.dumps(key, indent=1))
print(len(cases), "cases;", len(old), "already covered by the 414 file;", len(cases) - len(old), "new")
