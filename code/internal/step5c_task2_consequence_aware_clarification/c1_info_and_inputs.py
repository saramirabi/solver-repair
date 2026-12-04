#!/usr/bin/env python3
"""Task C — information-availability audit, and preparation of the blind reconstruction inputs (Task D).

R1 input (S1 dialogue-only): opaque id, dialogue prefix (annotations stripped), agent question. NO candidate answer.
R2 input (S2 task-informed, counterfactual): opaque id, original problem statement, agent question. NO candidate answer.
Neither input contains Gold IR, labels, injection specifications or the clean answer.
Run: python3 -I -B c1_info_and_inputs.py <scratch_dir>
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(T1))
from lib_c import CM, ML, gold_context, load_jsonl  # noqa: E402

SCRATCH = Path(sys.argv[1])
SCRATCH.mkdir(parents=True, exist_ok=True)


def oid(cid):
    return "M" + hashlib.sha256(f"step5c-task2|{cid}".encode()).hexdigest()[:10]


sel = {s["conversation_id"]: s for s in load_jsonl(T1 / "selected_conversations.jsonl")}
inj = {r["conversation_id"]: r for r in load_jsonl(T1 / "injected_conversations.jsonl")}
cln = {r["conversation_id"]: r for r in load_jsonl(T1 / "clean_control_conversations.jsonl")}
specs = {s["conversation_id"]: s for s in load_jsonl(T1 / "injection_specifications.jsonl")}
audit, r1, r2, mapping = [], [], [], {}
for cid in sorted(sel, key=oid):
    s = sel[cid]
    ctx = gold_context(s["gold_problem"])
    doc = ctx["rec"]["document"]
    prefix = inj[cid]["dialogue_prefix"]
    assert prefix == cln[cid]["dialogue_prefix"]
    occ = {o.occ_id: o for o in ctx["occ"]}
    sp = specs[cid]
    # does the statement contain the correct (reference) value of the injected parameter? (evaluation-side check only)
    stmt_q = ML.extract_quantities(doc)
    contains_ref = []
    for ch in sp["changes"]:
        if ch["occ_id"] == "OBJ.direction":
            contains_ref.append(ML.stated_sense(doc) == ctx["gold_sense"])
        else:
            contains_ref.append(any(ML.match_quantity(q, [occ[ch["occ_id"]]], ctx["units"]) for q in stmt_q))
    users = [t["user"] for t in prefix]
    prior_confirmed = [q.raw for u in users for q in ML.extract_quantities(u)]
    audit.append({"conversation_id": cid, "opaque_id": oid(cid), "source": s["source"],
                  "S1_available": {"dialogue_prefix_turns": len(prefix), "agent_question": True, "candidate_answer": True,
                                   "previously_stated_numbers_in_user_turns": prior_confirmed},
                  "S2_available_counterfactual": {"problem_statement": True, "statement_sha256": hashlib.sha256(doc.encode()).hexdigest()},
                  "statement_given_to_original_agent": ("NO (Gemini DialogueGenerator.py: the OPTIGEM agent prompt contains only the chat history; "
                                                        "the statement is given only to the client simulator)") if s["source"] == "gemini"
                                                       else "UNKNOWN (GPT archive contains no generator code)",
                  "statement_contains_reference_value_of_injected_parameter": all(contains_ref),
                  "S3_gold_reference": "not deployable; evaluation only"})
    mapping[oid(cid)] = cid
    r1.append({"case_id": oid(cid), "dialogue_so_far": [{"agent": t["agent"], "user": t["user"]} for t in prefix],
               "agent_question": inj[cid]["question"]})
    r2.append({"case_id": oid(cid), "problem_statement": doc, "agent_question": inj[cid]["question"]})
(HERE / "information_availability_audit.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in audit))
(SCRATCH / "r1_input.json").write_text(json.dumps({"cases": r1}, indent=1, ensure_ascii=False))
(SCRATCH / "r2_input.json").write_text(json.dumps({"cases": r2}, indent=1, ensure_ascii=False))
(HERE / "reconstruction_case_mapping.json").write_text(json.dumps({"about": "opaque id -> conversation (withheld from reconstruction subagents)", "mapping": mapping}, indent=1))
print(len(r1), len(r2), sum(a["statement_contains_reference_value_of_injected_parameter"] for a in audit))
