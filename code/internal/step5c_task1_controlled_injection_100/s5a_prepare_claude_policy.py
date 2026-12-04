#!/usr/bin/env python3
"""Prepare the restricted inputs for the Claude Code policy evaluation (two isolated subagents).

Each batch contains every conversation exactly once (INJECTED or CLEAN by seeded coin; batch 2 gets the complement),
so no subagent ever sees both answers of one conversation. Inputs carry only an opaque condition id, the
agent-facing dialogue prefix (annotations stripped), the agent question and the candidate answer. The mapping from
opaque ids to conditions is kept in this directory and is NOT given to the subagents.

Run: python3 -I -B s5a_prepare_claude_policy.py <output_dir_for_policy_inputs>
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import dump, hk, load_jsonl  # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
inj = {r["conversation_id"]: r for r in load_jsonl(HERE / "injected_conversations.jsonl")}
cln = {r["conversation_id"]: r for r in load_jsonl(HERE / "clean_control_conversations.jsonl")}
mapping, batches = {}, {1: [], 2: []}
for cid in sorted(inj, key=lambda c: hk("policy-order", c)):
    first = inj[cid] if int(hk("policy-coin", cid)[:8], 16) % 2 == 0 else cln[cid]
    second = cln[cid] if first is inj[cid] else inj[cid]
    for b, row in ((1, first), (2, second)):
        oid = "P" + hk("opaque", row["condition_id"])[:10]
        mapping[oid] = {"condition_id": row["condition_id"], "batch": b}
        batches[b].append({"case_id": oid,
                           "dialogue_so_far": [{"agent": t["agent"], "user": t["user"]} for t in row["dialogue_prefix"]],
                           "agent_question": row["question"], "user_answer_to_evaluate": row["answer"]})
for b, rows in batches.items():
    rows.sort(key=lambda r: r["case_id"])
    (out_dir / f"policy_batch_{b}.json").write_text(json.dumps({"cases": rows}, indent=1, ensure_ascii=False))
dump("claude_policy_case_mapping.json", {"about": "opaque case id -> condition (withheld from the policy subagents)", "mapping": mapping,
                                         "input_files": {b: str(out_dir / f"policy_batch_{b}.json") for b in batches}})
print({b: len(r) for b, r in batches.items()})
