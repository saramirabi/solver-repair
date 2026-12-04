#!/usr/bin/env python3
"""Upstream stage inputs (approved: "Start those runs"). Builds, from the frozen agent-facing condition files only:
  r1/r1_input_batch{1..3}.json        R1 blind reconstruction inputs (prefix + question; no answers), 100 conversations each
  claude_policy/policy_batch_{1..6}.json  Claude-policy inputs, 100 conditions each; the two members of a pair are always in
                                       different batch groups (batches 1-3 vs 4-6), assigned by seeded coin (Task 1 s5a rule)
  prompts_used/*.txt                   the frozen Task 5 prompts with ONLY file paths / counts substituted
Opaque ids; private id maps go to evaluator_only/. Run: python3 -I -B u1_build_inputs.py
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parent / "step5c_task5_methodological_refinement/prompts"
OLD_SCRATCH = "<scratch>"


def h(*p):
    return hashlib.sha256("|".join(["eval300-upstream", *map(str, p)]).encode()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    fz = json.loads((HERE / "injection_dataset_freeze_manifest_300.json").read_text())
    for f, x in fz["files"].items():
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == x, f"dataset changed: {f}"
    inj = {r["conversation_id"]: r for r in jl(HERE / "injected_conversations.jsonl")}
    cln = {r["conversation_id"]: r for r in jl(HERE / "clean_control_conversations.jsonl")}
    for d in ("r1", "claude_policy", "prompts_used", "evaluator_only"):
        (HERE / d).mkdir(exist_ok=True)
    # ---- R1 inputs (per conversation; identical prefix/question in both conditions)
    convs = sorted(inj, key=lambda c: h("r1-order", c))
    r1map = {}
    r1_template = (PROMPTS / "r1_reconstruction_prompt_v1.txt").read_text()
    for b in range(3):
        rows = []
        for c in convs[b * 100:(b + 1) * 100]:
            oid = "M" + h("r1", c)[:10]
            r1map[oid] = c
            rows.append({"case_id": oid, "dialogue_so_far": [{"agent": t["agent"], "user": t["user"]} for t in inj[c]["dialogue_prefix"]],
                         "agent_question": inj[c]["question"]})
        rows.sort(key=lambda r: r["case_id"])
        (HERE / f"r1/r1_input_batch{b + 1}.json").write_text(json.dumps({"cases": rows}, indent=1, ensure_ascii=False))
        p = r1_template.replace(f"{OLD_SCRATCH}/recon/r1_input.json", str(HERE / f"r1/r1_input_batch{b + 1}.json")) \
                       .replace(f"{OLD_SCRATCH}/recon/r1_work/", str(HERE / f"r1/work_batch{b + 1}") + "/") \
                       .replace(f"{OLD_SCRATCH}/recon/r1_models.jsonl", str(HERE / f"r1/r1_models_batch{b + 1}.jsonl"))
        assert OLD_SCRATCH not in p
        (HERE / f"prompts_used/r1_batch{b + 1}.txt").write_text(p)
    # ---- Claude-policy batches (pair members in different groups)
    cl_template = (PROMPTS / "claude_policy_prompt_v1_batch1.txt").read_text()
    groups = {"A": [], "B": []}
    for c in sorted(inj, key=lambda c: h("policy-order", c)):
        first = inj[c] if int(h("policy-coin", c)[:8], 16) % 2 == 0 else cln[c]
        second = cln[c] if first is inj[c] else inj[c]
        groups["A"].append(first)
        groups["B"].append(second)
    pmap = {}
    for gi, g in enumerate(("A", "B")):
        for k in range(3):
            b = gi * 3 + k + 1
            rows = []
            for row in groups[g][k * 100:(k + 1) * 100]:
                oid = "P" + h("opaque", row["condition_id"])[:10]
                pmap[oid] = {"condition_id": row["condition_id"], "batch": b}
                rows.append({"case_id": oid, "dialogue_so_far": [{"agent": t["agent"], "user": t["user"]} for t in row["dialogue_prefix"]],
                             "agent_question": row["question"], "user_answer_to_evaluate": row["answer"]})
            rows.sort(key=lambda r: r["case_id"])
            (HERE / f"claude_policy/policy_batch_{b}.json").write_text(json.dumps({"cases": rows}, indent=1, ensure_ascii=False))
            p = cl_template.replace(f"{OLD_SCRATCH}/policy_inputs/policy_batch_1.json", str(HERE / f"claude_policy/policy_batch_{b}.json")) \
                           .replace(f"{OLD_SCRATCH}/policy_inputs/decisions_batch_1.jsonl", str(HERE / f"claude_policy/decisions_batch_{b}.jsonl"))
            assert OLD_SCRATCH not in p
            (HERE / f"prompts_used/claude_policy_batch{b}.txt").write_text(p)
    (HERE / "evaluator_only/upstream_id_maps.json").write_text(json.dumps({"note": "PRIVATE: never given to subagents or policies",
                                                                           "r1": r1map, "claude_policy": pmap}, indent=1) + "\n")
    print({"r1_batches": 3, "r1_cases": len(r1map), "policy_batches": 6, "policy_cases": len(pmap)})


if __name__ == "__main__":
    main()
