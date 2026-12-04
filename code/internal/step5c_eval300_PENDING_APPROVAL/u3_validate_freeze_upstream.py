#!/usr/bin/env python3
"""Validate and hash-freeze the upstream agent-side artifacts of the 300-problem evaluation (no labels exist or are read).
Checks input isolation, completeness, provenance and pair separation; writes upstream_validation_300.json and, with
--freeze, upstream_freeze_manifest_300.json. Run: python3 -I -B u3_validate_freeze_upstream.py [--freeze]
"""

import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step5c_task4_evidence_consequence_clarification"))
import semantic_mapper as SM  # noqa: E402


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:200]})
    conds = {c["condition_id"]: c for c in jl(HERE / "injected_conversations.jsonl") + jl(HERE / "clean_control_conversations.jsonl")}
    maps = json.loads((HERE / "evaluator_only/upstream_id_maps.json").read_text())
    r1in = [c for b in (1, 2, 3) for c in json.loads((HERE / f"r1/r1_input_batch{b}.json").read_text())["cases"]]
    inj_by_conv = {c["conversation_id"]: c for c in conds.values() if c["condition"] == "INJECTED"}
    exact = all([{"agent": t["agent"], "user": t["user"]} for t in inj_by_conv[maps["r1"][c["case_id"]]]["dialogue_prefix"]] == c["dialogue_so_far"]
                and c["agent_question"] == inj_by_conv[maps["r1"][c["case_id"]]]["question"] for c in r1in)
    repeated = sum(any(cc["answer"] in t["user"] for t in c["dialogue_so_far"]) for c in r1in
                   for cc in conds.values() if cc["conversation_id"] == maps["r1"][c["case_id"]])
    add("U1", "R1 inputs = exactly the condition prefix + question (no target-turn content), ids opaque, 300 conversations",
        len(r1in) == 300 and all(set(c) == {"case_id", "dialogue_so_far", "agent_question"} for c in r1in) and exact
        and all(c["case_id"].startswith("M") for c in r1in),
        f"info: {repeated} answers also appear verbatim in an earlier user turn of the original dialogue (legitimate prefix content)")
    r1 = jl(HERE / "r1/partial_models.jsonl")
    add("U2", "R1 outputs complete and provenance-enforced (non-verbatim values nulled)",
        len(r1) == 300 and all(r["model"] is not None for r in r1) and all("BLIND_RECONSTRUCTION" in r["provenance"] for r in r1))
    pin = [c for b in range(1, 7) for c in json.loads((HERE / f"claude_policy/policy_batch_{b}.json").read_text())["cases"]]
    groups = {}
    for oid, v in maps["claude_policy"].items():
        groups.setdefault(v["condition_id"].split(":")[0], set()).add("A" if v["batch"] <= 3 else "B")
    add("U3", "Claude-policy inputs isolated: own answer only, opaque ids, pair members in different batch groups",
        len(pin) == 600 and all(set(c) == {"case_id", "dialogue_so_far", "agent_question", "user_answer_to_evaluate"} for c in pin)
        and all(len(g) == 2 for g in groups.values())
        and all(c["user_answer_to_evaluate"] == conds[maps["claude_policy"][c["case_id"]]["condition_id"]]["answer"] for c in pin))
    dec = jl(HERE / "claude_policy/claude_policy_decisions.jsonl")
    add("U4", "Claude-policy decisions complete (600, valid labels, one per condition)",
        len(dec) == 600 and len({d["condition_id"] for d in dec}) == 600 and all(d["decision"] in ("CLARIFY", "ACCEPT") for d in dec))
    pm = json.loads((HERE / "evaluator_only/mapper_private_map.json").read_text())
    min_ = {c["case_id"]: c for name in pm["parts"] for c in json.loads((HERE / f"mapper/mapper_input_{name}.json").read_text())["cases"]}
    grp = {}
    for name in pm["parts"]:
        for c in json.loads((HERE / f"mapper/mapper_input_{name}.json").read_text())["cases"]:
            grp.setdefault(pm["mapping"][c["case_id"]].split(":")[0], set()).add(name[:2])
    add("U5", "Mapper inputs isolated: own answer only; pair members never in the same group",
        all(set(c) == {"case_id", "dialogue_so_far", "agent_question", "user_answer", "agent_partial_model"} for c in min_.values())
        and all(c["user_answer"] == conds[pm["mapping"][oid]]["answer"] for oid, c in min_.items())
        and all(len(grp[k]) == sum(pm["mapping"][o].split(":")[0] == k for o in pm["mapping"]) for k in grp))
    mout = {r["case_id"]: r for g in (1, 2) for r in json.loads((HERE / f"mapper/mapper_output_batch{g}.json").read_text())["cases"]}
    r1m = {r["conversation_id"]: r["model"] for r in r1}
    probs = 0
    for oid, rec in mout.items():
        c = conds[pm["mapping"][oid]]
        good, p = SM.validate_semantic(rec, r1m.get(c["conversation_id"]), c["dialogue_prefix"], c["question"], c["answer"])
        probs += len(p)
    add("U6", "Mapper outputs cover every deterministic-failure condition (validation problems are counted, not repaired)",
        set(mout) == set(pm["mapping"]), {"returned": len(mout), "expected": len(pm["mapping"]), "validation_problems": probs})
    fz = json.loads((HERE / "injection_dataset_freeze_manifest_300.json").read_text())
    add("U7", "Generated dataset unchanged since its freeze", all(sha(HERE / f) == h for f, h in fz["files"].items()))
    n = sum(c["result"] == "PASS" for c in R)
    summary = {"answers_repeating_an_earlier_user_turn": repeated, "r1_complete_before_answer": sum(r["complete_before_answer"] for r in r1), "claude_clarify": sum(d["decision"] == "CLARIFY" for d in dec),
               "mapper_cases": len(mout), "mapper_validation_problems": probs}
    (HERE / "upstream_validation_300.json").write_text(json.dumps({"n_checks": len(R), "n_pass": n, "checks": R, "summary": summary}, indent=1) + "\n")
    for c in R:
        print(f"{c['id']} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(R)} PASS", summary)
    if "--freeze" in sys.argv:
        if n != len(R):
            raise SystemExit("refusing to freeze: validation failures")
        files = sorted(str(p.relative_to(HERE)) for d in ("r1", "claude_policy", "mapper", "prompts_used") for p in (HERE / d).rglob("*") if p.is_file())
        files += ["evaluator_only/upstream_id_maps.json", "evaluator_only/mapper_private_map.json", "upstream_validation_300.json"]
        (HERE / "upstream_freeze_manifest_300.json").write_text(json.dumps({
            "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "stage": "upstream agent-side artifacts (R1, Claude policy, semantic mapper) BEFORE any deterministic policy run or consequence labelling",
            "files": {f: sha(HERE / f) for f in files}, "code": {f: sha(HERE / f) for f in ("u1_build_inputs.py", "u2_postprocess.py", "u3_validate_freeze_upstream.py")}},
            indent=1) + "\n")
        print("FROZEN", len(files))


if __name__ == "__main__":
    main()
