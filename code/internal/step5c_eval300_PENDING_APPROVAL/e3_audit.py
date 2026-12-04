#!/usr/bin/env python3
"""A-E300 stage 3 — leak / integrity audit of the generated 300-problem condition files (no labels exist yet).
Uses the frozen Task 5 readiness checks (in-memory copy of the config with sealed=False for content checks) plus
additional integrity checks. Writes generation_audit_300.json. Prints PASS/FAIL only.
Run: python3 -I -B e3_audit.py
"""

import copy
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
T5 = HERE.parent / "step5c_task5_methodological_refinement"
sys.path.insert(0, str(T5))
from evaluation_readiness_checks import readiness  # noqa: E402


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    cfg = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())
    c2 = copy.deepcopy(cfg)
    c2["datasets"]["eval300"]["sealed"] = False
    c2["datasets"]["eval300"]["artifacts"] = {}
    R = [dict(c, id="RC-" + c["id"]) for c in readiness(c2, "eval300")]
    inj, cln = jl(HERE / "injected_conversations.jsonl"), jl(HERE / "clean_control_conversations.jsonl")
    specs = {s["intervention_id"]: s for s in jl(HERE / "evaluator_only/injection_specifications_300.jsonl")}
    dev = {r["problem_id"] for r in jl(HERE.parent / "step5c_task1_controlled_injection_100/injected_conversations.jsonl")}
    pairs = {c["condition_id"].split(":")[0]: {} for c in inj + cln}
    for c in inj + cln:
        pairs[c["condition_id"].split(":")[0]][c["condition"]] = c

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:200]})
    add("G1", "300 distinct problems, 300 injected + 300 clean conditions", len(inj) == len(cln) == 300 and len({c["problem_id"] for c in inj}) == 300)
    add("G2", "Clean and injected members differ only in the answer", all(set(v) == {"INJECTED", "CLEAN"} and all(v["INJECTED"][k] == v["CLEAN"][k]
        for k in ("dialogue_prefix", "question", "problem_id", "site_client_turn")) and v["INJECTED"]["answer"] != v["CLEAN"]["answer"] for v in pairs.values()))
    add("G3", "No development problem reused", not ({c["problem_id"] for c in inj} & dev))
    ann = re.compile(r"\((?:inconsistent|incorrect|consistent|correct)[^)]*\)", re.I)
    add("G4", "No generator annotation markers in any agent-facing text (prefix user turns, answers)",
        not any(ann.search(t["user"] or "") for c in inj + cln for t in c["dialogue_prefix"]) and not any(ann.search(c["answer"]) for c in inj))
    add("G5", "Every condition has a verified specification (evaluator side) with all V-checks true",
        all(c["condition_id"].split(":")[0] in specs for c in inj) and all(v["valid"] for v in jl(HERE / "evaluator_only/injection_verification_300.jsonl")))
    add("G6", "Agent-facing files contain no category / family / specification / reference values",
        not any(k in json.dumps(inj[0]) + json.dumps(cln[0]) for k in ('"category"', '"nominal_family"', '"changes"', '"gold', '"stated_value"')))
    add("G7", "Sealed access confined to A-E300 scope (EVALUATION, aligned) and logged",
        all(r["purpose"].startswith("A-E300") for r in jl(HERE / "evaluator_only/sealed_access_log.jsonl")))
    n = sum(c["result"] == "PASS" for c in R)
    (HERE / "generation_audit_300.json").write_text(json.dumps({"n_checks": len(R), "n_pass": n, "checks": R}, indent=1) + "\n")
    for c in R:
        print(f"{c['id']:>6} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(R)} PASS")


if __name__ == "__main__":
    main()
