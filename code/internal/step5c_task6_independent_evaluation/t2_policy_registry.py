#!/usr/bin/env python3
"""Section 2 — policy evaluation registry: implementation, frozen hashes (verified now), information access, origin
(original vs revised), and pre-registered role of every comparison. Writes policy_evaluation_registry.json.
Run: python3 -I -B t2_policy_registry.py
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
T5 = I / "step5c_task5_methodological_refinement"
E = I / "step5c_eval300_PENDING_APPROVAL"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ORIGIN = {"B0": ("trivial baseline", "Task 5 adapter"), "B1": ("trivial baseline", "Task 5 adapter"),
          "B2": ("original frozen", "Task 1 s5_policies.b2 (verbatim copy b2_frozen.py; identity verified Task 5 V15)"),
          "CLAUDE": ("original frozen protocol", "Task 1 s5a protocol; prompt frozen in Task 5 prompts/; decisions produced on the test sample by isolated subagents after the freeze"),
          "B4-S1": ("original frozen", "Task 2 e1_b4 (b4_freeze.json)"), "B4-S1+B2": ("original frozen", "Task 2 B4-S1 with B2 fallback"),
          "B5-H": ("original frozen", "Task 3 b5_policy (b5_freeze.json)"), "B6-E": ("original frozen", "Task 4 b6_policy (b6_freeze.json)"),
          "B6-EC": ("original frozen", "Task 4"), "B6-H": ("original frozen", "Task 4"),
          "B6-E-v2": ("revised frozen (Task 5)", "evidence_rules_v2 + Task 4 pipeline; frozen 2026-11-08T12:13Z, before any test access; design informed by development-set failure analysis"),
          "B6-EC-v2": ("revised frozen (Task 5)", "as above"), "B6-H-v2": ("revised frozen (Task 5)", "as above")}
ACCESS = {"B0": "none", "B1": "none", "B2": "S1 text (prefix, question, answer)", "CLAUDE": "S1 text via isolated subagent; pair members in different batches",
          "B4-S1": "S1 + R1 dialogue-only reconstruction", "B4-S1+B2": "S1 + R1", "B5-H": "S1 + R1",
          **{p: "S1 + R1 + semantic-mapper record (isolated subagents)" for p in ("B6-E", "B6-EC", "B6-H", "B6-E-v2", "B6-EC-v2", "B6-H-v2")}}
HOLM = [("B6-EC-v2", "B6-E-v2"), ("B6-H-v2", "B2"), ("B6-E", "B2"), ("B6-EC", "B2"), ("B6-H", "B2"), ("B5-H", "B2"), ("B4-S1+B2", "B2"),
        ("CLAUDE", "B6-E-v2"), ("B1", "B6-E-v2"), ("B0", "B6-E-v2")]
REQUESTED = [("B2", "CLAUDE"), ("B2", "B5-H"), ("B2", "B6-E"), ("B2", "B6-EC"), ("B2", "B6-H"), ("B2", "B6-E-v2"), ("B2", "B6-EC-v2"), ("B2", "B6-H-v2"),
             ("B6-E", "B6-EC"), ("B6-E-v2", "B6-EC-v2"), ("B6-H", "B6-H-v2")]


def role(a, b):
    if {a, b} == {"B6-E-v2", "B2"}:
        return "PRIMARY_CONFIRMATORY (H1, amendment A1: paired net discrimination)"
    if (a, b) in HOLM or (b, a) in HOLM:
        return "SECONDARY_CONFIRMATORY (pre-registered Holm family)"
    return "EXPLORATORY_DESCRIPTIVE (not pre-registered)"


def main():
    reg = json.loads((T5 / "policy_registry.json").read_text())
    cfg_pols = [l.strip() for l in (T5 / "evaluation_config.yaml").read_text().split("policies:")[1].split("\n")[0].strip(" []").split(",")]
    prompts = json.loads((T5 / "prompts/prompt_index.json").read_text())["prompts"]
    claude_file = E / "claude_policy/claude_policy_decisions.jsonl"
    rows = {}
    for p in reg["policies"]:
        pid = p["policy_id"]
        hashes_ok = all(sha((T5 / f).resolve()) == h for f, h in (p.get("source_hashes") or {}).items())
        rows[pid] = {"implementation": p["implementation"], "version": p["version"], "deployable": p["deployable"], "oracle_assisted": p["oracle_assisted"],
                     "counterfactual": p["counterfactual"], "parameters": p["parameters"], "source_hashes_verified_now": hashes_ok,
                     "in_prediction_run": pid in cfg_pols, "origin": ORIGIN.get(pid, ("evaluator-side / counterfactual", ""))[0],
                     "provenance": ORIGIN.get(pid, ("", p.get("notes", "")))[1], "information_access": ACCESS.get(pid, p["information_setting"])}
    rows["CLAUDE"]["frozen_outputs"] = {"file": str(claude_file.relative_to(I)), "sha256": sha(claude_file),
                                       "prompt_files": {k: v["sha256"] for k, v in prompts.items() if k.startswith("claude_policy")},
                                       "not_regenerated": True}
    out = {"n_policies_in_run": len(cfg_pols), "policies": rows,
           "v2_preregistration": "B6-*-v2 were registered in policy_registry.json and named in research_hypotheses.md / preregistered_analysis_plan.md, all frozen in the Task 5 manifest (2026-11-08T13:01Z) before the first test access (2026-11-08T23:24Z). Their DESIGN used development-set failure information (disclosed); their EVALUATION here is on untouched data.",
           "comparisons": [{"a": a, "b": b, "role": role(a, b)} for a, b in [("B6-E-v2", "B2")] + HOLM + [r for r in REQUESTED if r not in HOLM and (r[1], r[0]) not in HOLM and set(r) != {"B6-E-v2", "B2"}]],
           "not_run_by_design": {"B3": "oracle-assisted (evaluator side)", "ORACLE_CONSEQUENCE": "upper bound from labels", "B4-S2": "counterfactual (needs task statement)"}}
    (HERE / "policy_evaluation_registry.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(cfg_pols), cfg_pols, all(r["source_hashes_verified_now"] for r in rows.values()))
    for c in out["comparisons"]:
        print(c["a"], "vs", c["b"], "->", c["role"][:30])


if __name__ == "__main__":
    main()
