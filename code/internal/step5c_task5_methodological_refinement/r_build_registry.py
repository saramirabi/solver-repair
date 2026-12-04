#!/usr/bin/env python3
"""Builds policy_registry.json (identifier, implementation, inputs, setting, parameters, hashes, version, seed, flags).
Run: python3 -I -B r_build_registry.py
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1, T2, T3, T4 = "../step5c_task1_controlled_injection_100/", "../step5c_task2_consequence_aware_clarification/", "../step5c_task3_partial_model_clarification/", "../step5c_task4_evidence_consequence_clarification/"
COMMON = ["policy_adapter.py", "evaluation_runner.py"]
B6FILES = [T4 + f for f in ("b6_policy.py", "semantic_mapper.py", "evidence_extractor.py", "consequence_module.py", "information_acquisition.py")] + [T3 + "pm5.py", T2 + "d1_models.py"]


def sha(f):
    return hashlib.sha256((HERE / f).read_bytes()).hexdigest()


def P(pid, impl, files, inputs, setting, params, deployable=True, oracle=False, counterfactual=False, version="frozen", notes=""):
    return {"policy_id": pid, "implementation": impl, "source_hashes": {f: sha(f) for f in files + (COMMON if deployable else [])},
            "input_requirements": inputs, "information_setting": setting, "parameters": params, "version": version, "random_seed": None,
            "deterministic": True, "deployable": deployable, "oracle_assisted": oracle, "counterfactual": counterfactual, "notes": notes}


S1 = ["prefix", "question", "answer"]
POL = [
    P("B0", "policy_adapter.b0", [], S1, "S1", {}, notes="never clarify"),
    P("B1", "policy_adapter.b1", [], S1, "S1", {}, notes="always clarify"),
    P("B2", "b2_frozen.b2 (verbatim Task 1 s5_policies.b2)", ["b2_frozen.py", T1 + "s5_policies.py", T1 + "lib_c.py"], S1, "S1",
      {"signals": "hedge, arithmetic_inconsistency, conflict:<noun>, goal_reversal_vs_earlier, negative_value, percent_over_100, magnitude_outlier (x1000)"}),
    P("CLAUDE", "isolated Claude Code subagent policy (Task 1 s5a protocol); decisions ingested by policy_adapter.claude",
      [T1 + "s5a_prepare_claude_policy.py"], S1, "S1", {"prompt": "Task 1 claude_policy_io/policy_batch_*.json instructions (frozen)", "model": "claude-opus-5-5"},
      version="Task1-s5a", notes="external batch stage; prompt version = Task 1 frozen batch files; decisions produced outside the runner"),
    P("B4-S1", "Task 2 e1_b4.b4 on the R1 dialogue-only reconstruction", [T2 + "e1_b4.py", T2 + "d1_models.py", T2 + "b4_policy_specification.md"],
      S1 + ["r1_model"], "S1", {"delta": 0.10, "pi_band": 0.10, "pi_evidence": 0.80, "c": 0.05, "tie_loss": 0.5}),
    P("B4-S1+B2", "B4-S1, B2 when B4-S1 abstains", [T2 + "e1_b4.py", T2 + "d1_models.py", "b2_frozen.py"], S1 + ["r1_model"], "S1", {"fallback": "B2"}),
    P("B5-H", "Task 3 b5_policy.decide -> B5-H", [T3 + "b5_policy.py", T3 + "pm5.py", T3 + "b5_policy_specification.md"], S1 + ["r1_model"], "S1",
      {"rho_fragile": 0.10, "tau_R": 0.10, "p_ref": {"no_evidence": 0.10, "evidence": 0.50}, "c": 0.05}),
    P("B6-E", "Task 4 b6_policy.decide -> B6-E", B6FILES, S1 + ["r1_model", "semantic_record"], "S1", {"prior": {"NONE": 0.02, "WEAK": 0.20, "STRONG": 0.60}, "c": 0.05}),
    P("B6-EC", "Task 4 b6_policy.decide -> B6-EC", B6FILES, S1 + ["r1_model", "semantic_record"], "S1", {"prior": {"NONE": 0.02, "WEAK": 0.20, "STRONG": 0.60}, "c": 0.05}),
    P("B6-H", "Task 4 b6_policy.decide -> B6-H", B6FILES, S1 + ["r1_model", "semantic_record"], "S1", {"prior": {"NONE": 0.02, "WEAK": 0.20, "STRONG": 0.60}, "c": 0.05}),
    P("B6-E-v2", "b6v2_policies.decide_v2 -> B6-E-v2", B6FILES + ["b6v2_policies.py", "evidence_rules_v2.py"], S1 + ["r1_model", "semantic_record"], "S1",
      {"clarify_on": "DIRECT_CONTRADICTION only"}, version="v2 (Task 5)", notes="new variant; original B6-E unchanged"),
    P("B6-EC-v2", "b6v2_policies.decide_v2 -> B6-EC-v2", B6FILES + ["b6v2_policies.py", "evidence_rules_v2.py"], S1 + ["r1_model", "semantic_record"], "S1",
      {"prior": {"NONE": 0.02, "WEAK": 0.20, "STRONG": 0.60}, "c": 0.05, "level_map": "CONTRADICTION->STRONG, WEAK->WEAK"}, version="v2 (Task 5)"),
    P("B6-H-v2", "b6v2_policies.decide_v2 -> B6-H-v2", B6FILES + ["b6v2_policies.py", "evidence_rules_v2.py"], S1 + ["r1_model", "semantic_record"], "S1",
      {"prior": {"NONE": 0.02, "WEAK": 0.20, "STRONG": 0.60}, "c": 0.05}, version="v2 (Task 5)"),
    P("B3", "Task 1 s5_policies.b3 (Gold-IR skeleton + dialogue values)", [T1 + "s5_policies.py"], S1 + ["GOLD_IR_SKELETON", "injection_spec"], "ORACLE_ASSISTED",
      {"delta": 0.10}, deployable=False, oracle=True, notes="evaluator side only; structural-oracle-assisted reference"),
    P("ORACLE_CONSEQUENCE", "clarify iff consequence label requires it", [], ["consequence_label"], "ORACLE", {}, deployable=False, oracle=True,
      notes="non-deployable upper bound"),
    P("B4-S2", "Task 2 e1_b4.b4 on the R2 statement-informed reconstruction", [T2 + "e1_b4.py"], S1 + ["r2_model (task statement)"], "S2_COUNTERFACTUAL",
      {"as": "B4-S1"}, deployable=False, counterfactual=True, notes="secondary counterfactual analysis only; statement contains reference values"),
]


def main():
    reg = {"registry_version": "policy_registry.1.0", "primary_policy": "B6-E-v2", "primary_comparator": "B2",
           "upstream_stages": {"r1_reconstruction": "Task 2 R1 protocol (blind Claude Code subagents; inputs: prefix + question; verbatim spans)",
                               "semantic_mapping": "Task 4 mapper protocol (isolated Claude Code subagents; pair members in different batches), only when deterministic mapping fails",
                               "claude_policy": "Task 1 s5a protocol (isolated Claude Code subagents)",
                               "prompt_files": {"r1": T2 + "c1_info_and_inputs.py", "mapper": T4 + "a1_verify_and_audit.py", "claude_policy": T1 + "s5a_prepare_claude_policy.py"}},
           "policies": POL}
    (HERE / "policy_registry.json").write_text(json.dumps(reg, indent=1) + "\n")
    print(len(POL), "policies registered")


if __name__ == "__main__":
    main()
