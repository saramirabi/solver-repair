#!/usr/bin/env python3
"""Section 13 — experimental freeze manifest. Hashes every component that defines the independent evaluation and records
the freeze status. Status is CONDITIONAL_FREEZE while prerequisites remain open (never READY by default).
Run: python3 -I -B x_freeze.py
"""

import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


GROUPS = {
    "policies_and_registry": ["policy_registry.json", "policy_adapter.py", "b2_frozen.py", "b6v2_policies.py", "evidence_rules_v2.py"],
    "prompts": ["prompts/prompt_index.json", "prompts/claude_policy_prompt_v1_batch1.txt", "prompts/r1_reconstruction_prompt_v1.txt",
                "prompts/semantic_mapper_prompt_v1_batch1.txt", "prompts/r2_reconstruction_prompt_v1_COUNTERFACTUAL.txt"],
    "evidence_rules": ["evidence_freeze.json", "evidence_rule_changes.md", "evidence_failure_audit.md"],
    "costs_calibration_utility": ["cost_and_recovery_assumptions.json", "calibration_protocol.md", "utility_definition.md"],
    "hypotheses_and_analysis_plans": ["research_hypotheses.md", "preregistration_amendment_A1.md", "preregistered_analysis_plan.md", "statistical_analysis_plan.md",
                                      "power_precision_analysis.py", "power_precision_report.md"],
    "dataset_eligibility_and_perturbation": ["evaluation_protocol_300.md", "sample_selection_protocol.md", "perturbation_protocol.md", "information_access_matrix.md",
                                             "s_eligibility_metadata.py", "eligibility_metadata_census.json",
                                             "../step5c_task1_controlled_injection_100/s1_select.py", "../step5c_task1_controlled_injection_100/s2_perturb.py",
                                             "../step5c_task1_controlled_injection_100/s4_consequences.py"],
    "interactive_protocol": ["interactive_evaluation_protocol.md", "user_behavior_assumptions.json", "simulation_sensitivity_plan.md"],
    "harness": ["evaluation_runner.py", "evaluator.py", "evaluation_config.yaml", "evaluation_schema.json", "evaluation_readiness_checks.py"],
    "semantic_mapping_versions": ["../step5c_task4_evidence_consequence_clarification/semantic_mapper.py", "mapping_annotation_guidelines.md",
                                  "mapping_annotation_analysis.py", "mapping_validation_status.json"],
}
SEEDS = {"selection": 20270300, "perturbation": 20270301, "interactive_simulator": 20270302, "bootstrap": 2027, "annotation_sampling": "sha256-ordered (t5ann|, t5pick|)"}
BLOCKERS = [
    {"id": "B1", "blocker": "Human mapping validation not done (HUMAN_VALIDATION_PENDING); mapping accuracy cannot be claimed", "resolution": "two annotators + adjudication on mapping_annotation_sample.csv"},
    {"id": "B2", "blocker": "Access to the sealed EVALUATION partition for sample selection, near-duplicate check, site eligibility and perturbation is not approved", "resolution": "user approval A-E300 (and coordination with the pending Task 2C sealed-execution plan A-S1)"},
    {"id": "B3", "blocker": "Protocol decisions D1-D7 remain PENDING_USER_APPROVAL (D1 governs multi-parameter scope)", "resolution": "user decision"},
    {"id": "B4", "blocker": "Priors are illustrative, not calibrated; no independent calibration data", "resolution": "accept as declared + sensitivity (default) or approve a separate calibration split"},
    {"id": "B5", "blocker": "Primary contrast underpowered for the pilot effect (MDE 0.108 vs pilot 0.064 at n=300)", "resolution": "accept and report MDE (default) or enlarge to ~500 problems"},
    {"id": "B6", "blocker": "Upstream subagent stages (R1 reconstruction, semantic mapping, Claude policy) are model-run and not bit-reproducible; their outputs must be generated once and hash-frozen before policy runs", "resolution": "procedural (documented in evaluation_protocol_300.md)"},
    {"id": "B7", "blocker": "Interactive simulator (user types) designed but not implemented or tested", "resolution": "secondary analysis only; implement and validate before running the interactive setting"},
]


def main():
    files = {}
    for g, fs in GROUPS.items():
        for f in fs:
            files[f] = sha((HERE / f).resolve())
    import numpy
    import scipy
    import yaml
    man = {"manifest_version": "experiment_freeze_manifest.1.0", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "freeze_status": "CONDITIONAL_FREEZE", "groups": GROUPS, "files": files, "random_seeds": SEEDS,
           "policy_versions": {p["policy_id"]: p["version"] for p in json.loads((HERE / "policy_registry.json").read_text())["policies"]},
           "evidence_rule_version": "evidence_rules_v2.0", "runner_version": "evaluation_runner.1.0", "adapter_version": "policy_adapter.1.0",
           "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__, "pyyaml": yaml.__version__,
                           "solver": "SciPy milp (HiGHS) via Step 5B backends", "platform": platform.platform()},
           "blockers": BLOCKERS, "not_executed": ["300-problem selection", "perturbation generation", "upstream subagent stages on new data", "policy runs on new data", "interactive simulation"]}
    (HERE / "experiment_freeze_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(man["freeze_status"], len(files), "files hashed")


if __name__ == "__main__":
    main()
