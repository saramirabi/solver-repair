#!/usr/bin/env python3
"""Section 19 — reproducibility manifest: hashes of inputs, frozen predictions, policy versions, label code/outputs,
solver configuration, evaluation code, tables and figures. Run last: python3 -I -B t8_manifest.py"""

import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent / "step5c_eval300_PENDING_APPROVAL"
T5 = HERE.parent / "step5c_task5_methodological_refinement"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import numpy
    import scipy
    g = lambda base, fs: {f: sha(base / f) for f in fs}  # noqa: E731
    man = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__, "platform": platform.platform()},
           "frozen_inputs": g(E, ["injected_conversations.jsonl", "clean_control_conversations.jsonl", "harness_run/predictions.jsonl", "harness_run/private_condition_keys.json",
                                  "harness_run/run_manifest.json", "predictions_freeze_manifest_300.json", "upstream_freeze_manifest_300.json",
                                  "injection_dataset_freeze_manifest_300.json", "claude_policy/claude_policy_decisions.jsonl", "evaluator_only/injection_specifications_300.jsonl"]),
           "policy_versions": {"policy_registry.json": sha(T5 / "policy_registry.json"), "experiment_freeze_manifest.json": sha(T5 / "experiment_freeze_manifest.json"),
                               "evaluator.py (Task 5, frozen)": sha(T5 / "evaluator.py")},
           "label_generation": g(HERE, ["t3a_build_label_inputs.py", "labelling/label_generator.py", "labelling/independent_check.py", "t4_validate_freeze_labels.py",
                                        "consequence_label_freeze_manifest.json", "consequence_labels_300.jsonl", "solver_provenance.json", "label_validation_results.json"]),
           "solver": json.loads((HERE / "solver_provenance.json").read_text()),
           "evaluation_code": g(HERE, ["t1_freeze_audit.py", "t2_policy_registry.py", "t5_evaluate.py", "t6_figures.py", "t7_validate.py", "t8_manifest.py", "tests/test_task6.py"]),
           "random_seeds": {"bootstrap": 2027, "primary_resamples": 10000, "secondary_resamples": 2000, "randomisation_test": "seed 2027, 2000 sign flips"},
           "outputs": g(HERE, sorted(str(p.relative_to(HERE)) for p in HERE.glob("*") if p.suffix in (".json", ".jsonl", ".csv", ".md") and p.name != "task6_reproducibility_manifest.json")),
           "figures": g(HERE, sorted(str(p.relative_to(HERE)) for p in (HERE / "figures").glob("*"))),
           "reproduce": ["python3 -I -B t1_freeze_audit.py", "python3 -I -B t2_policy_registry.py", "python3 -I -B t3a_build_label_inputs.py",
                         "python3 -I -B labelling/label_generator.py", "python3 -I -B labelling/independent_check.py", "python3 -I -B t4_validate_freeze_labels.py --freeze",
                         "python3 -I -B t5_evaluate.py", "python3 -I -B t6_figures.py", "python3 -I -B t7_validate.py", "python3 -B -m pytest -q -p no:cacheprovider tests"]}
    (HERE / "task6_reproducibility_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(len(man["outputs"]), "outputs,", len(man["figures"]), "figures hashed")


if __name__ == "__main__":
    sys.exit(main())
