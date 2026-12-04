#!/usr/bin/env python3
"""Policy runs on the independent 300-problem sample (approval A-RUN300: user "Run the policies").
Does NOT modify any frozen file: the frozen evaluation_config.yaml is loaded and only the in-memory copy has
datasets.eval300.sealed = False. Before running it verifies every freeze (Task 5 manifest, dataset, upstream) and runs
the full Task 5 readiness checks on eval300 (must be all PASS). Uses the frozen runner `run()` unchanged.
Resume-safe (the runner skips existing predictions). No labels are read.
Run: python3 -I -B r_run_policies.py
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
T5 = HERE.parent / "step5c_task5_methodological_refinement"
sys.path.insert(0, str(T5))
import evaluation_runner as ER  # noqa: E402
from evaluation_readiness_checks import readiness  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    appr = json.loads((HERE / "A-RUN300_approval.json").read_text())
    assert appr["approval_id"] == "A-RUN300"
    m5 = json.loads((T5 / "experiment_freeze_manifest.json").read_text())
    bad = [f for f, h in m5["files"].items() if sha((T5 / f).resolve()) != h]
    for man in ("injection_dataset_freeze_manifest_300.json", "upstream_freeze_manifest_300.json"):
        bad += [f for f, h in json.loads((HERE / man).read_text())["files"].items() if sha(HERE / f) != h]
    if bad:
        raise SystemExit(f"freeze violated: {bad[:5]}")
    cfg = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())
    run_cfg = copy.deepcopy(cfg)
    run_cfg["datasets"]["eval300"]["sealed"] = False            # in-memory only (A-RUN300); file unchanged
    checks = readiness(run_cfg, "eval300")
    (HERE / "harness_readiness_eval300.json").write_text(json.dumps({"checks": checks}, indent=1) + "\n")
    if not all(c["result"] == "PASS" for c in checks):
        raise SystemExit(f"readiness failed: {[c for c in checks if c['result'] != 'PASS']}")
    out = HERE / "harness_run"
    n, f = ER.run(run_cfg, "eval300", None, out)
    print(json.dumps({"new_predictions": n, "failures": f, "readiness": f"{len(checks)}/{len(checks)} PASS"}))


if __name__ == "__main__":
    main()
