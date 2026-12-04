#!/usr/bin/env python3
"""Validate and hash-freeze the policy predictions on the 300-problem sample BEFORE any consequence label exists.
Reads no labels. Writes predictions_validation_300.json and, with --freeze, predictions_freeze_manifest_300.json.
Run: python3 -I -B r_freeze_predictions.py [--freeze]
"""

import collections
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
T5 = HERE.parent / "step5c_task5_methodological_refinement"
RUN = HERE / "harness_run"
ACTIONS = {"ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    pols = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())["policies"]
    preds = jl(RUN / "predictions.jsonl")
    keys = json.loads((RUN / "private_condition_keys.json").read_text())["keys"]
    pairs = collections.Counter((p["policy_id"], p["key"]) for p in preds)
    errors = [p for p in preds if p["status"] != "OK"]
    checks = {
        "complete_13x600": len(preds) == len(pols) * 600 and {p["policy_id"] for p in preds} == set(pols) and len(keys) == 600,
        "no_duplicates": all(v == 1 for v in pairs.values()),
        "every_policy_every_condition": all(pairs[(pol, k)] == 1 for pol in pols for k in keys),
        "opaque_keys_only": all(re.fullmatch(r"K[0-9a-f]{16}", p["key"]) for p in preds) and not any(":INJ" in json.dumps(p) or ":CLEAN" in json.dumps(p) for p in preds),
        "valid_actions": all(p["action"] in ACTIONS for p in preds if p["status"] == "OK"),
        "no_labels_exist_yet": not (HERE / "evaluator_only/consequence_labels.jsonl").exists(),
    }
    dist = {pol: dict(collections.Counter(p["action"] if p["status"] == "OK" else "ERROR" for p in preds if p["policy_id"] == pol)) for pol in pols}
    rt = {pol: round(sum(p.get("runtime_s") or 0 for p in preds if p["policy_id"] == pol), 1) for pol in pols}
    out = {"checks": checks, "all_pass": all(checks.values()), "n_predictions": len(preds), "n_errors": len(errors),
           "errors_by_policy": dict(collections.Counter(p["policy_id"] for p in errors)), "action_distribution": dist, "runtime_s_by_policy": rt}
    (HERE / "predictions_validation_300.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("checks", "all_pass", "n_predictions", "n_errors", "errors_by_policy")}, indent=1))
    for pol in pols:
        print(f"{pol:10s}", dist[pol], rt[pol], "s")
    if "--freeze" in sys.argv:
        if not out["all_pass"]:
            raise SystemExit("refusing to freeze")
        files = ["harness_run/predictions.jsonl", "harness_run/failures.jsonl", "harness_run/private_condition_keys.json", "harness_run/run_manifest.json",
                 "harness_readiness_eval300.json", "predictions_validation_300.json", "A-RUN300_approval.json"]
        (HERE / "predictions_freeze_manifest_300.json").write_text(json.dumps({
            "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "stage": "policy predictions frozen BEFORE consequence labelling of the 300 perturbations",
            "files": {f: sha(HERE / f) for f in files}, "code": {f: sha(HERE / f) for f in ("r_run_policies.py", "r_freeze_predictions.py")}}, indent=1) + "\n")
        print("FROZEN")


if __name__ == "__main__":
    main()
