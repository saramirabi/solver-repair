#!/usr/bin/env python3
"""Freeze B5 rules, thresholds, assumptions and code BEFORE any comparison with consequence labels."""
import datetime, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protected import sha  # noqa: E402
out = HERE / "b5_freeze.json"
if out.exists() and "--force" not in sys.argv:
    print("exists; refusing"); raise SystemExit(1)
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
files = {f: sha(HERE / f) for f in ("b5_policy.py", "pm5.py", "b5_policy_specification.md")}
deps = {str(p.relative_to(HERE.parent)): sha(p) for p in (T2 / "d1_models.py", T2 / "dialogue_only_reconstructed_models.jsonl", T2 / "task_informed_reconstructed_models.jsonl")}
out.write_text(json.dumps({"frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                           "labels_consulted_before_freeze": False, "files": files, "dependencies": deps}, indent=1) + "\n")
print(json.dumps(files))
