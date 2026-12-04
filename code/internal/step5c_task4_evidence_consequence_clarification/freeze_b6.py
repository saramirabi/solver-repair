#!/usr/bin/env python3
"""Freeze B6 code, specification and the semantic-mapper outputs BEFORE any comparison with consequence labels."""
import datetime, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protected import sha  # noqa: E402
out = HERE / "b6_freeze.json"
if out.exists() and "--force" not in sys.argv:
    print("exists; refusing"); raise SystemExit(1)
files = ["b6_policy.py", "semantic_mapper.py", "evidence_extractor.py", "consequence_module.py", "information_acquisition.py", "b6_policy_specification.md",
         "simulated_user.py", "semantic_mapper_freeze.json", "semantic_mapper_io/mapper_output_batch1.json", "semantic_mapper_io/mapper_output_batch2.json"]
out.write_text(json.dumps({"frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                           "labels_consulted_before_freeze": False, "files": {f: sha(HERE / f) for f in files}}, indent=1) + "\n")
print("frozen", len(files))
