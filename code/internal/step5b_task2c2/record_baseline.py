#!/usr/bin/env python3
"""Record sha256 of all protected project artifacts (run once, before building). Read-only on everything else."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate_mappings import PROTECTED_GLOBS, protected_hashes  # noqa: E402

out = HERE / "protected_baseline_sha256.json"
if out.exists() and "--force" not in sys.argv:
    print(f"{out} exists; refusing to overwrite the baseline (use --force deliberately)")
    raise SystemExit(1)
files = protected_hashes()
out.write_text(json.dumps({"globs": PROTECTED_GLOBS, "n_files": len(files), "files": files}, indent=1) + "\n")
print(f"recorded {len(files)} protected files")
