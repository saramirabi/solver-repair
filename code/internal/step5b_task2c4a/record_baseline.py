#!/usr/bin/env python3
"""Record sha256 of all protected project artifacts once, before validation. Refuses to overwrite without --force."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_task2c4a import PROTECTED_GLOBS, protected_hashes  # noqa: E402

out = Path(__file__).resolve().parent / "protected_baseline_sha256.json"
if out.exists() and "--force" not in sys.argv:
    print(f"{out} exists; refusing to overwrite (use --force deliberately)")
    raise SystemExit(1)
files = protected_hashes()
out.write_text(json.dumps({"globs": PROTECTED_GLOBS, "n_files": len(files), "files": files}, indent=1) + "\n")
print(f"recorded {len(files)} protected files")
