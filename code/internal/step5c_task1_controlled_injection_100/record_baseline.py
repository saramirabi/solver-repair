#!/usr/bin/env python3
"""Record sha256 of all protected project artifacts once. Refuses to overwrite without --force."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_c import PROTECTED_GLOBS, protected_hashes  # noqa: E402
out = Path(__file__).resolve().parent / "protected_baseline_sha256.json"
if out.exists() and "--force" not in sys.argv:
    print("exists; refusing"); raise SystemExit(1)
f = protected_hashes()
out.write_text(json.dumps({"globs": PROTECTED_GLOBS, "n_files": len(f), "files": f}, indent=1) + "\n")
print("recorded", len(f))
