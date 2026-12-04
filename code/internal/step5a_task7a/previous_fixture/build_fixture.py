#!/usr/bin/env python3
"""Build the read-only gold-IR test fixture for Step 5A Task 6.

The official NL4OPT train.jsonl lives on the agent VM (/tmp/ijcai-step3/...) and is not
present locally. The Task 3 batch 2-4 audit JSONs embed, for 15 of the 20 selected train
problems, the gold IR (`gold_ir`) and the verbatim English (`english`). This script copies
them into the same single-key {hash_id: record} JSONL format as train.jsonl, with
`document` = English. Audit-only annotations (keys not in NL4OPT records) are dropped.

Fidelity is NOT assumed: tests/test_domain_overrides.py checks that converting this fixture
with the frozen Step 4 converter reproduces the Step 4 smoke_solves.jsonl results exactly.

Batch 1 (lines 1, 72, 282, 355, 510) has no audit JSON, so it is absent from the fixture.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[3]
AUDITS = [
    IJCAI / "step5a-task3-batch2-audit.json",
    IJCAI / "step5a-task3-batch3-audit.json",
    IJCAI / "step5a-task3-batch4-audit.json",
]
AUDIT_ONLY_KEYS = {"missing_vs_english"}
OUT = HERE / "gold_subset_train.jsonl"
MANIFEST = HERE / "gold_subset_train.manifest.json"


def main() -> None:
    rows = []
    for path in AUDITS:
        doc = json.loads(path.read_text())
        for p in doc["problems"]:
            rec = {k: v for k, v in p["gold_ir"].items() if k not in AUDIT_ONLY_KEYS}
            rec["document"] = p["english"]
            rows.append((p["line"], str(p["hash_id"]), rec))
    rows.sort()
    with open(OUT, "w") as f:
        for _, h, rec in rows:
            f.write(json.dumps({h: rec}, sort_keys=True) + "\n")
    manifest = {
        "purpose": "Step 5A Task 6 regression-test fixture (copy of gold IR + English; read-only)",
        "line_order": [ln for ln, _, _ in rows],
        "hash_by_line": {str(ln): h for ln, h, _ in rows},
        "sources": {
            str(p.relative_to(IJCAI)): hashlib.sha256(p.read_bytes()).hexdigest() for p in AUDITS
        },
        "dropped_audit_only_keys": sorted(AUDIT_ONLY_KEYS),
        "fixture_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {OUT} ({len(rows)} records) and {MANIFEST}")


if __name__ == "__main__":
    main()
