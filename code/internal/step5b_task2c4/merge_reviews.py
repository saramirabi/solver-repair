#!/usr/bin/env python3
"""Deterministic merge of two independent, blind human reviews (Task 2C-4 procedure; NOT run in Task 2C-4).

Usage (only after both reviewers have returned completed files):
  python3 -I merge_reviews.py reviewer_A_completed.csv reviewer_B_completed.csv  -> merged_human_reviews.json

Rules (fixed before any human decision exists):
 1. Both files must contain exactly the review_item_ids of human_review_package.json, once each.
 2. Every decision column except decision_notes must be non-empty in both files; the reviewer codes must differ.
 3. Per item and per decision field: AGREE if the normalised values (strip, upper-case, sorted ';'-separated lists for
    decision_mapped_occurrence_ids) are equal, otherwise DISAGREE.
 4. An item is RESOLVED only if mapping, correctness and eligibility all AGREE; otherwise it is sent to a third-person
    adjudication queue. The AI-analyst judgment is never used as a tie-breaker.
 5. No agreement statistic is computed by this script; computing one is a separate, pre-registered step.
The script refuses to run on the blank templates.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_task2c4 import DECISION_COLUMNS  # noqa: E402

KEY = ["decision_mapping_status", "decision_correctness_status", "decision_intervention_eligibility"]
REQUIRED = [c for c in DECISION_COLUMNS if c != "decision_notes"]


class MergeError(Exception):
    pass


def _norm(col, v):
    v = (v or "").strip()
    if col == "decision_mapped_occurrence_ids":
        return ";".join(sorted(x.strip() for x in v.split(";") if x.strip()))
    return v.upper() if col.startswith("decision_") and col not in ("decision_interpretation", "decision_stated_value") else v


def load(path, expected_ids):
    rows = list(csv.DictReader(open(path, newline="")))
    ids = [r["review_item_id"] for r in rows]
    if sorted(ids) != sorted(expected_ids) or len(set(ids)) != len(ids):
        raise MergeError(f"{path}: review_item_ids do not match the package")
    empty = [(r["review_item_id"], c) for r in rows for c in REQUIRED if not (r.get(c) or "").strip()]
    if empty:
        raise MergeError(f"{path}: {len(empty)} required decision cells are empty (e.g. {empty[:3]}); refusing to merge")
    codes = {r["reviewer_code"].strip() for r in rows}
    if len(codes) != 1:
        raise MergeError(f"{path}: expected one reviewer_code, got {sorted(codes)}")
    return {r["review_item_id"]: r for r in rows}, codes.pop()


def merge(path_a, path_b):
    pkg = json.loads((HERE / "human_review_package.json").read_text())
    ids = [it["review_item_id"] for it in pkg["items"]]
    a, ca = load(path_a, ids)
    b, cb = load(path_b, ids)
    if ca == cb:
        raise MergeError("reviewer codes must differ")
    out = []
    for i in sorted(ids):
        fields = {c: {"A": a[i][c], "B": b[i][c],
                      "status": "AGREE" if _norm(c, a[i][c]) == _norm(c, b[i][c]) else "DISAGREE"} for c in REQUIRED[2:]}
        resolved = all(fields[c]["status"] == "AGREE" for c in KEY)
        out.append({"review_item_id": i, "fields": fields,
                    "merge_status": "RESOLVED" if resolved else "NEEDS_THIRD_PERSON_ADJUDICATION",
                    "final_human_decision": {c: _norm(c, a[i][c]) for c in KEY} if resolved else None})
    return {"reviewer_codes": [ca, cb], "n_items": len(out), "items": out, "agreement_statistics": None}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    try:
        res = merge(sys.argv[1], sys.argv[2])
    except MergeError as e:
        print(f"REFUSED: {e}")
        raise SystemExit(1)
    (HERE / "merged_human_reviews.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"merged {res['n_items']} items")
