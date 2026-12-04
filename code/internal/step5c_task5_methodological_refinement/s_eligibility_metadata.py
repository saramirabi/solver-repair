#!/usr/bin/env python3
"""Section 7.1 — METADATA-ONLY eligibility census for the independent sample. Reads only the inventory metadata
(ids, partitions, alignment tiers, gold-problem hash ids) and the development id lists. Opens NO dialogue text and NO
problem statement. Writes eligibility_metadata_census.json.
Run: python3 -I -B s_eligibility_metadata.py
"""

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    inv = json.loads((I / "step5b_task2c5/injection_inventory.json").read_text())["conversations"]
    dev_conv = {c["conversation_id"] for c in jl(I / "step5c_task1_controlled_injection_100/selected_conversations.jsonl")}
    gid = lambda c: (c.get("gold_problem") or {}).get("hash_id") if isinstance(c.get("gold_problem"), dict) else None  # noqa: E731
    dev_gold = {gid(c) for c in inv if c["conversation_id"] in dev_conv}
    auth_gold = {gid(c) for c in inv if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    ev = [c for c in inv if c["partition"] == "EVALUATION"]
    ev_aligned = [c for c in ev if c["alignment_tier"] in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY") and gid(c)]
    by_gold = collections.defaultdict(list)
    for c in ev_aligned:
        by_gold[gid(c)].append(c["conversation_id"])
    overlap_dev = sorted(g for g in by_gold if g in dev_gold)
    overlap_auth = sorted(g for g in by_gold if g in auth_gold)
    fresh = [g for g in by_gold if g not in auth_gold]
    elig = json.loads((I / "step5c_task1_controlled_injection_100/selection_eligibility_audit.json").read_text())
    rate = elig["eligible_conversations"] / 287
    out = {"method": "metadata only (inventory ids, partitions, alignment tiers, gold hash ids); no dialogue or statement text opened",
           "evaluation_partition_conversations": len(ev), "aligned_with_gold_problem": len(ev_aligned),
           "alignment_tiers": dict(collections.Counter(c["alignment_tier"] for c in ev)),
           "distinct_gold_problems_aligned": len(by_gold), "gold_problems_with_multiple_conversations": sum(len(v) > 1 for v in by_gold.values()),
           "exact_overlap_with_dev100_gold_ids": len(overlap_dev), "exact_overlap_with_any_authorised_gold_id": len(overlap_auth),
           "distinct_gold_problems_disjoint_from_all_authorised": len(fresh),
           "projected_site_eligible_problems": round(len(fresh) * rate),
           "projection_basis": f"development site-eligibility rate {elig['eligible_conversations']}/287 = {rate:.3f} (Task 1); NOT verified on sealed data",
           "target_sample": 300, "sufficient_by_projection": round(len(fresh) * rate) >= 300,
           "not_yet_checked_requires_approval": ["near-duplicate statements (text similarity) between candidates and the 100 development problems",
                                                 "site eligibility rules E1-E7 (need dialogue text)", "Gold IR conversion / solve status (evaluator side)",
                                                 "conflict with the Task 2C sealed-execution plan (shared EVALUATION partition)"]}
    (HERE / "eligibility_metadata_census.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("distinct_gold_problems_aligned", "exact_overlap_with_dev100_gold_ids", "exact_overlap_with_any_authorised_gold_id",
                                          "distinct_gold_problems_disjoint_from_all_authorised", "projected_site_eligible_problems")}, indent=1))


if __name__ == "__main__":
    main()
