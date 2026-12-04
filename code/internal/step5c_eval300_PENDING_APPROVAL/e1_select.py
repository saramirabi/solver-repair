#!/usr/bin/env python3
"""A-E300 stage 1 — eligibility (sample_selection_protocol.md P1-P6) and stratified draw of 300 problems (seed 20270300).
GENERATOR SIDE. Outcome-blind: no perturbation, no solver run on any modified model, no policy output consulted.
Prints counts only. Outputs: evaluator_only/selection_eligibility_audit_300.json, evaluator_only/selected_300.jsonl,
selection_manifest_300.json (ids + counts, no text).
Run: python3 -I -B e1_select.py
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(T1))
from lib_c import NumericBackend, gold_context, lib6  # noqa: E402
from s1_select import sites_for  # noqa: E402  (frozen Task 1 site rules E1-E7)
from sealed_loader import load_evaluation_turns  # noqa: E402

SEED = "20270300"
TARGET = 300
FLOOR = 20
JACCARD_MAX = 0.80
CATS = ["OBJECTIVE_COEFFICIENT", "CONSTRAINT_COEFFICIENT", "RHS_RESOURCE_LIMIT", "VARIABLE_BOUND", "OBJECTIVE_SENSE", "MULTI_PARAMETER"]


def h(*p):
    return hashlib.sha256("|".join([SEED, *map(str, p)]).encode()).hexdigest()


def grams(text, n=5):
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def jacc(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def main():
    inv = lib6.inventory()["conversations"]
    gid = lambda c: (c.get("gold_problem") or {}).get("hash_id") if isinstance(c.get("gold_problem"), dict) else None  # noqa: E731
    auth_gold = {gid(c) for c in inv if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    dev = [json.loads(l) for l in (T1 / "selected_conversations.jsonl").read_text().splitlines() if l.strip()]
    dev_grams = [grams(gold_context(s["gold_problem"])["rec"]["document"]) for s in dev]
    audit = collections.Counter()
    nb = NumericBackend()
    # P1
    cand = [c for c in inv if c["partition"] == "EVALUATION" and c["alignment_tier"] in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY") and gid(c)]
    audit["P1_pass_conversations"] = len(cand)
    # P2
    cand2 = [c for c in cand if gid(c) not in auth_gold]
    audit["P2_excluded_overlap_with_authorised"] = len(cand) - len(cand2)
    # P3 + P4 per gold problem
    by_problem = collections.defaultdict(list)
    for c in cand2:
        by_problem[f"{c['gold_problem']['split']}#{c['gold_problem']['line']}"].append(c)
    max_sim, ok_problem, ctxs = {}, set(), {}
    for pid, cs in sorted(by_problem.items()):
        ctx = gold_context(cs[0]["gold_problem"])
        if ctx is None:
            audit["P4_excluded_gold_conversion_failed"] += 1
            continue
        g = grams(ctx["rec"]["document"])
        s = max(jacc(g, d) for d in dev_grams)
        max_sim[pid] = round(s, 4)
        if s >= JACCARD_MAX:
            audit["P3_excluded_near_duplicate"] += 1
            continue
        if nb.minimize(ctx["model"].canonical_problem()).status != "OPTIMAL":
            audit["P4_excluded_gold_not_optimal"] += 1
            continue
        ok_problem.add(pid)
        ctxs[pid] = ctx
    audit["problems_after_P1_P4"] = len(ok_problem)
    # P5 sites (sealed text read here, logged) and P6 one conversation per problem
    frame, site_audit = {}, collections.Counter()
    for pid in sorted(ok_problem):
        best = None
        for c in sorted(by_problem[pid], key=lambda c: h("conv", c["conversation_id"])):
            turns, _ = load_evaluation_turns(c, "A-E300 P5 site eligibility")
            sites, a = sites_for(c, turns, ctxs[pid])
            site_audit.update(a)
            if sites:
                best = (c, sites, len(turns))
                break                                   # P6: first eligible conversation in seeded order
        if best is None:
            audit["P5_excluded_no_eligible_site"] += 1
            continue
        c, sites, nt = best
        frame[pid] = {"problem_id": pid, "conversation_id": c["conversation_id"], "source": c["source"], "gold_problem": c["gold_problem"],
                      "sites": sites, "n_turns": nt, "n_vars": ctxs[pid]["model"].n, "n_constraints": len(ctxs[pid]["model"].A),
                      "integer": any(ctxs[pid]["model"].integrality)}
    audit["eligible_problems_frame"] = len(frame)
    # allocation (proportional to eligible-site frequency; floor rule)
    f = collections.Counter(s["category"] for p in frame.values() for s in p["sites"])
    support = {c: sorted([p for p in frame if any(s["category"] == c for s in frame[p]["sites"])], key=lambda p: h("order", c, p)) for c in CATS}
    alloc = {c: len(support[c]) for c in CATS if len(support[c]) < FLOOR}
    rest = [c for c in CATS if c not in alloc]
    R = TARGET - sum(alloc.values())
    tot = sum(f[c] for c in rest)
    raw = {c: R * f[c] / tot for c in rest}
    base = {c: int(raw[c]) for c in rest}
    left = R - sum(base.values())
    for c in sorted(rest, key=lambda c: (-(raw[c] - base[c]), c))[:left]:
        base[c] += 1
    alloc.update(base)
    # assignment: scarcest category first, seeded order, one category per problem
    assigned, achieved = {}, {}
    for c in sorted(CATS, key=lambda c: (len(support[c]), CATS.index(c))):
        got = 0
        for p in support[c]:
            if got >= alloc[c]:
                break
            if p not in assigned:
                assigned[p] = c
                got += 1
        achieved[c] = got
    deficit = TARGET - len(assigned)
    redistributed = collections.Counter()
    for c in sorted(rest, key=lambda c: -f[c]):
        for p in support[c]:
            if deficit <= 0:
                break
            if p not in assigned:
                assigned[p] = c
                redistributed[c] += 1
                deficit -= 1
    selected = []
    for p, c in assigned.items():
        cands = [s for s in frame[p]["sites"] if s["category"] == c]
        site = min(cands, key=lambda s: h("site", p, s["k"], ",".join(s["occ_ids"])))     # uniform seeded draw (protocol)
        selected.append({**{k: v for k, v in frame[p].items() if k != "sites"}, "category": c, "site": site,
                         "n_eligible_sites_in_conversation": len(frame[p]["sites"]),
                         "alternative_sites_same_category": sorted([s for s in cands if s is not site], key=lambda s: h("site", p, s["k"], ",".join(s["occ_ids"])))})
    selected.sort(key=lambda s: h("final", s["problem_id"]))
    reserve = []
    for c in CATS:                                      # outcome-blind reserve for replacement (next unselected problems, seeded order)
        for p in [p for p in support[c] if p not in assigned][:25]:
            cands = sorted([s for s in frame[p]["sites"] if s["category"] == c], key=lambda s: h("site", p, s["k"], ",".join(s["occ_ids"])))
            reserve.append({**{k: v for k, v in frame[p].items() if k != "sites"}, "category": c, "site": cands[0],
                            "alternative_sites_same_category": cands[1:], "reserve_rank": len([r for r in reserve if r["category"] == c])})
    (HERE / "evaluator_only/reserve_300.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reserve))
    counts = collections.Counter(s["category"] for s in selected)
    (HERE / "evaluator_only/selection_eligibility_audit_300.json").write_text(json.dumps({
        "protocol": "sample_selection_protocol.md P1-P6 (Task 5, frozen)", "funnel": dict(audit), "site_rule_exclusions": dict(site_audit),
        "near_duplicate": {"method": "character 5-gram Jaccard vs the 100 development statements", "threshold": JACCARD_MAX,
                           "max_similarity_distribution": {"max": max(max_sim.values()), "n_ge_0.5": sum(v >= 0.5 for v in max_sim.values()),
                                                           "n_ge_0.8": sum(v >= JACCARD_MAX for v in max_sim.values())}},
        "category_site_frequency": dict(f), "problems_supporting_category": {c: len(support[c]) for c in CATS}}, indent=1) + "\n")
    (HERE / "evaluator_only/selected_300.jsonl").write_text("".join(json.dumps(s) + "\n" for s in selected))
    (HERE / "selection_manifest_300.json").write_text(json.dumps({
        "seed": int(SEED), "target": TARGET, "n_selected": len(selected), "distinct_problems": len({s["problem_id"] for s in selected}),
        "allocation_rule": "floor: categories with < 20 supporting problems take all; others proportional to eligible-site frequency (largest remainder); "
                           "assignment scarcest-first in seeded order, one category per problem; leftover deficit redistributed by descending frequency",
        "allocation": alloc, "achieved_before_redistribution": achieved, "redistributed": dict(redistributed), "final_category_counts": dict(counts),
        "site_rule": "uniform seeded draw among the problem's eligible sites of the assigned category (protocol; differs from Task 1's latest-site rule)",
        "outcome_blind": True, "conversation_ids": sorted(s["conversation_id"] for s in selected)}, indent=1) + "\n")
    print(json.dumps({"funnel": dict(audit), "freq": dict(f), "support": {c: len(support[c]) for c in CATS}, "alloc": alloc,
                      "final": dict(counts), "redistributed": dict(redistributed), "max_sim": max(max_sim.values())}, indent=0))


if __name__ == "__main__":
    main()
