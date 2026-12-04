#!/usr/bin/env python3
"""Stage 1 — eligible-site inventory over authorised DEVELOPMENT/PILOT conversations and deterministic selection of
exactly 100 conversations (seed 2027). Outcome-blind: no perturbation is solved here.

Run: python3 -I -B s1_select.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import (CATEGORIES, DET, HEDGE, ML, REDISTRIBUTION_ORDER, SITE_KINDS, TARGETS, NumericBackend, dump,  # noqa: E402
                   dump_jsonl, gold_context, hk, lib4, lib6)

QUESTION_OK = {"ASKS_VALUE", "ASKS_CONSTRAINT", "ASKS_OBJECTIVE", "ASKS_STRUCTURE", "OPEN_ANYTHING_ELSE", "OTHER", "ASKS_CONFIRMATION"}


def corpus_status():
    inv = json.loads((lib4.T2C3 / "full_corpus_inventory.json").read_text())
    return {d["dialogue_key"]: (d.get("gold") or {}).get("historical_solve_status") for d in inv["dialogues"]}


def sites_for(conv, turns, ctx):
    """All eligible intervention sites in one conversation (documented rules E1-E9)."""
    ann_turns = {a["client_turn"] for t in turns for a in DET.detect_conversation([t])["annotations"]}
    occ_numeric = [o for o in ctx["occ"] if o.value is not None and o.raw != "implicit 1 (objvar)"]
    group_size = collections.Counter(o.param_group for o in occ_numeric)
    out, audit = [], collections.Counter()
    for t in turns:
        ans = t["answer"]
        if t["k"] in ann_turns:
            audit["E1_turn_carries_injection_annotation"] += 1
            continue
        qtype = lib6.lib5.lib4a.question_type(t["question"] or "")
        if qtype == "OPENING" or not t["question"]:
            audit["E2_opening_or_no_question"] += 1
            continue
        if HEDGE.search(ans):
            audit["E3_hedged_answer"] += 1
            continue
        qs = ML.extract_quantities(ans)
        maps = []
        bad = False
        for q in qs:
            hits = ML.match_quantity(q, occ_numeric, ctx["units"])
            occs = sorted({h["occ_id"] for h in hits})
            if len(occs) != 1:
                bad = True       # unmatched (possible error / off-model number) or ambiguous value
                break
            o = next(x for x in occ_numeric if x.occ_id == occs[0])
            maps.append((q, o, hits[0]["rule"]))
        if bad:
            audit["E4_quantity_unmatched_or_ambiguous"] += 1
            continue
        if not qs:
            sense = ML.stated_sense(ans)
            if sense in ("minimize", "maximize") and sense == ctx["gold_sense"]:
                out.append({"category": "OBJECTIVE_SENSE", "k": t["k"], "occ_ids": ["OBJ.direction"], "raw_spans": [],
                            "question_type": qtype})
            else:
                audit["E5_no_quantity_no_sense"] += 1
            continue
        if len({o.occ_id for _, o, _ in maps}) != len(maps):
            audit["E6_two_quantities_same_occurrence"] += 1
            continue
        usable = [(q, o, r) for q, o, r in maps if o.kind in SITE_KINDS and group_size[o.param_group] == 1
                  and not q.hedged and o.occ_id != "OBJ.direction"]
        if not usable:
            audit["E7_no_supported_single_occurrence_kind"] += 1
            continue
        for q, o, rule in usable:
            out.append({"category": SITE_KINDS[o.kind], "k": t["k"], "occ_ids": [o.occ_id], "raw_spans": [q.raw],
                        "normalisation": rule, "question_type": qtype})
        if len(usable) >= 2 and len(usable) == len(maps):
            out.append({"category": "MULTI_PARAMETER", "k": t["k"], "occ_ids": [o.occ_id for _, o, _ in usable],
                        "raw_spans": [q.raw for q, _, _ in usable], "normalisation": [r for _, _, r in usable],
                        "question_type": qtype})
    return out, audit


def main():
    inv = lib6.inventory()
    status = corpus_status()
    nb = NumericBackend()
    audit = collections.Counter()
    pool, conv_meta = {}, {}
    for c in lib6.authorised_conversations(inv):
        cid = c["conversation_id"]
        if not c["gold_problem"]:
            audit["C1_no_gold_problem"] += 1
            continue
        if status.get(cid) != "OPTIMAL":
            audit["C2_gold_not_historically_optimal"] += 1
            continue
        ctx = gold_context(c["gold_problem"])
        if ctx is None:
            audit["C3_gold_conversion_failed"] += 1
            continue
        res = nb.minimize(ctx["model"].canonical_problem())
        if res.status != "OPTIMAL":
            audit["C4_gold_not_optimal_now"] += 1
            continue
        turns, _ = lib6.load_authorised_turns(c)
        sites, a = sites_for(c, turns, ctx)
        audit.update(a)
        if not sites:
            audit["C5_no_eligible_site"] += 1
            continue
        pool[cid] = sites
        conv_meta[cid] = {"problem_id": f"{c['gold_problem']['split']}#{c['gold_problem']['line']}", "source": c["source"],
                          "partition": c["partition"], "n_turns": len(turns), "n_vars": ctx["model"].n,
                          "n_constraints": len(ctx["model"].A), "integer": any(ctx["model"].integrality),
                          "gold_problem": c["gold_problem"]}
    # ---------------- deterministic, outcome-blind selection (seed 2027)
    order = sorted(pool, key=lambda cid: hk("order", cid))
    by_cat = {cat: [cid for cid in order if any(s["category"] == cat for s in pool[cid])] for cat in CATEGORIES}
    scarcity = sorted(CATEGORIES, key=lambda cat: (len(by_cat[cat]), CATEGORIES.index(cat)))
    chosen, used_problems, assign = [], set(), {}

    def take(cat, n, allow_dup_problem=False):
        got = 0
        for cid in by_cat[cat]:
            if got >= n:
                break
            if cid in assign or (conv_meta[cid]["problem_id"] in used_problems and not allow_dup_problem):
                continue
            assign[cid] = cat
            used_problems.add(conv_meta[cid]["problem_id"])
            got += 1
        return got

    achieved = {}
    for cat in scarcity:
        achieved[cat] = take(cat, TARGETS[cat])
    deficit = 100 - sum(achieved.values())
    redistributed = collections.Counter()
    for cat in REDISTRIBUTION_ORDER:
        if deficit <= 0:
            break
        g = take(cat, deficit)
        redistributed[cat] += g
        deficit -= g
    dup_used = 0
    if deficit > 0:
        for cat in REDISTRIBUTION_ORDER:
            g = take(cat, deficit, allow_dup_problem=True)
            dup_used += g
            redistributed[cat] += g
            deficit -= g
            if deficit <= 0:
                break
    eligible_n = len(pool)
    selected = []
    for cid, cat in assign.items():
        cands = [s for s in pool[cid] if s["category"] == cat]
        site = max(cands, key=lambda s: (s["k"], hk("site", cid, s["occ_ids"])))   # latest eligible site of that category
        selected.append({"conversation_id": cid, **conv_meta[cid], "category": cat, "site": site,
                         "n_eligible_sites_in_conversation": len(pool[cid])})
    selected.sort(key=lambda s: hk("order", s["conversation_id"]))
    final_counts = collections.Counter(s["category"] for s in selected)
    dump("selection_eligibility_audit.json", {
        "about": "Eligibility funnel over the 287 authorised DEVELOPMENT/PILOT conversations (EVALUATION/UNALIGNED never opened).",
        "conversation_rules": {"C1": "aligned gold problem", "C2": "historical Step 4 status OPTIMAL", "C3": "Gold IR converts",
                               "C4": "gold model solves to OPTIMAL now (HiGHS)", "C5": ">=1 eligible site"},
        "site_rules": {"E1": "turn not injection-annotated (detector v3)", "E2": "preceded by a non-opening agent question",
                       "E3": "answer contains no hedge word", "E4": "every number in the answer matches exactly one Gold-IR occurrence",
                       "E5": "number-free answers qualify only as objective-sense sites stating the gold sense",
                       "E6": "no two numbers map to the same occurrence", "E7": "occurrence kind supported and its parameter group has one occurrence"},
        "conversation_exclusions": {k: v for k, v in audit.items() if k.startswith("C")},
        "site_exclusions_turn_level": {k: v for k, v in audit.items() if k.startswith("E")},
        "eligible_conversations": eligible_n,
        "eligible_conversations_by_category": {k: len(v) for k, v in by_cat.items()},
        "eligible_distinct_problems": len({conv_meta[c]["problem_id"] for c in pool})})
    dump("selection_manifest.json", {
        "seed": 2027, "n_selected": len(selected), "targets": TARGETS, "achieved_before_redistribution": achieved,
        "redistribution_rule": "fill the deficit in fixed order " + " > ".join(REDISTRIBUTION_ORDER) + " from conversations with distinct problems; duplicate problems only if still short",
        "redistributed": dict(redistributed), "duplicate_problem_selections": dup_used,
        "final_category_counts": dict(final_counts), "distinct_problems": len({s["problem_id"] for s in selected}),
        "site_rule_within_conversation": "latest eligible site of the assigned category (outcome-blind; maximises dialogue information available before the site)",
        "selection_is_outcome_blind": True,
        "conversation_ids": [s["conversation_id"] for s in selected]})
    dump_jsonl("selected_conversations.jsonl", selected)
    print(json.dumps({"eligible": eligible_n, "by_cat": {k: len(v) for k, v in by_cat.items()}, "achieved": achieved,
                      "redistributed": dict(redistributed), "final": dict(final_counts), "dup": dup_used,
                      "audit": dict(audit)}, indent=0))


if __name__ == "__main__":
    main()
