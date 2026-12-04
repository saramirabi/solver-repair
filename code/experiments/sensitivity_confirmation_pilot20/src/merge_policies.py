#!/usr/bin/env python3
"""Merged 'suspicious x important' policies (MERGE_PLAN.md, hash-locked). Uses frozen A2 outputs only; no new model runs.
Selections are computed on the live side (sensitivity ranks + Claude list); questions are frozen before any simulator call.
Run: python3 -I -B src/merge_policies.py
"""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pipeline as RP  # noqa: E402
import eval_side as ES  # noqa: E402
import live_confirm as LC  # noqa: E402
from metrics import prop  # noqa: E402
from pilot_common import EVAL_ONLY, PILOT  # noqa: E402

KS = (1, 2, 3)
PLAN_SHA = json.loads((PILOT / "audit" / "merge_plan_freeze.json").read_text())["sha256"]


# ------------------------------------------------------------------ live-side selection rules (MERGE_PLAN.md)
def selections(r):
    if not r.get("rank"):
        return {}
    sens_rank = {x["pid"]: x["rank"] for x in r["rank"]["full"]}
    sens_score = {x["pid"]: x["score"] for x in r["rank"]["full"]}
    sens_order = [x["pid"] for x in r["rank"]["full"]]
    cl = []
    for c in r.get("cb", []):                       # Claude's mapped items, in Claude's order, deduplicated
        if c["pid"] and c["pid"] not in [x["pid"] for x in cl]:
            cl.append(c)
    cl_order = [c["pid"] for c in cl]
    cl_rank = {p: i + 1 for i, p in enumerate(cl_order)}

    def fill(head):
        return head + [p for p in sens_order if p not in head]

    m1 = fill(sorted(cl_order, key=lambda p: (-sens_score[p], cl_rank[p])))
    m2 = fill([p for p in cl_order if sens_score[p] > 0])
    m3 = sorted(sens_order, key=lambda p: (-(1 / cl_rank.get(p, float("inf")) + 1 / sens_rank[p]), sens_rank[p]))
    sel = {}
    for k in KS:
        sel[f"M1-k{k}"], sel[f"M2-k{k}"], sel[f"M3-k{k}"] = m1[:k], m2[:k], m3[:k]
        sel[f"SENS-k{k}"] = sens_order[:k]
        sel[f"CLAUDE-k{k}"] = cl_order[:k]
    sel["M4-both"] = [c["pid"] for c in cl if c["would_ask"] and sens_score[c["pid"]] > 0]
    sel["CLAUDE-would_ask"] = [c["pid"] for c in cl if c["would_ask"]]
    return sel


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct-fix", action="store_true")
    ap.add_argument("--tag", default="A2")
    a = ap.parse_args()
    RP.CFG = dict(RP.DESIGNS["A2"]) | {"pct_fix": a.pct_fix}
    RP.RESTATE = RP.restatements()
    priv = ES.private()
    idx = json.loads((EVAL_ONLY / "live_input_index_A2.json").read_text())
    cases = sorted(priv)
    L = {(c, v): RP.live(idx[f"{c}:{v}"]["input_id"]) for c in cases for v in ("wrong", "clean")}
    S = {k: selections(r) for k, r in L.items()}
    # freeze questions before any simulator call
    qrows = []
    for (c, v), sel in sorted(S.items()):
        b = L[(c, v)]["built"]
        for pol, pids in sel.items():
            for i, pid in enumerate(pids):
                qrows.append({"input_id": L[(c, v)]["input_id"], "policy": pol, "order": i + 1} | LC.question_for(b, pid))
    qf = PILOT / f"merge_questions_{a.tag}.jsonl"
    qf.write_text("".join(json.dumps(q, sort_keys=True) + "\n" for q in qrows))
    qhash = hashlib.sha256(qf.read_bytes()).hexdigest()

    rows = []
    pols = sorted({p for s in S.values() for p in s})
    for c in cases:
        case = priv[c]
        for v in ("wrong", "clean"):
            r, b = L[(c, v)], L[(c, v)]["built"]
            site = idx[f"{c}:{v}"]["site_msg"]
            pid, _ = ES.map_injected(b, case, site, v, RP.RESTATE.get(c, ())) if b is not None and b.ok else (None, None)
            for pol in pols:
                pids = S[(c, v)].get(pol, [])
                qs = [LC.question_for(b, p) for p in pids] if b is not None and b.ok else []
                targeted = pid is not None and pid in pids
                row = {"case_id": c, "version": v, "policy": pol, "n_questions": len(qs), "asked": pids, "targeted_site_param": targeted}
                if v == "wrong" and b is not None and b.ok:
                    replies = [ES.simulate_reply(q, case, pid) for q in qs]
                    nb, tr, s = LC.repair(b, qs, replies)
                    row["e2e_after"] = ES.end_to_end(nb, case)["consequence_class"]
                    row["e2e_after_domain_aligned"] = ES.end_to_end(nb, case, True)["consequence_class"]
                elif v == "wrong":
                    row["e2e_after"] = row["e2e_after_domain_aligned"] = "NO_MODEL"
                rows.append(row)
    with open(PILOT / f"merge_results_{a.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    n = len(cases)
    agg = {"plan_sha256": PLAN_SHA, "questions_sha256_before_simulation": qhash, "design": "A2", "n_cases": n, "policies": {}}
    for pol in pols:
        W = [r for r in rows if r["policy"] == pol and r["version"] == "wrong"]
        C = [r for r in rows if r["policy"] == pol and r["version"] == "clean"]
        agg["policies"][pol] = {
            "targeted": prop(sum(r["targeted_site_param"] for r in W), n),
            "repaired_e2e": prop(sum(r.get("e2e_after") == "HARMLESS" for r in W), n),
            "repaired_e2e_domain_aligned_ORACLE_ASSIST": prop(sum(r.get("e2e_after_domain_aligned") == "HARMLESS" for r in W), n),
            "clean_twin_targeted": prop(sum(r["targeted_site_param"] for r in C), n),
            "mean_questions_wrong": round(statistics.mean(r["n_questions"] for r in W), 3),
            "mean_questions_clean": round(statistics.mean(r["n_questions"] for r in C), 3),
            "paired_targeting_wrong_only_vs_clean_only": [
                sum(1 for c in cases if next(r for r in W if r["case_id"] == c)["targeted_site_param"] and not next(r for r in C if r["case_id"] == c)["targeted_site_param"]),
                sum(1 for c in cases if not next(r for r in W if r["case_id"] == c)["targeted_site_param"] and next(r for r in C if r["case_id"] == c)["targeted_site_param"])]}
    (PILOT / f"merge_metrics_{a.tag}.json").write_text(json.dumps(agg, indent=1))
    f = lambda d: f"{d['numerator']}/{d['denominator']}"
    print(f"{'policy':18} targeted repaired repaired_dom clean_twin paired(w-only,c-only)")
    for pol, m in agg["policies"].items():
        print(f"{pol:18} {f(m['targeted']):8} {f(m['repaired_e2e']):8} {f(m['repaired_e2e_domain_aligned_ORACLE_ASSIST']):12} {f(m['clean_twin_targeted']):10} {m['paired_targeting_wrong_only_vs_clean_only']}")


if __name__ == "__main__":
    main()
