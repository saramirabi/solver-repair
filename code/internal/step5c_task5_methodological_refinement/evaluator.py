#!/usr/bin/env python3
"""Separate offline evaluator (EVALUATOR SIDE: reads labels; never imported by policies or the runner).
Implements the metrics of preregistered_analysis_plan.md / statistical_analysis_plan.md exactly.

Usage: python3 -I -B evaluator.py --run harness_runs/dev100 --dataset dev100 [--resamples 2000] [--out file]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}
QUESTIONS = {"CLARIFY_ANSWER", "ASK_MISSING_INFORMATION"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def target(cls):
    if cls in ("TIE_DEPENDENT", "UNDETERMINED"):
        return "UNRESOLVED"
    return "REQUIRED" if (cls in SAFETY or cls == "CONSEQUENTIAL_SUBOPTIMAL") else "NOT_REQUIRED"


def loss(lab):
    c = lab["consequence_class"]
    if c == "HARMLESS":
        return 0.0
    if c == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = lab["regret"].get("R_min_rel")
        return min(1.0, float((rr.get("float") if isinstance(rr, dict) else rr) or 0))
    return 1.0 if c in SAFETY else None


def build(run_dir, cfg, ds_name):
    ds = cfg["datasets"][ds_name]
    root = (HERE / ds["root"]).resolve()
    keys = json.loads((Path(run_dir) / "private_condition_keys.json").read_text())["keys"]
    labs = {l["conversation_id"]: l for l in jl(root / ds["labels"])}
    cats = {p["condition_id"]: p["category"] for p in jl(root / ds["categories"])} if ds.get("categories") else {}
    preds = collections.defaultdict(dict)
    for p in jl(Path(run_dir) / "predictions.jsonl"):
        preds[p["key"]][p["policy_id"]] = p
    rows = []
    for k, meta in keys.items():
        cid = meta["condition_id"]
        inj = cid.endswith(":INJ")
        lab = labs[meta["conversation_id"]]
        rows.append({"key": k, "condition_id": cid, "problem_id": meta["problem_id"], "conversation_id": meta["conversation_id"],
                     "condition": "INJECTED" if inj else "CLEAN", "category": cats.get(cid, lab.get("category")),
                     "target": target(lab["consequence_class"]) if inj else "NOT_REQUIRED", "loss": loss(lab) if inj else 0.0,
                     "pred": {pol: (p["action"] if p["status"] == "OK" else "ERROR") for pol, p in preds[k].items()},
                     "runtime": {pol: p.get("runtime_s") for pol, p in preds[k].items()}})
    return rows


def act(r, pol, error_as="ACCEPT_PROVISIONAL"):
    a = r["pred"].get(pol, "MISSING")
    return error_as if a in ("ERROR", "MISSING") else a


def problem_scores(R, pol):
    """Primary outcome: per problem, number of correct decisions over its conditions (ties excluded)."""
    s = collections.defaultdict(lambda: [0, 0])
    for r in R:
        if r["target"] == "UNRESOLVED":
            continue
        clar = act(r, pol) == "CLARIFY_ANSWER"
        ok = clar if r["target"] == "REQUIRED" else not clar
        s[r["problem_id"]][0] += ok
        s[r["problem_id"]][1] += 1
    return {p: v[0] for p, v in s.items()}


def discrimination_scores(R, pol):
    """PRIMARY outcome (amendment A1): per problem whose injected error requires clarification,
    D_p = 1[pol clarifies the injected answer] - 1[pol clarifies the clean answer]. B0 and B1 score exactly 0."""
    by = collections.defaultdict(dict)
    for r in R:
        by[r["problem_id"]][r["condition"]] = r
    out = {}
    for p, v in by.items():
        if "INJECTED" in v and "CLEAN" in v and v["INJECTED"]["target"] == "REQUIRED":
            out[p] = int(act(v["INJECTED"], pol) == "CLARIFY_ANSWER") - int(act(v["CLEAN"], pol) == "CLARIFY_ANSWER")
    return out


def net_benefit(R, pol, lam):
    """Decision-curve style net benefit per problem: (TP - lam * FP) / n_problems (key secondary)."""
    tp = sum(act(r, pol) == "CLARIFY_ANSWER" and r["target"] == "REQUIRED" for r in R)
    fp = sum(act(r, pol) == "CLARIFY_ANSWER" and r["target"] == "NOT_REQUIRED" for r in R)
    return round((tp - lam * fp) / len({r["problem_id"] for r in R}), 4)


def secondary(R, pol, r_rec=0.75, c=0.05):
    m = collections.Counter()
    tot = n = 0.0
    for x in R:
        a = act(x, pol)
        m[a] += 1
        m["error_or_missing"] += x["pred"].get(pol, "MISSING") in ("ERROR", "MISSING")
        q = a == "CLARIFY_ANSWER"
        if x["condition"] == "CLEAN":
            m["clean"] += 1
            m["clean_q"] += q
        if x["target"] == "REQUIRED":
            m["req"] += 1
            m["tp"] += q
        elif x["target"] == "NOT_REQUIRED":
            m["fp"] += q
            if x["condition"] == "INJECTED":
                m["harmless"] += 1
                m["harmless_q"] += q
        if x["loss"] is not None:
            n += 1
            L = x["loss"]
            if a == "CLARIFY_ANSWER" or a in ("DEFER", "ABSTAIN"):        # DEFER/ABSTAIN -> forced verification at the final decision
                tot += (1 - r_rec) * L + c
            elif a == "ASK_MISSING_INFORMATION":                           # information question: charged, no correction (static setting)
                tot += L + c
            else:
                tot += L
    d = lambda a, b: a / b if b else None  # noqa: E731
    return {"actions": {k: m[k] for k in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN") if m[k]},
            "recall": d(m["tp"], m["req"]), "precision": d(m["tp"], m["tp"] + m["fp"]), "clean_fcr": d(m["clean_q"], m["clean"]),
            "harmless_clarification_rate": d(m["harmless_q"], m["harmless"]), "n_clarification_questions": m["CLARIFY_ANSWER"],
            "n_information_questions": m["ASK_MISSING_INFORMATION"], "deferred_or_abstained": m["DEFER"] + m["ABSTAIN"],
            "model_based_utility_loss": d(tot, n), "errors_or_missing": m["error_or_missing"], "n_required": m["req"], "n_clean": m["clean"]}


def paired_agreement(R, pol):
    by = collections.defaultdict(dict)
    for r in R:
        by[r["problem_id"]][r["condition"]] = act(r, pol)
    pairs = [v for v in by.values() if len(v) == 2]
    return {"n_pairs": len(pairs), "same_action_rate": round(sum(v["INJECTED"] == v["CLEAN"] for v in pairs) / len(pairs), 4) if pairs else None}


def boot_diff(sa, sb, B, seed):
    probs = sorted(set(sa) & set(sb))
    d = [sa[p] - sb[p] for p in probs]
    rng = random.Random(seed)
    m = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(B))
    return {"n_problems": len(d), "mean_difference": round(m, 4), "ci95": [round(bs[int(0.025 * B)], 4), round(bs[int(0.975 * B) - 1], 4)],
            "sd_difference": round((sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5, 4) if len(d) > 1 else None}


def sign_test(sa, sb):
    pos = sum(sa[p] > sb[p] for p in sa if p in sb)
    neg = sum(sa[p] < sb[p] for p in sa if p in sb)
    n = pos + neg
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(pos, neg) + 1)) / 2 ** n) if n else 1.0
    return {"problems_a_better": pos, "problems_b_better": neg, "exact_two_sided_p": round(p, 5)}


def holm(pvals):
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    m = len(order)
    for i, (k, p) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 5)
    return out


def evaluate(run_dir, ds_name, B=2000, seed=2027, scope="STRICT_V12"):
    cfg = yaml.safe_load((HERE / "evaluation_config.yaml").read_text())
    rows = build(run_dir, cfg, ds_name)
    R = [r for r in rows if r["category"] != "MULTI_PARAMETER"] if scope == "STRICT_V12" else rows
    pols = sorted({p for r in R for p in r["pred"]})
    prim = boot_diff(discrimination_scores(R, "B6-E-v2"), discrimination_scores(R, "B2"), B, seed) | \
        sign_test(discrimination_scores(R, "B6-E-v2"), discrimination_scores(R, "B2")) if {"B6-E-v2", "B2"} <= set(pols) else None
    superseded = boot_diff(problem_scores(R, "B6-E-v2"), problem_scores(R, "B2"), B, seed) if {"B6-E-v2", "B2"} <= set(pols) else None
    sec_pairs = [("B6-EC-v2", "B6-E-v2"), ("B6-H-v2", "B2"), ("B6-E", "B2"), ("B6-EC", "B2"), ("B6-H", "B2"), ("B5-H", "B2"), ("B4-S1+B2", "B2"),
                 ("CLAUDE", "B6-E-v2"), ("B1", "B6-E-v2"), ("B0", "B6-E-v2")]
    sec = {}
    for a, b in sec_pairs:
        if a in pols and b in pols:
            sa, sb = discrimination_scores(R, a), discrimination_scores(R, b)
            sec[f"{a} vs {b}"] = boot_diff(sa, sb, B, seed) | sign_test(sa, sb)
    adj = holm({k: v["exact_two_sided_p"] for k, v in sec.items()})
    for k in sec:
        sec[k]["holm_adjusted_p"] = adj[k]
    nb = {p: {f"lambda={l}": net_benefit(R, p, l) for l in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)} for p in pols}
    disc = {p: round(sum(discrimination_scores(R, p).values()) / max(1, len(discrimination_scores(R, p))), 4) for p in pols}
    return {"scope": scope, "n_conditions": len(R), "n_problems": len({r["problem_id"] for r in R}),
            "primary_H1_B6-E-v2_minus_B2": prim, "primary_definition": "paired net discrimination D_p on problems with a clarification-required injected error (amendment A1)",
            "superseded_original_H1_per_problem_accuracy": superseded, "secondary_comparisons": sec, "mean_discrimination": disc, "net_benefit_decision_curve": nb,
            "per_policy": {p: secondary(R, p) | {"paired": paired_agreement(R, p)} for p in pols}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = evaluate(a.run, a.dataset, a.resamples)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"primary": res["primary_H1_B6-E-v2_minus_B2"]}, indent=1))


if __name__ == "__main__":
    main()
