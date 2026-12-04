#!/usr/bin/env python3
"""Task A/B — independent recomputation of Task 1 metrics from case-level files, target-label audit, and protocol
scope split (strict v1.2 / multi-parameter / combined). Reads Task 1 files only; never modifies them.
Run: python3 -I -B a1_audit.py
"""

from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}
CONSEQUENTIAL = {"CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_MIXED", "CONSEQUENTIAL_INFEASIBLE"}
POLICIES = ["B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE"]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def target_status(cls):
    """Independent re-implementation of the Task 1 target mapping (documented in target_definition_reconciliation.md)."""
    if cls in ("TIE_DEPENDENT", "UNDETERMINED"):
        return {"A": "UNRESOLVED", "B": "UNRESOLVED"}
    if cls in SAFETY:
        return {"A": "REQUIRED", "B": "REQUIRED"}
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        return {"A": "NOT_REQUIRED", "B": "REQUIRED"}
    return {"A": "NOT_REQUIRED", "B": "NOT_REQUIRED"}


def metrics(rows, pol, tgt):
    c = collections.Counter()
    for r in rows:
        d = r["decisions"].get(pol)
        st = "NOT_REQUIRED" if r["condition"] == "CLEAN" else r["target"][tgt]
        if d in (None, "ABSTAIN"):
            c["abstained"] += 1
            continue
        c[f"n_{r['condition']}"] += 1
        c[f"clar_{r['condition']}"] += d == "CLARIFY"
        if st == "UNRESOLVED":
            c["unresolved_decided"] += 1
            continue
        k = ("TP" if d == "CLARIFY" else "FN") if st == "REQUIRED" else ("FP" if d == "CLARIFY" else "TN")
        c[k] += 1
    div = lambda a, b: a / b if b else None  # noqa: E731
    return {"TP": c["TP"], "FP": c["FP"], "FN": c["FN"], "TN": c["TN"], "abstained": c["abstained"],
            "unresolved_decided": c["unresolved_decided"], "recall": div(c["TP"], c["TP"] + c["FN"]),
            "precision": div(c["TP"], c["TP"] + c["FP"]), "false_clarification_rate_clean": div(c["clar_CLEAN"], c["n_CLEAN"]),
            "clarification_rate_injected": div(c["clar_INJECTED"], c["n_INJECTED"]), "n_decided": c["n_CLEAN"] + c["n_INJECTED"]}


def boot(rows, pol, tgt, stat, B=2000, seed=2027):
    byp = collections.defaultdict(list)
    for r in rows:
        byp[r["problem_id"]].append(r)
    keys = sorted(byp)
    rng = random.Random(seed)
    v = []
    for _ in range(B):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in byp[k]]
        m = metrics(s, pol, tgt)[stat]
        if m is not None:
            v.append(m)
    v.sort()
    return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v)) - 1], 3)] if v else None


def analysis(rows, labels, name):
    inj = [r for r in rows if r["condition"] == "INJECTED"]
    out = {"analysis": name, "n_problems": len({r["problem_id"] for r in rows}), "n_injections": len(inj),
           "n_clean_controls": sum(r["condition"] == "CLEAN" for r in rows),
           "consequence_distribution": dict(collections.Counter(labels[r["conversation_id"]]["consequence_class"] for r in inj)),
           "target_counts": {t: dict(collections.Counter(r["target"][t] for r in inj)) for t in "AB"}, "policies": {}}
    for t in "AB":
        out["policies"][t] = {}
        for p in POLICIES:
            m = metrics(rows, p, t)
            m["ci95"] = {s: boot(rows, p, t, s) for s in ("recall", "precision", "false_clarification_rate_clean")} if p not in ("B0_NEVER",) else None
            out["policies"][t][p] = m
    return out


def main():
    labels = {l["conversation_id"]: l for l in jl(T1 / "consequence_labels.jsonl")}
    preds = jl(T1 / "policy_predictions.jsonl")
    stored = json.loads((T1 / "policy_comparison_results.json").read_text())
    rows = []
    for p in preds:
        cls = labels[p["conversation_id"]]["consequence_class"]
        rows.append({**p, "consequence_class": cls, "target": target_status(cls)})
    inj = [r for r in rows if r["condition"] == "INJECTED"]
    # ---- target audit (case level)
    audit = [{"intervention_conversation": r["conversation_id"], "category": r["category"], "consequence_class": r["consequence_class"],
              "consequential_v12": r["consequence_class"] in CONSEQUENTIAL, "target_A_safety": r["target"]["A"],
              "target_B_utility_tau0": r["target"]["B"],
              "justification": {"CONSEQUENTIAL_INFEASIBLE": "accepted decision violates a true constraint",
                                "CONSEQUENTIAL_MIXED": "some corrupted optima infeasible under the truth",
                                "CONSEQUENTIAL_SUBOPTIMAL": "every corrupted optimum is gold-feasible with positive regret",
                                "NO_DECISION_INFEASIBLE": "corrupted model infeasible: accepting yields no decision although the true problem has one",
                                "NO_DECISION_UNBOUNDED": "corrupted model unbounded: accepting yields no decision",
                                "HARMLESS": "every corrupted optimum is gold-optimal (zero regret)",
                                "TIE_DEPENDENT": "outcome depends on which tied corrupted optimum is chosen; not definitely consequential nor harmless"}[r["consequence_class"]]}
             for r in inj]
    cnt = collections.Counter(r["consequence_class"] for r in inj)
    tA = collections.Counter(a["target_A_safety"] for a in audit)
    tB = collections.Counter(a["target_B_utility_tau0"] for a in audit)
    dump("target_label_audit.json", {
        "about": "Case-level mapping of protocol v1.2 outcomes to clarification targets (independent recomputation from Task 1 files).",
        "consequence_counts": dict(cnt), "n_consequential_v12": sum(cnt[c] for c in CONSEQUENTIAL),
        "n_no_decision": cnt["NO_DECISION_INFEASIBLE"] + cnt["NO_DECISION_UNBOUNDED"], "n_tie_dependent": cnt["TIE_DEPENDENT"],
        "target_A_counts": dict(tA), "target_B_counts": dict(tB),
        "explanation": "Target B 'required' = 54 consequential (v1.2 CONSEQUENTIAL_*) + 2 NO_DECISION outcomes = 56. No-decision outcomes are not "
                       "'consequential' in v1.2's class vocabulary but accepting the answer leaves the agent without any decision, so the Task 1 "
                       "target definitions (clarification_target_definitions.json: SAFETY set) count them as clarification-required. The 2 "
                       "TIE_DEPENDENT cases are UNRESOLVED for both targets and excluded from target-based denominators. This is a legitimate, "
                       "documented definitional difference, not a code bug.",
        "cases": audit})
    # ---- recompute and reconcile every stored metric
    rec, diffs = {}, []
    for t in "AB":
        rec[t] = {}
        for p in POLICIES:
            m = metrics(rows, p, t)
            rec[t][p] = m
            s = stored["targets"][t][p]
            for k in ("TP", "FP", "FN", "TN", "abstained"):
                if m[k] != s[k]:
                    diffs.append({"target": t, "policy": p, "field": k, "recomputed": m[k], "stored": s[k]})
    dump("recomputed_task1_metrics.json", {
        "about": "Independent recomputation from Task 1 case-level files (policy_predictions.jsonl + consequence_labels.jsonl).",
        "recomputed": rec, "differences_vs_task1_summary": diffs,
        "note_oracle_target_A": "The Task 1 ORACLE clarifies every target-B-required case, so under target A it shows false positives on CONSEQUENTIAL_SUBOPTIMAL cases; it is a target-B oracle.",
        "note_tie": "2 TIE_DEPENDENT injected conditions are decided by every policy but excluded from TP/FP/FN/TN (unresolved_decided).",
        "reconciled": not diffs})
    # ---- scope analyses
    strict = [r for r in rows if r["category"] != "MULTI_PARAMETER"]
    multi = [r for r in rows if r["category"] == "MULTI_PARAMETER"]
    A = analysis(strict, labels, "A_STRICT_V12 (objective/constraint coefficients, RHS, bounds, objective sense; 90 problems)")
    Bm = analysis(multi, labels, "B_MULTI_PARAMETER_EXPLORATORY (outside v1.2 pending D1)")
    C = analysis(rows, labels, "C_COMBINED_EXPLORATORY (Task 1 headline)")
    dump("strict_v12_results.json", A)
    dump("multiparameter_exploratory_results.json", {"multi": Bm, "combined": C})
    print("diffs", diffs)
    print("targets", dict(tA), dict(tB))
    for X in (A, Bm, C):
        print(X["analysis"][:24], X["n_injections"], X["consequence_distribution"], {p: (round(X["policies"]["B"][p]["recall"] or 0, 2), round(X["policies"]["B"][p]["precision"] or 0, 2), round(X["policies"]["B"][p]["false_clarification_rate_clean"] or 0, 2)) for p in POLICIES})


if __name__ == "__main__":
    main()
