#!/usr/bin/env python3
"""Tasks F/G — comparative policy evaluation (coverage-aware), clarification-recovery scenarios and cost sensitivity.
Synthetic recovery outcomes are ANALYTICAL EXPECTATIONS under stated assumptions, never observed user behaviour.
Run: python3 -I -B f1_compare_recovery.py
"""

import collections
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
from a1_audit import boot, metrics, target_status  # noqa: E402

RECOVERY = [1.0, 0.75, 0.5, 0.25, 0.0]
COSTS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def true_loss(label):
    cls = label["consequence_class"]
    if cls == "HARMLESS":
        return 0.0
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = label["regret"].get("R_min_rel")
        rr = rr.get("float") if isinstance(rr, dict) else rr
        return min(1.0, float(rr or 0))
    if cls in ("CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"):
        return 1.0
    return None   # TIE_DEPENDENT / UNDETERMINED: excluded from loss


def build_rows():
    labels = {l["conversation_id"]: l for l in jl(T1 / "consequence_labels.jsonl")}
    t1 = {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")}
    b4 = {p["condition_id"]: p for p in jl(HERE / "b4_policy_predictions.jsonl")}
    rows = []
    for cid, p in t1.items():
        lab = labels[p["conversation_id"]]
        d = {k: p["decisions"][k] for k in ("B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE")}
        d["B3_CONSEQ_IL"] = "ABSTAIN" if d["B3_CONSEQ_IL"] == "ABSTAIN" else d["B3_CONSEQ_IL"]
        for tr in ("S1", "S2"):
            x = b4[cid][f"B4_{tr}"]["decision"]
            d[f"B4_{tr}"] = "ABSTAIN" if x.startswith("ABSTAIN") else x
            d[f"B4_{tr}+B2"] = d["B2_RULES"] if x.startswith("ABSTAIN") else x
        inj = p["condition"] == "INJECTED"
        rows.append({"condition_id": cid, "conversation_id": p["conversation_id"], "problem_id": p["problem_id"], "condition": p["condition"],
                     "category": p["category"], "decisions": d, "target": target_status(lab["consequence_class"]) if inj else {"A": "NOT_REQUIRED", "B": "NOT_REQUIRED"},
                     "loss_if_accepted": true_loss(lab) if inj else 0.0})
    return rows


POL = ["B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2", "B4_S1", "B4_S1+B2", "B4_S2", "B4_S2+B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE"]
END_TO_END = ["B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3F_CONSEQ_IL_FALLBACK_B2", "B4_S1+B2", "B4_S2+B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE"]


def expected(rows, pol, r, c, attempts=1, correlated=False):
    tot, cost, n = 0.0, 0.0, 0
    for x in rows:
        L = x["loss_if_accepted"]
        if L is None:
            continue
        d = x["decisions"][pol]
        n += 1
        if d != "CLARIFY":
            tot += L
            continue
        if attempts == 1:
            tot += (1 - r) * L
            cost += c
        else:
            r2 = r / 2 if correlated else r
            tot += (1 - r) * (1 - r2) * L
            cost += c + (1 - r) * c if x["condition"] == "INJECTED" else 2 * c
    return {"mean_loss": tot / n, "mean_clarification_cost": cost / n, "mean_total": (tot + cost) / n, "n": n}


def mcnemar(rows, a, b, tgt="B"):
    x = y = 0
    for r in rows:
        st = r["target"][tgt]
        da, db = r["decisions"][a], r["decisions"][b]
        if st == "UNRESOLVED" or "ABSTAIN" in (da, db):
            continue
        ca, cb = (da == "CLARIFY") == (st == "REQUIRED"), (db == "CLARIFY") == (st == "REQUIRED")
        x += ca and not cb
        y += cb and not ca
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {"a_correct_only": x, "b_correct_only": y, "exact_p": p, "label": "exploratory"}


def main():
    rows = build_rows()
    scopes = {"STRICT_V12": [r for r in rows if r["category"] != "MULTI_PARAMETER"], "COMBINED_EXPLORATORY": rows}
    comp, covd, stats = {}, {}, {}
    for sc, R in scopes.items():
        comp[sc] = {}
        for t in "AB":
            comp[sc][t] = {}
            for p in POL:
                m = metrics(R, p, t)
                m["coverage"] = m["n_decided"] / len(R)
                m["ci95"] = {s: boot(R, p, t, s, B=1000) for s in ("recall", "precision", "false_clarification_rate_clean")} if p != "B0_NEVER" else None
                m["expected_loss_C0_c0.05"] = expected([r for r in R if "ABSTAIN" not in r["decisions"][p]], p, 1.0, 0.05)
                comp[sc][t][p] = m
        # matched-coverage comparison: conditions where B3 and B4-S1 both decide
        match = [r for r in R if r["decisions"]["B3_CONSEQ_IL"] != "ABSTAIN" and r["decisions"]["B4_S1"] != "ABSTAIN"]
        match2 = [r for r in R if r["decisions"]["B4_S2"] != "ABSTAIN"]
        covd[sc] = {"coverage": {p: sum(1 for r in R if "ABSTAIN" not in r["decisions"][p]) / len(R) for p in POL},
                    "matched_B3_B4S1": {"n_conditions": len(match), "metrics_B": {p: metrics(match, p, "B") for p in ("B2_RULES", "B3_CONSEQ_IL", "B4_S1", "CLAUDE_SUBAGENT")}},
                    "on_B4S2_supported": {"n_conditions": len(match2), "metrics_B": {p: metrics(match2, p, "B") for p in ("B2_RULES", "B4_S2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE")}},
                    "on_B4S1_supported": {"n_conditions": sum(1 for r in R if r["decisions"]["B4_S1"] != "ABSTAIN"),
                                          "metrics_B": {p: metrics([r for r in R if r["decisions"]["B4_S1"] != "ABSTAIN"], p, "B") for p in ("B2_RULES", "B4_S1", "CLAUDE_SUBAGENT")}}}
        stats[sc] = {f"{a} vs {b}": mcnemar(R, a, b) for a, b in [("B4_S1+B2", "B2_RULES"), ("B4_S2+B2", "B2_RULES"), ("B4_S1", "B3_CONSEQ_IL"),
                                                                  ("B4_S2+B2", "CLAUDE_SUBAGENT"), ("B4_S1+B2", "CLAUDE_SUBAGENT"), ("B4_S2+B2", "B4_S1+B2")]}
    json.dump({"about": "Coverage-aware comparison. Metrics for policies that abstain are computed on their supported conditions; '+B2' variants are end-to-end with the B2 fallback. All comparisons exploratory (cases inspected in Task 1).", **comp},
              open(HERE / "comparative_policy_results.json", "w"), indent=1, default=str)
    json.dump({"about": "Coverage and matched-coverage results.", **covd}, open(HERE / "coverage_adjusted_results.json", "w"), indent=1, default=str)
    json.dump({"about": "Paired exact McNemar on target-B correctness, problem-level pairs not modelled beyond pairing; exploratory only.", **stats,
               "bootstrap": "problem-cluster bootstrap (1000 resamples, seed 2027) for recall / precision / false clarification in comparative_policy_results.json"},
              open(HERE / "statistical_comparisons.json", "w"), indent=1)
    scen = {"C0_perfect_recovery": {"r": 1.0}, "C1_failed_clarification": {"r": 0.0},
            "C2_partial_recovery": {"r_grid": [0.25, 0.5, 0.75, 1.0]},
            "C3_cost_sensitive": {"cost_grid": COSTS, "unit": "normalised loss units: infeasible/no-decision = 1, suboptimal = min(1, relative regret)"},
            "C4_two_attempts": {"max_attempts": 2, "assumptions": ["INDEPENDENT: each attempt recovers with probability r",
                                                                   "CORRELATED: second attempt recovers with r/2 if the first failed"],
                                "trigger": "the policy repeats its decision because the repeated answer is identical"},
            "clean_conditions": "clarifying a clean answer costs c and changes nothing (the user repeats the correct value)",
            "status": "ANALYTICAL EXPECTATIONS UNDER ASSUMED RECOVERY PROBABILITIES; NOT OBSERVED USER BEHAVIOUR",
            "excluded": "TIE_DEPENDENT / UNDETERMINED conditions are excluded from loss (2 injected conditions)"}
    json.dump(scen, open(HERE / "clarification_recovery_scenarios.json", "w"), indent=1)
    rec, cs = {}, {}
    for sc, R in scopes.items():
        rec[sc] = {}
        for p in END_TO_END:
            rec[sc][p] = {f"r={r}": expected(R, p, r, 0.05) for r in RECOVERY}
            rec[sc][p]["C4_independent_r=0.5"] = expected(R, p, 0.5, 0.05, attempts=2)
            rec[sc][p]["C4_correlated_r=0.5"] = expected(R, p, 0.5, 0.05, attempts=2, correlated=True)
        cs[sc] = {p: {f"c={c}": expected(R, p, 1.0, c)["mean_total"] for c in COSTS} for p in END_TO_END}
        cs[sc]["_r=0.5"] = {p: {f"c={c}": expected(R, p, 0.5, c)["mean_total"] for c in COSTS} for p in END_TO_END}
    json.dump({"status": "analytical expectations (see clarification_recovery_scenarios.json)", "cost_for_recovery_grid": 0.05, **rec},
              open(HERE / "clarification_recovery_results.json", "w"), indent=1)
    json.dump({"status": "analytical expectations; mean total = mean loss + mean clarification cost per condition", **cs},
              open(HERE / "clarification_cost_sensitivity.json", "w"), indent=1)
    for sc in scopes:
        print(sc, {p: (round(comp[sc]["B"][p]["recall"] or 0, 2), round(comp[sc]["B"][p]["precision"] or 0, 2),
                       round(comp[sc]["B"][p]["false_clarification_rate_clean"] or 0, 2), round(comp[sc]["B"][p]["coverage"], 2)) for p in POL})


if __name__ == "__main__":
    main()
