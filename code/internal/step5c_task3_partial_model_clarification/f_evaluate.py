#!/usr/bin/env python3
"""Phases F/G — evaluation against baselines, ablations, failure analysis. The ONLY Task 3 script that reads
consequence labels (offline evaluator side). All comparisons are EXPLORATORY.
Run: python3 -I -B f_evaluate.py
"""

import collections
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}
RECOVERY = [1.0, 0.75, 0.5, 0.25, 0.0]
COSTS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
B5 = ["B5-E", "B5-P", "B5-R", "B5-V", "B5-H"]
ABL = ["B5-H-no_sensitivity", "B5-H-no_evidence", "B5-H-no_robust", "B5-H-no_value", "B5-H-no_defer", "B5-H-no_mapping"]
BASE = ["B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2", "B4_S1", "B4_S1+B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE"]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def dump(n, o):
    (HERE / n).write_text(json.dumps(o, indent=1, default=str) + "\n")


def target_status(cls):
    if cls in ("TIE_DEPENDENT", "UNDETERMINED"):
        return {"A": "UNRESOLVED", "B": "UNRESOLVED"}
    if cls in SAFETY:
        return {"A": "REQUIRED", "B": "REQUIRED"}
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        return {"A": "NOT_REQUIRED", "B": "REQUIRED"}
    return {"A": "NOT_REQUIRED", "B": "NOT_REQUIRED"}


def true_loss(lab):
    cls = lab["consequence_class"]
    if cls == "HARMLESS":
        return 0.0
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = lab["regret"].get("R_min_rel")
        return min(1.0, float((rr.get("float") if isinstance(rr, dict) else rr) or 0))
    if cls in SAFETY:
        return 1.0
    return None


def build_rows():
    labels = {l["conversation_id"]: l for l in jl(T1 / "consequence_labels.jsonl")}
    t1 = {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")}
    b4 = {p["condition_id"]: p for p in jl(T2 / "b4_policy_predictions.jsonl")}
    b5 = {p["condition_id"]: p for p in jl(HERE / "b5_e1_predictions.jsonl")}
    rows = []
    for cid, p in t1.items():
        lab = labels[p["conversation_id"]]
        inj = p["condition"] == "INJECTED"
        d = {k: p["decisions"][k] for k in BASE if k in p["decisions"]}
        x = b4[cid]["B4_S1"]["decision"]
        d["B4_S1"] = "ABSTAIN" if x.startswith("ABSTAIN") else x
        d["B4_S1+B2"] = d["B2_RULES"] if x.startswith("ABSTAIN") else x
        imm, e1, e2 = {}, {}, {}
        for k, f in b5[cid]["final"].items():
            imm[k], e1[k], e2[k] = f["immediate"], f["eventual_E1"], f["eventual_E2"]
        rows.append({"condition_id": cid, "conversation_id": p["conversation_id"], "problem_id": p["problem_id"], "condition": p["condition"],
                     "category": p["category"], "family": lab["nominal_family"], "consequence_class": lab["consequence_class"] if inj else "CLEAN",
                     "target": target_status(lab["consequence_class"]) if inj else {"A": "NOT_REQUIRED", "B": "NOT_REQUIRED"},
                     "loss_if_accepted": true_loss(lab) if inj else 0.0, "base": d, "imm": imm, "e1": e1, "e2": e2,
                     "applicability": b5[cid]["applicability"], "evidence_any": b5[cid]["evidence_any"], "b5": b5[cid]})
    return rows


def dec(r, stage, pol):
    return r["base"][pol] if pol in r["base"] else r[stage][pol]


def is_q(a):
    return a in ("CLARIFY", "FORCED_VERIFY")


def metrics(rows, stage, pol, tgt="B"):
    c = collections.Counter()
    for r in rows:
        a = dec(r, stage, pol)
        st = "NOT_REQUIRED" if r["condition"] == "CLEAN" else r["target"][tgt]
        c[f"{a}"] += 1
        c[f"n_{r['condition']}"] += 1
        if a in ("DEFER", "ABSTAIN"):
            c[f"undecided_{r['condition']}"] += 1
            if st == "REQUIRED":
                c["required_undecided"] += 1
            continue
        c[f"q_{r['condition']}"] += is_q(a)
        c[f"dec_{r['condition']}"] += 1
        if st == "UNRESOLVED":
            continue
        if st == "REQUIRED":
            c["TP" if is_q(a) else "FN"] += 1
        else:
            c["FP" if is_q(a) else "TN"] += 1
            if r["condition"] == "INJECTED" and is_q(a):
                c["harmless_injected_clarified"] += 1
    div = lambda a, b: a / b if b else None  # noqa: E731
    req = c["TP"] + c["FN"] + c["required_undecided"]
    return {"counts": {k: c[k] for k in ("ACCEPT", "CLARIFY", "DEFER", "ABSTAIN", "FORCED_VERIFY") if c[k]},
            "TP": c["TP"], "FN_accepted": c["FN"], "required_deferred_or_abstained": c["required_undecided"], "FP": c["FP"], "TN": c["TN"],
            "n_required": req, "recall_all": div(c["TP"], req), "recall_decided": div(c["TP"], c["TP"] + c["FN"]),
            "precision": div(c["TP"], c["TP"] + c["FP"]), "fcr_clean_all": div(c["q_CLEAN"], c["n_CLEAN"]), "fcr_clean_decided": div(c["q_CLEAN"], c["dec_CLEAN"]),
            "harmless_injected_clarified": c["harmless_injected_clarified"], "missed_consequential_accepted": c["FN"],
            "coverage": div(c["dec_CLEAN"] + c["dec_INJECTED"], c["n_CLEAN"] + c["n_INJECTED"]), "n_questions": c["CLARIFY"] + c["FORCED_VERIFY"],
            "forced_verify": c["FORCED_VERIFY"]}


def boot(rows, stage, pol, stat, B=1000, seed=2027, tgt="B"):
    byp = collections.defaultdict(list)
    for r in rows:
        byp[r["problem_id"]].append(r)
    keys = sorted(byp)
    rng = random.Random(seed)
    v = []
    for _ in range(B):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in byp[k]]
        m = metrics(s, stage, pol, tgt)[stat]
        if m is not None:
            v.append(m)
    v.sort()
    return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v)) - 1], 3)] if v else None


def expected(rows, stage, pol, r, c):
    tot = n = q = 0.0
    for x in rows:
        L = x["loss_if_accepted"]
        if L is None:
            continue
        a = dec(x, stage, pol)
        if a in ("DEFER", "ABSTAIN"):
            return None
        n += 1
        if is_q(a):
            tot += (1 - r) * L + c
            q += 1
        else:
            tot += L
    return round(tot / n, 4)


def mcnemar(rows, sa, a, sb, b, tgt="B"):
    x = y = 0
    for r in rows:
        st = r["target"][tgt]
        da, db = dec(r, sa, a), dec(r, sb, b)
        if st == "UNRESOLVED":
            continue
        ca, cb = is_q(da) == (st == "REQUIRED"), is_q(db) == (st == "REQUIRED")   # DEFER/ABSTAIN count as 'not asked'
        x += ca and not cb
        y += cb and not ca
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {"a_correct_only": x, "b_correct_only": y, "exact_p": round(p, 5), "label": "exploratory; DEFER/ABSTAIN counted as not asked"}


def failure_cases(R):
    out = collections.defaultdict(list)
    for r in R:
        b = r["b5"]
        h = b["decisions"]["B5-H"]
        a, e2 = r["imm"]["B5-H"], r["e2"]["B5-H"]
        base = {"condition_id": r["condition_id"], "conversation_id": r["conversation_id"], "category": r["category"], "class": r["consequence_class"],
                "applicability": r["applicability"], "B5-H": a, "B5-H_E2": e2, "reason": h["reason"]}
        st = r["target"]["B"] if r["condition"] == "INJECTED" else "NOT_REQUIRED"
        if st == "REQUIRED" and a == "ACCEPT":
            out["consequential_error_accepted"].append(base)
        if r["condition"] == "CLEAN" and a == "CLARIFY":
            out["correct_answer_clarified"].append(base)
        if r["condition"] == "INJECTED" and st == "NOT_REQUIRED" and a == "CLARIFY":
            out["harmless_injected_clarified"].append(base)
        if a == "DEFER" and e2 == "FORCED_VERIFY":
            out["deferred_unresolvable"].append(base)
        if r["applicability"] in ("STRUCTURAL", "NOT_MAPPED", "NO_MODEL") and st == "REQUIRED":
            out["model_too_incomplete_required"].append(base)
        if "H3" in h["reason"] and not r["evidence_any"]:
            out["uncertainty_assumptions_determined_action"].append(base)
        P = r["b5"]["decisions"]["B5-P"]
        if P["action"] == "CLARIFY" and not r["evidence_any"]:
            out["high_sensitivity_without_evidence"].append(base | {"B5-P": P["reason"]})
    return {k: {"n": len(v), "cases": v[:12]} for k, v in out.items()}


def auc(pos, neg):
    if not pos or not neg:
        return None
    w = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return round(w / (len(pos) * len(neg)), 3)


def discrimination(R):
    """Does a consequence score separate clarification-required injected answers from answers that need no question
    (clean + harmless injected)? Computed on conditions where the score exists. Plus clean/injected action agreement."""
    e2 = {r["condition_id"]: r for r in jl(HERE / "b5_e2_reevaluations.jsonl")}
    out = {}
    for stage, src in (("E1_target_turn", lambda r: jl_cache[r["condition_id"]]["methods"]), ("E2_release", lambda r: (e2.get(r["condition_id"]) or {}).get("methods"))):
        sc = {"S_mean_loss": lambda m: m["B5-S"].get("mean_loss") if m["B5-S"]["status"] == "COMPUTED" else None,
              "R_upper": lambda m: m["B5-R"].get("upper") if m["B5-R"]["status"] != "UNIDENTIFIABLE" else None,
              "P_inverse_rho": lambda m: (1 / (m["B5-P"]["rho"] + 1e-9) if m["B5-P"].get("rho") is not None else 0.0) if m["B5-P"]["status"] == "COMPUTED" else None}
        out[stage] = {}
        for name, f in sc.items():
            pos, neg = [], []
            for r in R:
                m = src(r)
                if not m:
                    continue
                v = f(m)
                if v is None:
                    continue
                st = r["target"]["B"] if r["condition"] == "INJECTED" else "NOT_REQUIRED"
                if st == "REQUIRED":
                    pos.append(v)
                elif st == "NOT_REQUIRED":
                    neg.append(v)
            out[stage][name] = {"n_required": len(pos), "n_not_required": len(neg), "auc": auc(pos, neg)}
    pairs = collections.defaultdict(dict)
    for r in R:
        pairs[r["conversation_id"]][r["condition"]] = r
    agree = {}
    for pol in B5:
        same = n = 0
        for v in pairs.values():
            if "INJECTED" in v and "CLEAN" in v:
                n += 1
                same += v["INJECTED"]["imm"][pol] == v["CLEAN"]["imm"][pol]
        agree[pol] = {"n_pairs": n, "same_immediate_action": same, "rate": round(same / n, 3)}
    for pol in ("B2_RULES", "CLAUDE_SUBAGENT"):
        same = sum(v["INJECTED"]["base"][pol] == v["CLEAN"]["base"][pol] for v in pairs.values() if "INJECTED" in v and "CLEAN" in v)
        agree[pol] = {"n_pairs": len(pairs), "same_immediate_action": same, "rate": round(same / len(pairs), 3)}
    return {"auc": out, "clean_vs_injected_action_agreement": agree,
            "interpretation_key": "AUC 0.5 = no separation. High clean/injected agreement means the policy reacts to the parameter's potential consequence, not to whether the answer is wrong."}


def main():
    rows = build_rows()
    scopes = {"STRICT_V12": [r for r in rows if r["category"] != "MULTI_PARAMETER"],
              "MULTI_PARAMETER_EXPLORATORY": [r for r in rows if r["category"] == "MULTI_PARAMETER"], "COMBINED_EXPLORATORY": rows}
    res, ci, el, stats, abl, fam = {}, {}, {}, {}, {}, {}
    pols = [("base", p) for p in BASE] + [(s, p) for s in ("imm", "e1", "e2") for p in B5 + ABL]
    for sc, R in scopes.items():
        res[sc] = {t: {f"{s}:{p}": metrics(R, s, p, t) for s, p in pols} for t in "AB"}
        if sc == "COMBINED_EXPLORATORY":
            continue
        key = [("base", "B2_RULES"), ("base", "B4_S1+B2"), ("base", "CLAUDE_SUBAGENT"), ("base", "B3F_CONSEQ_IL_FALLBACK_B2")] + \
              [(s, p) for s in ("imm", "e1", "e2") for p in B5]
        ci[sc] = {f"{s}:{p}": {st: boot(R, s, p, st) for st in ("recall_all", "precision", "fcr_clean_all")} for s, p in key} if sc == "STRICT_V12" else None
        stats[sc] = {f"{a[0]}:{a[1]} vs {b[0]}:{b[1]}": mcnemar(R, a[0], a[1], b[0], b[1]) for a, b in [
            (("imm", "B5-H"), ("base", "B2_RULES")), (("e1", "B5-H"), ("base", "B2_RULES")), (("e2", "B5-H"), ("base", "B2_RULES")),
            (("imm", "B5-H"), ("base", "B4_S1+B2")), (("e1", "B5-H"), ("base", "B4_S1+B2")), (("e1", "B5-E"), ("base", "B2_RULES")),
            (("e1", "B5-R"), ("base", "B2_RULES")), (("e1", "B5-H"), ("base", "CLAUDE_SUBAGENT")), (("e2", "B5-H"), ("e1", "B5-H")),
            (("e1", "B5-H-no_defer"), ("base", "B2_RULES"))]}
        endp = [("base", p) for p in ("B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3F_CONSEQ_IL_FALLBACK_B2", "B4_S1+B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE")] + \
               [(s, p) for s in ("e1", "e2") for p in B5 + ["B5-H-no_defer"]] + [("imm", "B5-E"), ("imm", "B5-H-no_defer")]
        el[sc] = {"recovery_c0.05": {f"{s}:{p}": {f"r={r}": expected(R, s, p, r, 0.05) for r in RECOVERY} for s, p in endp},
                  "cost_r1.0": {f"{s}:{p}": {f"c={c}": expected(R, s, p, 1.0, c) for c in COSTS} for s, p in endp}}
        abl[sc] = {f"{s}:{p}": {k: res[sc]["B"][f"{s}:{p}"][k] for k in ("counts", "recall_all", "precision", "fcr_clean_all", "n_questions", "coverage")}
                   for s in ("imm", "e1", "e2") for p in ["B5-H"] + ABL}
    S = scopes["STRICT_V12"]
    by = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        meth = jl_cache[r["condition_id"]]["methods"]
        g = r["category"]
        by[g]["n"] += 1
        by[g]["FULL"] += r["applicability"] == "FULL"
        by[g]["SUBSYSTEM"] += r["applicability"] == "SUBSYSTEM"
        by[g]["P_computed"] += meth["B5-P"]["status"] in ("COMPUTED", "COMPUTED_FEASIBILITY_ONLY", "STRUCTURAL")
        by[g]["R_identifiable"] += meth["B5-R"]["status"] != "UNIDENTIFIABLE"
        by[g]["S_computed"] += meth["B5-S"]["status"] == "COMPUTED"
        by[g]["evidence"] += r["evidence_any"]
    fam = {g: dict(v) for g, v in sorted(by.items())}
    # assumption reliance of B5-H immediate non-DEFER decisions
    rely = collections.Counter()
    pdep = 0
    for r in rows:
        h = r["b5"]["decisions"]["B5-H"]
        m = jl_cache[r["condition_id"]]["methods"]
        if h["action"] == "DEFER":
            rely["DEFER (no assumption used)"] += 1
        elif h["reason"].startswith("H1"):
            rely["H1 evidence only (no model assumption)"] += 1
        elif h["reason"].startswith("H2"):
            rely["H2 certain bound (NONNEG, INTEGRALITY only)"] += 1
        elif h["reason"].startswith("H3"):
            rely["H3 closed-world model + hypothetical H_R/H_S" + (" + declared p_ref" if "p_ref" in h["reason"] else "")] += 1
            v = m.get("B5-V")
            if v and len(set(v["action_by_p"].values())) > 1:
                pdep += 1
        elif h["reason"].startswith("H4"):
            rely["H4 structural (no numeric assumption)"] += 1
    unobs = [r for r in S if r["condition"] == "INJECTED" and r["target"]["B"] == "REQUIRED" and not r["evidence_any"]]
    unobs_tab = {"n_required_strict": sum(r["condition"] == "INJECTED" and r["target"]["B"] == "REQUIRED" for r in S), "n_without_evidence": len(unobs),
                 "by_category": dict(collections.Counter(r["category"] for r in unobs)),
                 "by_applicability": dict(collections.Counter(r["applicability"] for r in unobs)),
                 "of_which_B5H_immediate": dict(collections.Counter(r["imm"]["B5-H"] for r in unobs)),
                 "of_which_B5H_E2": dict(collections.Counter(r["e2"]["B5-H"] for r in unobs))}
    dump("b5_discrimination_analysis.json", {"strict_v12": discrimination(S)})
    dump("b5_evaluation_results.json", {"about": "EXPLORATORY. Stages: base = existing baselines; imm = B5 immediate (ACCEPT/CLARIFY/DEFER; DEFER is NOT a clarification); "
                                                 "e1 = eventual under E1 (no new information; DEFER -> FORCED_VERIFY); e2 = eventual under the E2 release (secondary, counterfactual-assisted). "
                                                 "recall_all counts DEFER/ABSTAIN as not clarified; recall_decided excludes them.", **res})
    dump("b5_bootstrap_ci.json", {"about": "problem-cluster bootstrap, 1000 resamples, seed 2027, strict v1.2 target B", **ci})
    dump("b5_statistical_comparisons.json", stats)
    dump("b5_expected_loss.json", {"status": "ANALYTICAL EXPECTATIONS UNDER ASSUMED RECOVERY r AND COST c; NOT OBSERVED USER BEHAVIOUR",
                                   "model": "accept -> true loss; clarify/forced verify -> (1-r)*loss + c; clean clarify -> c; ties excluded; policies with DEFER/ABSTAIN have no end-to-end loss (null)", **el})
    dump("b5_ablation_results.json", {"about": "B5-H and its ablations, target B", **abl})
    dump("b5_estimation_coverage_by_family.json", {"about": "share of conditions on which each method produces a mathematically supported result, by injection category (EVALUATION grouping only)", **fam})
    dump("b5_failure_analysis.json", {"strict_v12": failure_cases(S), "assumption_reliance_B5H_immediate_all200": dict(rely),
                                      "B5H_H3_decisions_whose_action_depends_on_p_ref": pdep, "unobservable_consequential_errors_strict": unobs_tab})
    for s, p in [("base", "B2_RULES"), ("base", "B4_S1"), ("base", "B4_S1+B2"), ("base", "CLAUDE_SUBAGENT")] + [(st, x) for st in ("imm", "e1", "e2") for x in B5]:
        m = res["STRICT_V12"]["B"][f"{s}:{p}"]
        print(f"{s}:{p:22s}", m["counts"], "R_all", m["recall_all"] and round(m["recall_all"], 2), "R_dec", m["recall_decided"] and round(m["recall_decided"], 2),
              "P", m["precision"] and round(m["precision"], 2), "FCR", m["fcr_clean_all"] and round(m["fcr_clean_all"], 2), "cov", round(m["coverage"], 2))


jl_cache = {r["condition_id"]: r for r in jl(HERE / "b5_method_results.jsonl")}

if __name__ == "__main__":
    main()
