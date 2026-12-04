#!/usr/bin/env python3
"""Phases G-I — evaluation (the ONLY Task 4 script that reads consequence labels / injection categories).
All comparisons are EXPLORATORY (the 100 cases were inspected in Tasks 1-3).
Run: python3 -I -B g_evaluate.py
"""

import collections
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
T3 = HERE.parent / "step5c_task3_partial_model_clarification"
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}
C = 0.05
RECOVERY = [1.0, 0.75, 0.5, 0.25, 0.0]
COSTS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
B6 = ["B6-E", "B6-C", "B6-EC", "B6-A", "B6-H"]
ABL = ["B6-E+A", "B6-C+A", "B6-H-no_semantic", "B6-H-no_contradiction", "B6-H-no_sensitivity", "B6-H-no_acquisition", "B6-H-no_defer"]
PRI = ["B6-H@prior_x0.5", "B6-H@prior_x2.0", "B6-EC@prior_x0.5", "B6-EC@prior_x2.0"]
BASE_T1 = ["B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE"]
NORM = {"CLARIFY": "CLARIFY_ANSWER", "ACCEPT": "ACCEPT_PROVISIONAL", "ABSTAIN": "ABSTAIN", "DEFER": "DEFER", "FORCED_VERIFY": "FORCED_VERIFY"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def dump(n, o):
    (HERE / n).write_text(json.dumps(o, indent=1, default=str) + "\n")


def target(cls):
    if cls in ("TIE_DEPENDENT", "UNDETERMINED"):
        return "UNRESOLVED"
    return "REQUIRED" if (cls in SAFETY or cls == "CONSEQUENTIAL_SUBOPTIMAL") else "NOT_REQUIRED"


def true_loss(lab):
    cls = lab["consequence_class"]
    if cls == "HARMLESS":
        return 0.0
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = lab["regret"].get("R_min_rel")
        return min(1.0, float((rr.get("float") if isinstance(rr, dict) else rr) or 0))
    return 1.0 if cls in SAFETY else None


def build():
    lab = {l["conversation_id"]: l for l in jl(T1 / "consequence_labels.jsonl")}
    t1 = {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")}
    b4 = {p["condition_id"]: p for p in jl(T2 / "b4_policy_predictions.jsonl")}
    b5 = {p["condition_id"]: p for p in jl(T3 / "b5_e1_predictions.jsonl")}
    b6 = {p["condition_id"]: p for p in jl(HERE / "b6_policy_predictions.jsonl")}
    f2 = {p["condition_id"]: p["continuation"] for p in jl(HERE / "dialogue_continuation_results.jsonl")}
    ev = {p["condition_id"]: p for p in jl(HERE / "evidence_results.jsonl")}
    cs = {p["condition_id"]: p for p in jl(HERE / "consequence_estimates.jsonl")}
    mp = {p["condition_id"]: p for p in jl(HERE / "semantic_mapping_results.jsonl")}
    rows = []
    for cid, p in t1.items():
        L = lab[p["conversation_id"]]
        inj = p["condition"] == "INJECTED"
        imm = {k: NORM[p["decisions"][k]] for k in BASE_T1}
        x = b4[cid]["B4_S1"]["decision"]
        imm["B4_S1"] = "ABSTAIN" if x.startswith("ABSTAIN") else NORM[x]
        imm["B4_S1+B2"] = imm["B2_RULES"] if x.startswith("ABSTAIN") else NORM[x]
        imm["B5-H"] = NORM[b5[cid]["final"]["B5-H"]["immediate"]]
        for k, v in b6[cid]["decisions"].items():
            imm[k] = v["action"]
        # eventual: baselines without continuation keep their immediate action; B5-H uses Task 3 E2 (counterfactual)
        evn = {}
        for k in BASE_T1 + ["B4_S1+B2"]:
            a = imm[k]
            evn[k] = {"final": "CLARIFIED" if a == "CLARIFY_ANSWER" else "ACCEPT", "n_clarify_q": int(a == "CLARIFY_ANSWER"), "n_info_q": 0}
        e5 = b5[cid]["final"]["B5-H"]["eventual_E2"]
        evn["B5-H (E2, counterfactual)"] = {"final": "CLARIFIED" if e5 in ("CLARIFY", "FORCED_VERIFY") else "ACCEPT", "n_clarify_q": int(e5 in ("CLARIFY", "FORCED_VERIFY")), "n_info_q": 0}
        for k, v in f2[cid].items():
            evn[k] = v
        rows.append({"condition_id": cid, "conversation_id": p["conversation_id"], "problem_id": p["problem_id"], "condition": p["condition"],
                     "category": p["category"], "family": L["nominal_family"], "class": L["consequence_class"] if inj else "CLEAN",
                     "target": target(L["consequence_class"]) if inj else "NOT_REQUIRED", "loss": true_loss(L) if inj else 0.0,
                     "imm": imm, "ev": evn, "evidence": ev[cid], "consequence": cs[cid], "mapping": mp[cid],
                     "t3_mapped": b5[cid]["insertion"] == "OK"})
    return rows


def metrics(R, pol):
    c = collections.Counter()
    for r in R:
        a = r["imm"][pol]
        c[a] += 1
        st = r["target"]
        q = a == "CLARIFY_ANSWER"
        if r["condition"] == "CLEAN":
            c["n_clean"] += 1
            c["clean_q"] += q
        if st == "REQUIRED":
            c["req"] += 1
            c["TP"] += q
        elif st == "NOT_REQUIRED":
            c["FP"] += q
            if r["condition"] == "INJECTED":
                c["harmless_inj"] += 1
                c["harmless_inj_q"] += q
    div = lambda a, b: a / b if b else None  # noqa: E731
    return {"actions": {k: c[k] for k in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN") if c[k]},
            "n_required": c["req"], "TP": c["TP"], "recall": div(c["TP"], c["req"]), "precision": div(c["TP"], c["TP"] + c["FP"]),
            "fcr_clean": div(c["clean_q"], c["n_clean"]), "harmless_injected_clarified_rate": div(c["harmless_inj_q"], c["harmless_inj"]),
            "n_clarification_questions": c["CLARIFY_ANSWER"], "n_information_questions": c["ASK_MISSING_INFORMATION"],
            "immediate_question_cost": round(C * (c["CLARIFY_ANSWER"] + c["ASK_MISSING_INFORMATION"]), 4),
            "coverage_decided": div(c["ACCEPT_PROVISIONAL"] + c["CLARIFY_ANSWER"], len(R))}


def eventual(R, pol, r=1.0, c=C):
    tot = n = 0.0
    m = collections.Counter()
    for x in R:
        e = x["ev"][pol]
        clar = e["final"] in ("CLARIFIED", "FORCED_VERIFY")
        nq = e["n_clarify_q"] + e["n_info_q"]
        m["clar_q"] += e["n_clarify_q"]
        m["info_q"] += e["n_info_q"]
        m["forced"] += e["final"] == "FORCED_VERIFY"
        if x["target"] == "REQUIRED":
            m["req"] += 1
            m["TP"] += clar
        if x["condition"] == "CLEAN":
            m["clean"] += 1
            m["clean_q"] += clar
        if x["loss"] is None:
            continue
        n += 1
        tot += ((1 - r) * x["loss"] if (clar and x["condition"] == "INJECTED") else x["loss"]) + c * nq
    return {"mean_loss_plus_question_cost": round(tot / n, 4), "eventual_recall": round(m["TP"] / m["req"], 4), "eventual_clean_clarification_rate": round(m["clean_q"] / m["clean"], 4),
            "n_clarification_questions": m["clar_q"], "n_information_questions": m["info_q"], "forced_verifications": m["forced"], "total_question_cost": round(c * (m["clar_q"] + m["info_q"]), 4)}


def boot(R, fn, B=1000, seed=2027):
    byp = collections.defaultdict(list)
    for r in R:
        byp[r["problem_id"]].append(r)
    keys = sorted(byp)
    rng = random.Random(seed)
    v = sorted(x for x in (fn([y for k in (rng.choice(keys) for _ in keys) for y in byp[k]]) for _ in range(B)) if x is not None)
    return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v)) - 1], 3)] if v else None


def mcnemar(R, a, b, stage="imm"):
    x = y = 0
    for r in R:
        if r["target"] == "UNRESOLVED":
            continue
        need = r["target"] == "REQUIRED"
        qa = (r["imm"][a] == "CLARIFY_ANSWER") if stage == "imm" else r["ev"][a]["final"] in ("CLARIFIED", "FORCED_VERIFY")
        qb = (r["imm"][b] == "CLARIFY_ANSWER") if stage == "imm" else r["ev"][b]["final"] in ("CLARIFIED", "FORCED_VERIFY")
        ca, cb = qa == need, qb == need
        x += ca and not cb
        y += cb and not ca
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {"a_correct_only": x, "b_correct_only": y, "exact_p": round(p, 5), "n_decided_pairs_compared": sum(r["target"] != "UNRESOLVED" for r in R),
            "label": "exploratory; correct = (clarified) == (clarification required); ASK/DEFER/ABSTAIN count as not clarified"}


def pair_agreement(R, pols):
    by = collections.defaultdict(dict)
    for r in R:
        by[r["conversation_id"]][r["condition"]] = r
    out = {}
    for p in pols:
        same = n = only_inj = only_clean = 0
        for v in by.values():
            if "INJECTED" in v and "CLEAN" in v:
                n += 1
                a, b = v["INJECTED"]["imm"][p], v["CLEAN"]["imm"][p]
                same += a == b
                only_inj += a == "CLARIFY_ANSWER" and b != "CLARIFY_ANSWER"
                only_clean += b == "CLARIFY_ANSWER" and a != "CLARIFY_ANSWER"
        out[p] = {"n_pairs": n, "same_action": same, "rate": round(same / n, 3), "clarify_injected_only": only_inj, "clarify_clean_only": only_clean,
                  "net_discrimination": only_inj - only_clean}
    return out


def evidence_pairs(R):
    by = collections.defaultdict(dict)
    for r in R:
        by[r["conversation_id"]][r["condition"]] = r
    sub = collections.defaultdict(collections.Counter)
    lvl = collections.Counter()
    for v in by.values():
        if "INJECTED" not in v or "CLEAN" not in v:
            continue
        si = {i["subtype"] for i in v["INJECTED"]["evidence"]["items"]}
        sc = {i["subtype"] for i in v["CLEAN"]["evidence"]["items"]}
        for s in si | sc:
            sub[s]["both" if (s in si and s in sc) else ("injected_only" if s in si else "clean_only")] += 1
        lvl[(v["INJECTED"]["evidence"]["incorrectness_evidence"], v["CLEAN"]["evidence"]["incorrectness_evidence"])] += 1
    by_target = collections.defaultdict(collections.Counter)
    for r in R:
        by_target[r["target"] if r["condition"] == "INJECTED" else "CLEAN"][r["evidence"]["incorrectness_evidence"]] += 1
    return {"subtype_firing_in_pairs": {k: dict(v) for k, v in sorted(sub.items())},
            "level_pairs_injected_vs_clean": {f"{a}|{b}": n for (a, b), n in sorted(lvl.items())},
            "level_by_target": {k: dict(v) for k, v in by_target.items()}}


def ev_cons_matrix(R):
    m = collections.Counter()
    for r in R:
        cs = r["consequence"]
        lo, hi = cs["severity_interval"]
        sev = "UNIDENTIFIABLE" if not cs["identifiable"] else ("HIGH(>=0.25)" if lo >= 0.25 else "LOW(<0.25)")
        grp = r["target"] if r["condition"] == "INJECTED" else "CLEAN"
        m[(r["evidence"]["incorrectness_evidence"], sev, grp)] += 1
    return {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(m.items())}


def failures(R):
    miss, fcl = collections.Counter(), collections.Counter()
    miss_cases, fcl_cases = [], []
    for r in R:
        d = r["imm"]["B6-H"]
        ev, cs, mp = r["evidence"], r["consequence"], r["mapping"]
        e2 = r["ev"]["B6-H"]
        if r["target"] == "REQUIRED" and d != "CLARIFY_ANSWER":
            if ev["incorrectness_evidence"] == "NONE" and mp["mapping_status"] == "MAPPED":
                k = "1_no_observable_error_evidence"
            elif mp["mapping_status"] != "MAPPED":
                k = "2_mapping_unresolved_or_wrong"
            elif not cs["identifiable"]:
                k = "3_missing_mathematical_structure"
            elif ev["incorrectness_evidence"] == "WEAK":
                k = "5_cost_too_high_under_assumed_model"
            else:
                k = "4_consequence_estimate_too_low"
            if d in ("ASK_MISSING_INFORMATION", "DEFER") and e2["final"] == "ACCEPT":
                k += "+6_question_selection_or_information_did_not_lead_to_clarification"
            miss[k] += 1
            miss_cases.append({"conversation_id": r["conversation_id"], "category": r["category"], "class": r["class"], "B6-H": d, "F2": e2["final"],
                               "evidence": ev["incorrectness_evidence"], "mapping": mp["mapping_status"], "consequence": cs["status"], "cause": k})
        if r["condition"] == "CLEAN" and d == "CLARIFY_ANSWER":
            subs = {i["subtype"] for i in ev["items"] if i["indicates"] == "POSSIBLE_INCORRECTNESS"}
            if subs & {"E1_prior_value", "E2_infeasible_known_rows"} and mp["mapping_stage"] == "2_semantic":
                k = "incorrect_mapping (semantic placement created a spurious conflict)"
            elif subs & {"E1_lexical", "E5_hedge", "E5_self_correction"} and not subs & {"E1_prior_value", "E2_arithmetic", "E2_infeasible_known_rows", "E3_negative", "E3_percent_over_100", "E4_goal_reversal"}:
                k = "ambiguous_but_valid_answer (weak lexical/hedge evidence)"
            elif subs:
                k = "genuine_evidence_misclassification (strong evidence on a correct answer)"
            else:
                k = "unsupported_risk_assumption"
            fcl[k] += 1
            fcl_cases.append({"conversation_id": r["conversation_id"], "category": r["category"], "evidence_subtypes": sorted(subs), "mapping_stage": mp["mapping_stage"], "cause": k})
    return {"missed_required_B6H_immediate": dict(miss), "missed_cases": miss_cases, "false_clarifications_clean_B6H": dict(fcl), "false_clarification_cases": fcl_cases}


def main():
    rows = build()
    S = [r for r in rows if r["category"] != "MULTI_PARAMETER"]
    M = [r for r in rows if r["category"] == "MULTI_PARAMETER"]
    base = BASE_T1 + ["B4_S1", "B4_S1+B2", "B5-H"]
    allp = base + B6 + ABL + PRI
    res = {sc: {p: metrics(R, p) for p in allp} for sc, R in (("STRICT_V12", S), ("MULTI_PARAMETER_EXPLORATORY", M), ("COMBINED_EXPLORATORY", rows))}
    evp = [p for p in rows[0]["ev"]]
    evres = {sc: {p: {f"r={r}": eventual(R, p, r) for r in RECOVERY} for p in evp} for sc, R in (("STRICT_V12", S), ("MULTI_PARAMETER_EXPLORATORY", M))}
    cost = {p: {f"c={c}": eventual(S, p, 1.0, c)["mean_loss_plus_question_cost"] for c in COSTS} for p in evp}
    key = ["B2_RULES", "B4_S1+B2", "B5-H", "CLAUDE_SUBAGENT"] + B6
    ci = {p: {"recall": boot(S, lambda s, p=p: metrics(s, p)["recall"]), "precision": boot(S, lambda s, p=p: metrics(s, p)["precision"]),
              "fcr_clean": boot(S, lambda s, p=p: metrics(s, p)["fcr_clean"])} for p in key}
    ci_ev = {p: {"eventual_recall": boot(S, lambda s, p=p: eventual(s, p)["eventual_recall"]),
                 "loss_r1_c0.05": boot(S, lambda s, p=p: eventual(s, p)["mean_loss_plus_question_cost"])} for p in ["B2_RULES", "CLAUDE_SUBAGENT", "B5-H (E2, counterfactual)"] + B6}
    stats = {f"{a} vs {b} [{st}]": mcnemar(S, a, b, st) for a, b, st in [
        ("B6-H", "B2_RULES", "imm"), ("B6-EC", "B2_RULES", "imm"), ("B6-H", "B5-H", "imm"), ("B6-H", "CLAUDE_SUBAGENT", "imm"),
        ("B6-E", "B6-C", "imm"), ("B6-EC", "B6-E", "imm"), ("B6-EC", "B6-C", "imm"), ("B6-H", "B6-EC", "imm"), ("B6-H", "B4_S1+B2", "imm"),
        ("B6-H", "B2_RULES", "ev"), ("B6-A", "B6-EC", "ev"), ("B6-H", "CLAUDE_SUBAGENT", "ev")]}
    # mapping
    t3cov = sum(r["t3_mapped"] for r in rows)
    st6 = collections.Counter(r["mapping"]["mapping_status"] for r in rows)
    with_slots = sum(bool(r["mapping"]["answer_slots"]) for r in rows)
    proxy = collections.Counter()
    rolemap = {"OBJECTIVE_COEFFICIENT": {"objective_coefficient"}, "CONSTRAINT_COEFFICIENT": {"constraint_coefficient"},
               "RHS_RESOURCE_LIMIT": {"constraint_rhs"}, "VARIABLE_BOUND": {"constraint_rhs", "variable_bound"}, "OBJECTIVE_SENSE": {"objective_sense"}}
    for r in rows:
        if r["category"] in rolemap and r["mapping"]["answer_slots"]:
            roles = {s.get("element") for s in r["mapping"]["answer_slots"]}
            proxy[(r["mapping"]["mapping_stage"], bool(roles & rolemap[r["category"]]))] += 1
    mapping_val = {"coverage_before_task3_deterministic": {"mapped": t3cov, "of": len(rows)},
                   "coverage_after_b6": {"with_any_answer_slot": with_slots, "status_counts": dict(st6), "of": len(rows)},
                   "semantic_stage_cases": sum(r["mapping"]["mapping_stage"] == "2_semantic" for r in rows),
                   "semantic_validation_problems": sum(len(r["mapping"]["detail"].get("validation_problems") or []) for r in rows),
                   "accuracy": "NOT ESTABLISHED: no independent human annotation exists. The role-agreement figure below compares the mapped parameter ROLE with the "
                               "injection category of the problem (evaluator-side). It is a CONSISTENCY PROXY only, not mapping accuracy.",
                   "role_agreement_proxy": {f"{a}|{'agree' if b else 'disagree'}": n for (a, b), n in sorted(proxy.items())},
                   "consequence_identifiable": {"b6": sum(r["consequence"]["identifiable"] for r in rows), "of": len(rows)}}
    dump("b6_evaluation_results.json", {"about": "EXPLORATORY. Immediate metrics count only CLARIFY_ANSWER as clarification; ASK/DEFER/ABSTAIN are not clarifications. "
                                                 "Realistic (S1) and counterfactual results must not be ranked together: 'B5-H (E2, counterfactual)' and all F2 eventual results use a "
                                                 "statement-based simulated user.", **res})
    dump("b6_eventual_results.json", {"status": "F2 SIMULATED CONTINUATION (counterfactual-assisted user model; NOT observed behaviour). r = simulated correction probability.",
                                      "results": evres, "cost_sensitivity_r1": cost})
    dump("b6_bootstrap_ci.json", {"about": "problem-cluster bootstrap, 1000 resamples, seed 2027, strict v1.2", "immediate": ci, "eventual_F2": ci_ev})
    dump("b6_statistical_comparisons.json", stats)
    dump("paired_decision_analysis.json", {"strict_v12": pair_agreement(S, base + B6 + ABL)})
    dump("evidence_pair_analysis.json", {"strict_v12": evidence_pairs(S), "all": evidence_pairs(rows)})
    dump("evidence_consequence_matrix.json", {"strict_v12": ev_cons_matrix(S)})
    dump("mapping_validation.json", mapping_val)
    dump("b6_ablation_results.json", {"about": "B6-H, its ablations and composite variants, strict v1.2. Not used to select a variant.",
                                      "immediate": {p: res["STRICT_V12"][p] for p in ["B6-E", "B6-C", "B6-EC", "B6-E+A", "B6-C+A", "B6-A", "B6-H"] + ABL[2:] + PRI},
                                      "eventual_r1": {p: evres["STRICT_V12"][p]["r=1.0"] for p in ["B6-E", "B6-C", "B6-EC", "B6-E+A", "B6-C+A", "B6-A", "B6-H"] + ABL[2:]}})
    dump("b6_failure_analysis.json", {"strict_v12": failures(S)})
    for p in ["B2_RULES", "B4_S1+B2", "B5-H", "CLAUDE_SUBAGENT"] + B6:
        m = res["STRICT_V12"][p]
        e = evres["STRICT_V12"].get(p, {}).get("r=1.0")
        print(f"{p:18s}", m["actions"], "R", round(m["recall"], 2), "P", m["precision"] and round(m["precision"], 2), "FCR", round(m["fcr_clean"], 2),
              "| EV", e and (e["eventual_recall"], e["eventual_clean_clarification_rate"], e["mean_loss_plus_question_cost"], e["n_clarification_questions"], e["n_information_questions"]))


if __name__ == "__main__":
    main()
