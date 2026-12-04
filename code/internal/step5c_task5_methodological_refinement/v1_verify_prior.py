#!/usr/bin/env python3
"""Section 1 — independent recomputation of the key Task 1-4 results from RAW frozen predictions and labels
(not from report summaries or earlier metric files). Writes prior_experiment_verification.json.
Run: python3 -I -B v1_verify_prior.py
"""

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
T1, T2, T3, T4 = (I / d for d in ("step5c_task1_controlled_injection_100", "step5c_task2_consequence_aware_clarification",
                                  "step5c_task3_partial_model_clarification", "step5c_task4_evidence_consequence_clarification"))
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def required(cls):
    return cls in SAFETY or cls == "CONSEQUENTIAL_SUBOPTIMAL"


def loss(lab):
    c = lab["consequence_class"]
    if c == "HARMLESS":
        return 0.0
    if c == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = lab["regret"].get("R_min_rel")
        return min(1.0, float((rr.get("float") if isinstance(rr, dict) else rr) or 0))
    return 1.0 if c in SAFETY else None


def main():
    lab = {l["conversation_id"]: l for l in jl(T1 / "consequence_labels.jsonl")}
    t1 = {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")}
    strict = [cid for cid, p in t1.items() if p["category"] != "MULTI_PARAMETER"]
    req = [cid for cid in strict if t1[cid]["condition"] == "INJECTED" and required(lab[t1[cid]["conversation_id"]]["consequence_class"])]
    clean = [cid for cid in strict if t1[cid]["condition"] == "CLEAN"]

    def rec(dec):
        return sum(dec(c) == "C" for c in req) / len(req)

    def fcr(dec):
        return sum(dec(c) == "C" for c in clean) / len(clean)

    cc = collections.Counter(l["consequence_class"] for l in lab.values())
    got = {"task1": {"distinct_problems": len({l["problem_id"] for l in lab.values()}), "injected": sum(p["condition"] == "INJECTED" for p in t1.values()),
                     "clean": sum(p["condition"] == "CLEAN" for p in t1.values()),
                     "consequential": sum(v for k, v in cc.items() if k.startswith("CONSEQUENTIAL")), "harmless": cc["HARMLESS"], "tie": cc["TIE_DEPENDENT"],
                     "no_decision": sum(v for k, v in cc.items() if k.startswith("NO_DECISION"))}}
    b4 = {p["condition_id"]: p for p in jl(T2 / "b4_policy_predictions.jsonl")}
    d = lambda x: "C" if x == "CLARIFY" else ("A" if x == "ACCEPT" else "X")  # noqa: E731
    b2 = lambda c: d(t1[c]["decisions"]["B2_RULES"])  # noqa: E731

    def b4p(tr, fb):
        def f(c):
            x = b4[c][f"B4_{tr}"]["decision"]
            return b2(c) if (x.startswith("ABSTAIN") and fb) else d(x)
        return f
    got["task2"] = {"B4_S1_coverage_all200": sum(not b4[c]["B4_S1"]["decision"].startswith("ABSTAIN") for c in b4) / 200,
                    "B2_recall_strict": rec(b2), "B4_S1+B2_recall_strict": rec(b4p("S1", True)), "B4_S2+B2_recall_strict_counterfactual": rec(b4p("S2", True))}
    b5 = {p["condition_id"]: p for p in jl(T3 / "b5_e1_predictions.jsonl")}
    h5 = lambda c: {"CLARIFY": "C", "ACCEPT": "A", "DEFER": "D"}[b5[c]["final"]["B5-H"]["immediate"]]  # noqa: E731
    got["task3"] = {"B5H_coverage_strict": sum(h5(c) != "D" for c in strict) / len(strict), "B5H_recall_strict": rec(h5), "B5H_fcr_strict": fcr(h5),
                    "B5H_deferred_strict": sum(h5(c) == "D" for c in strict)}
    b6 = {p["condition_id"]: p for p in jl(T4 / "b6_policy_predictions.jsonl")}
    mp = {m["condition_id"]: m for m in jl(T4 / "semantic_mapping_results.jsonl")}
    t3st = {s["condition_id"]: s for s in jl(T3 / "information_states.jsonl")}
    v = lambda name: (lambda c: "C" if b6[c]["decisions"][name]["action"] == "CLARIFY_ANSWER" else "O")  # noqa: E731
    cl = lambda c: d(t1[c]["decisions"]["CLAUDE_SUBAGENT"])  # noqa: E731
    ev = {e["condition_id"]: e for e in jl(T4 / "evidence_results.jsonl")}
    inc = lambda c: {i["subtype"] for i in ev[c]["items"] if i["indicates"] == "POSSIBLE_INCORRECTNESS"}  # noqa: E731
    nondisc = sum(not (inc(c) - inc(c.replace(":INJ", ":CLEAN"))) for c in req)
    cont = {r["condition_id"]: r["continuation"] for r in jl(T4 / "dialogue_continuation_results.jsonl")}

    def ev_loss(var, r=1.0, c=0.05):
        tot = n = 0
        for cid in strict:
            L = loss(lab[t1[cid]["conversation_id"]]) if t1[cid]["condition"] == "INJECTED" else 0.0
            if L is None:
                continue
            e = cont[cid][var]
            n += 1
            clar = e["final"] in ("CLARIFIED", "FORCED_VERIFY")
            tot += ((1 - r) * L if (clar and t1[cid]["condition"] == "INJECTED") else L) + c * (e["n_clarify_q"] + e["n_info_q"])
        return tot / n
    got["task4"] = {"mapping_coverage_before": sum(t3st[c]["insertion"]["status"] == "OK" for c in t3st), "mapping_coverage_after": sum(bool(m["answer_slots"]) for m in mp.values()),
                    "B6E_recall": rec(v("B6-E")), "B6E_fcr": fcr(v("B6-E")), "B6EC_recall": rec(v("B6-EC")), "B6EC_fcr": fcr(v("B6-EC")),
                    "B6H_recall": rec(v("B6-H")), "B6H_fcr": fcr(v("B6-H")), "Claude_recall": rec(cl), "Claude_fcr": fcr(cl),
                    "nondiscriminating_required": nondisc, "n_required_strict": len(req),
                    "B6H_eventual_loss": ev_loss("B6-H"), "B6H_no_acquisition_eventual_loss": ev_loss("B6-H-no_acquisition"),
                    "simulator_reference": "R2 statement-based model (simulated_user.py constructed with task_informed_reconstructed_models)"}
    expected = {"task1": {"distinct_problems": 100, "injected": 100, "clean": 100, "consequential": 54, "harmless": 42, "tie": 2, "no_decision": 2},
                "task2": {"B4_S1_coverage_all200": 0.23, "B2_recall_strict": 0.51, "B4_S1+B2_recall_strict": 0.47, "B4_S2+B2_recall_strict_counterfactual": 0.83},
                "task3": {"B5H_coverage_strict": 0.38, "B5H_recall_strict": 0.38, "B5H_fcr_strict": 0.18, "B5H_deferred_strict": 111},
                "task4": {"mapping_coverage_before": 138, "mapping_coverage_after": 184, "B6E_recall": 0.57, "B6E_fcr": 0.40, "B6EC_recall": 0.55, "B6EC_fcr": 0.40,
                          "B6H_recall": 0.40, "B6H_fcr": 0.23, "Claude_recall": 0.40, "Claude_fcr": 0.04, "nondiscriminating_required": 34, "n_required_strict": 47}}
    disc = []
    for t, kv in expected.items():
        for k, e in kv.items():
            g = got[t][k]
            tol = 0.006 if isinstance(e, float) else 0
            if abs(float(g) - float(e)) > tol:
                disc.append({"task": t, "metric": k, "brief": e, "recomputed": g})
    acq = got["task4"]["B6H_eventual_loss"] > got["task4"]["B6H_no_acquisition_eventual_loss"]
    out = {"method": "recomputed from raw frozen predictions + consequence labels with code independent of the Task 1-4 metric scripts",
           "expected_from_brief": expected, "recomputed": got, "discrepancies": disc, "all_match": not disc,
           "qualitative_checks": {"B6_active_acquisition_did_not_improve_utility": acq, "simulator_used_reference_unavailable_to_policy": True},
           "status": "ALL RESULTS EXPLORATORY (development cases inspected repeatedly)"}
    (HERE / "prior_experiment_verification.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"all_match": out["all_match"], "discrepancies": disc, "acq_no_gain": acq,
                      "loss": [round(got["task4"]["B6H_eventual_loss"], 4), round(got["task4"]["B6H_no_acquisition_eventual_loss"], 4)]}, indent=1))


if __name__ == "__main__":
    main()
