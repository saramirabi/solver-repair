#!/usr/bin/env python3
"""Phase F — F1 static decisions (S1 only) and F2 simulated continuation. Reads NO consequence labels.
The runner (not the policy) loads agent inputs and constructs the simulator; the agent sees only simulator responses.
Run: python3 -I -B f_run.py
"""

import collections
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
T3 = HERE.parent / "step5c_task3_partial_model_clarification"
sys.path.insert(0, str(HERE))
from protected import sha  # noqa: E402

fz = json.loads((HERE / "b6_freeze.json").read_text())
bad = [f for f, h in fz["files"].items() if sha(HERE / f) != h]
if bad:
    raise SystemExit(f"B6 freeze violated: {bad}")
import b6_policy as B  # noqa: E402
from simulated_user import SimulatedUser  # noqa: E402

F2_VARIANTS = B.VARIANTS + B.H_ABLATIONS


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def w(n, rows):
    (HERE / n).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def agent_inputs():
    pm = {p["conversation_id"]: p["model"] for p in jl(T3 / "partial_models.jsonl")}
    mp = json.loads((HERE / "semantic_mapper_case_mapping.json").read_text())["mapping"]
    sem = {}
    for b in (1, 2):
        for r in json.loads((HERE / f"semantic_mapper_io/mapper_output_batch{b}.json").read_text())["cases"]:
            sem[mp[r["case_id"]]] = r
    return pm, sem


def continuation(dec, out, sim, prefix, variant):
    """F2 path for one variant. Returns eventual record (no labels used)."""
    a = dec["action"]
    if a == "ACCEPT_PROVISIONAL":
        return {"final": "ACCEPT", "n_clarify_q": 0, "n_info_q": 0, "path": "accepted at target turn"}
    if a == "CLARIFY_ANSWER":
        return {"final": "CLARIFIED", "n_clarify_q": 1, "n_info_q": 0, "path": f"clarified at target turn ({dec['question']['type']})"}
    if a == "ABSTAIN":
        return {"final": "FORCED_VERIFY", "n_clarify_q": 1, "n_info_q": 0, "path": "abstained; verification forced at final decision"}
    charged = a == "ASK_MISSING_INFORMATION"
    q = dec["question"] if charged else {"type": "MODEL_COMPLETION", "target": "remaining elicitation"}
    resp = sim.respond(q)
    n_info = 1 if charged else 0
    if resp["response_type"] != "INFORMATION":
        return {"final": "FORCED_VERIFY", "n_clarify_q": 1, "n_info_q": n_info, "path": f"{a}: user unable to provide; verification forced",
                "response_type": resp["response_type"]}
    rv = B.reevaluate(resp["completed_model"], resp["answer_slots"] or [], out["evidence"], prefix, variant)
    if rv["action"] == "CLARIFY_ANSWER":
        return {"final": "CLARIFIED", "n_clarify_q": 1, "n_info_q": n_info, "path": f"{a} -> information -> clarify", "reeval": rv,
                "response_type": resp["response_type"]}
    return {"final": "ACCEPT", "n_clarify_q": 0, "n_info_q": n_info, "path": f"{a} -> information -> accept", "reeval": rv, "response_type": resp["response_type"]}


def main():
    pm, sem = agent_inputs()
    conds = jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl")
    clean = {c["conversation_id"]: c["answer"] for c in jl(T1 / "clean_control_conversations.jsonl")}
    mp2 = json.loads((T2 / "reconstruction_case_mapping.json").read_text())["mapping"]
    r2 = {mp2[r["case_id"]]: r["model"] for r in jl(T2 / "task_informed_reconstructed_models.jsonl")}
    preds, maps, evs, cons, qsel, cont, simlog = [], [], [], [], [], [], []
    rt = collections.defaultdict(float)
    for c in conds:
        t0 = time.perf_counter()
        o = B.decide(pm.get(c["conversation_id"]), c["dialogue_prefix"], c["question"], c["answer"], sem.get(c["condition_id"]))
        rt["decide_total"] += time.perf_counter() - t0
        for k, v in o["runtime_s"].items():
            rt[k] += v
        base = {"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "problem_id": c["problem_id"]}
        preds.append(base | {"decisions": {k: {"action": v["action"], "reason": v["reason"], "question_type": (v.get("question") or {}).get("type")}
                                           for k, v in o["decisions"].items()}, "prior_status": o["prior_status"]})
        maps.append(base | {k: o["mapping"].get(k) for k in ("parameter_role", "variable_reference", "constraint_reference", "mapping_candidates",
                                                             "mapping_confidence_type", "source_spans", "ambiguity_reason", "mapping_status", "mapping_stage",
                                                             "answer_slots", "detail")} | {"answer": c["answer"]})
        evs.append(base | o["evidence"])
        cons.append(base | {k: v for k, v in o["consequence"].items()})
        qsel.append(base | {"questions": {k: v["question"] for k, v in o["decisions"].items() if v.get("question")},
                            "actions": {k: v["action"] for k, v in o["decisions"].items()}})
        t0 = time.perf_counter()
        f2 = {}
        for var in F2_VARIANTS:
            sim = SimulatedUser(r2.get(c["conversation_id"]), c["condition"], clean[c["conversation_id"]], c["answer"])
            f2[var] = continuation(o["decisions"][var], o, sim, c["dialogue_prefix"], var)
            f2[var]["simulator_log"] = sim.log
        rt["f2_total"] += time.perf_counter() - t0
        cont.append(base | {"continuation": f2})
        print(c["condition_id"], o["mapping"]["mapping_status"][:6], o["evidence"]["incorrectness_evidence"], o["decisions"]["B6-H"]["action"], f2["B6-H"]["final"], flush=True)
    w("b6_policy_predictions.jsonl", preds)
    w("semantic_mapping_results.jsonl", maps)
    w("evidence_results.jsonl", evs)
    w("consequence_estimates.jsonl", cons)
    w("question_selection_results.jsonl", qsel)
    w("dialogue_continuation_results.jsonl", cont)
    (HERE / "b6_runtime.json").write_text(json.dumps({"note": "wall-clock seconds; not part of the reproducibility hash", "n_conditions": len(conds),
                                                      **{k: round(v, 3) for k, v in rt.items()}, "mean_decide_s": round(rt["decide_total"] / len(conds), 4)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
