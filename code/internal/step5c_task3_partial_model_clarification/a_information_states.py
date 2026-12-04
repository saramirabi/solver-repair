#!/usr/bin/env python3
"""Phase A — information state at the target turn (S1: dialogue prefix + agent question + candidate answer).

Partial models come from the frozen Task 2 R1 blind dialogue-only reconstruction (values with verbatim spans; unknowns
null). Each condition (injected / clean) gets its own state, computed from its own answer only.
Also verifies the Task 2 figures quoted in the Task 3 brief against the frozen Task 2 artifacts.
Run: python3 -I -B a_information_states.py
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
sys.path.insert(0, str(HERE))
import pm5 as lib5  # noqa: E402


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def dump(n, o):
    (HERE / n).write_text(json.dumps(o, indent=1, default=str) + "\n")


def load_inputs():
    """Agent-facing inputs only. Returns conditions (without the condition label) and R1 models keyed by conversation."""
    mp = json.loads((T2 / "reconstruction_case_mapping.json").read_text())["mapping"]
    r1 = {mp[r["case_id"]]: r["model"] for r in jl(T2 / "dialogue_only_reconstructed_models.jsonl")}
    conds = []
    for c in jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl"):
        conds.append({"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "problem_id": c["problem_id"],
                      "prefix": c["dialogue_prefix"], "question": c["question"], "answer": c["answer"]})
    return conds, r1


def verify_task2():
    cmp_ = json.loads((T2 / "comparative_policy_results.json").read_text())["STRICT_V12"]["B"]
    cov = json.loads((T2 / "model_reconstruction_coverage.json").read_text())
    det = json.loads((T2 / "detectability_consequence_matrix.json").read_text())
    b4 = jl(T2 / "b4_policy_predictions.jsonl")
    s1_cov = sum(not r["B4_S1"]["decision"].startswith("ABSTAIN") for r in b4) / len(b4)
    req = det["S1"].get("DETECTABLE|REQUIRED", 0) + det["S1"].get("UNDETECTABLE|REQUIRED", 0)
    got = {"B4_S1_coverage": round(s1_cov, 3), "B4_S1+B2_recall_strict_B": round(cmp_["B4_S1+B2"]["recall"], 3),
           "B2_recall_strict_B": round(cmp_["B2_RULES"]["recall"], 3), "B4_S2+B2_recall_strict_B": round(cmp_["B4_S2+B2"]["recall"], 3),
           "R1_complete_before_answer": cov["R1"]["complete_before_answer"],
           "S1_undetectable_required": det["S1"].get("UNDETECTABLE|REQUIRED", 0), "S1_required_total": req}
    brief = {"B4_S1_coverage": 0.23, "B4_S1+B2_recall_strict_B": 0.47, "B2_recall_strict_B": 0.51, "B4_S2+B2_recall_strict_B": 0.83,
             "R1_complete_before_answer": 7, "S1_undetectable_required": 42, "S1_required_total": 56}
    return {"brief": brief, "recomputed_from_frozen_task2": got,
            "all_match": all(abs(float(got[k]) - float(v)) < 0.006 for k, v in brief.items())}


def main():
    conds, r1 = load_inputs()
    pm = []
    for cid in sorted(r1):
        m = r1[cid]
        ent = lib5.entries(m) if m and m.get("variables") else []
        pm.append({"conversation_id": cid, "source": "Task 2 R1 blind dialogue-only reconstruction (frozen); unknown values = UNKNOWN",
                   "variables": [{"id": v["id"], "name": v.get("name"), "span": v.get("span"), "integer": bool(v.get("integer")),
                                  "integer_provenance": "RECONSTRUCTOR_ASSERTED_NO_SPAN"} for v in (m or {}).get("variables", [])],
                   "elements": ent, "asked_slots": (m or {}).get("asked_slots") or [],
                   "n_known": sum(e["status"] == "KNOWN" for e in ent), "n_unknown": sum(e["status"] == "UNKNOWN" for e in ent),
                   "structure_note": "OPEN WORLD: constraints not yet mentioned in the dialogue are not represented and may exist",
                   "model": m})
    (HERE / "partial_models.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in pm))
    states = []
    for c in conds:
        st, _ = lib5.information_state(r1.get(c["conversation_id"]), c["prefix"], c["answer"])
        states.append({"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "answer": c["answer"], **st})
    (HERE / "information_states.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in states))
    audit = {"n_partial_models": len(pm), "n_states": len(states),
             "applicability": dict(collections.Counter(s["applicability"] for s in states)),
             "insertion_status": dict(collections.Counter(s["insertion"]["status"] for s in states)),
             "evidence_any": sum(s["evidence_any"] for s in states),
             "evidence_types": dict(collections.Counter(k for s in states for k in ("text", "prior_value_conflict", "subsystem_infeasible_implicating_answer")
                                                        if s.get("evidence", {}).get(k))),
             "mean_unknown_elements_before_answer": round(sum(p["n_unknown"] for p in pm) / len(pm), 2),
             "partial_models_with_zero_unknowns": sum(p["n_unknown"] == 0 and p["elements"] != [] for p in pm),
             "task2_figures_verification": verify_task2(),
             "inputs": "R1 model (Task 2, blind, verbatim spans), dialogue prefix, agent question, the condition's own answer. No statement, Gold IR, labels or later turns."}
    dump("information_state_audit.json", audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
