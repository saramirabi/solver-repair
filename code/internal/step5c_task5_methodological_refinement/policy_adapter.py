"""Uniform adapters for every registered DEPLOYABLE policy (POLICY SIDE; reads no files).

Every adapter receives the same S1 record:
  {"prefix": [...], "question": str, "answer": str}
plus documented policy-specific representations DERIVED FROM S1 by frozen upstream stages (looked up by the runner):
  "r1_model"          agent-side dialogue-only reconstruction (blind subagent, Task 2 protocol)
  "semantic_record"   semantic-mapper output for this condition (isolated subagent, Task 4 protocol) or None
  "external_decision" decision of an externally executed isolated policy (Claude subagent policy, Task 1 protocol)
No adapter ever receives a condition id, condition identity, counterpart, Gold IR, statement, specification or label.
Actions are normalised to ACCEPT_PROVISIONAL | CLARIFY_ANSWER | ASK_MISSING_INFORMATION | DEFER | ABSTAIN.
Oracle / evaluator-side policies (B3, ORACLE_CONSEQUENCE) and counterfactual ones (B4-S2) are NOT adapters here.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
for d in ("step5c_task2_consequence_aware_clarification", "step5c_task3_partial_model_clarification", "step5c_task4_evidence_consequence_clarification"):
    sys.path.insert(0, str(I / d))
sys.path.insert(0, str(HERE))

ADAPTER_VERSION = "policy_adapter.1.0"
NORM = {"ACCEPT": "ACCEPT_PROVISIONAL", "CLARIFY": "CLARIFY_ANSWER", "DEFER": "DEFER", "ABSTAIN": "ABSTAIN",
        "ABSTAIN_INSUFFICIENT_INFORMATION": "ABSTAIN", "ACCEPT_PROVISIONAL": "ACCEPT_PROVISIONAL", "CLARIFY_ANSWER": "CLARIFY_ANSWER",
        "ASK_MISSING_INFORMATION": "ASK_MISSING_INFORMATION"}
ALLOWED_INPUT_KEYS = {"prefix", "question", "answer", "r1_model", "semantic_record", "external_decision"}


def _check(x):
    extra = set(x) - ALLOWED_INPUT_KEYS
    if extra:
        raise ValueError(f"forbidden policy input fields: {sorted(extra)}")
    for t in x["prefix"]:
        if set(t) - {"client_turn", "agent", "user"}:
            raise ValueError("forbidden fields in dialogue turn")


def b0(x):
    return {"action": "ACCEPT_PROVISIONAL"}


def b1(x):
    return {"action": "CLARIFY_ANSWER", "question_type": "VERIFICATION"}


def b2(x):
    import b2_frozen
    d, sig = b2_frozen.b2(x["prefix"], x["question"], x["answer"])
    return {"action": NORM[d], "detail": {"signals": sig}}


def b4_s1(x):
    import e1_b4
    if not x.get("r1_model"):
        return {"action": "ABSTAIN", "detail": {"reason": "no reconstruction"}}
    r = e1_b4.b4(x["r1_model"], x["answer"])
    return {"action": NORM[r["decision"]], "detail": {"reason": r.get("reason")}}


def b4_s1_b2(x):
    r = b4_s1(x)
    return b2(x) | {"detail": {"fallback": "B2"}} if r["action"] == "ABSTAIN" else r


def b5_h(x):
    import b5_policy
    o = b5_policy.decide(x.get("r1_model"), x["prefix"], x["question"], x["answer"])
    return {"action": NORM[o["decisions"]["B5-H"]["action"]], "detail": {"reason": o["decisions"]["B5-H"]["reason"]}}


def _b6(name):
    def run(x):
        import b6_policy
        o = b6_policy.decide(x.get("r1_model"), x["prefix"], x["question"], x["answer"], x.get("semantic_record"))
        d = o["decisions"][name]
        return {"action": d["action"], "question_type": (d.get("question") or {}).get("type"), "detail": {"reason": d["reason"]}}
    return run


def _b6v2(name):
    def run(x):
        import b6v2_policies
        o = b6v2_policies.decide_v2(x.get("r1_model"), x["prefix"], x["question"], x["answer"], x.get("semantic_record"))
        d = o["decisions"][name]
        return {"action": d["action"], "question_type": (d.get("question") or {}).get("type"), "detail": {"reason": d["reason"], "evidence_level": o["evidence_v2"]["level"]}}
    return run


def claude(x):
    d = x.get("external_decision")
    if d is None:
        return {"action": "ABSTAIN", "detail": {"reason": "external decision missing"}}
    return {"action": NORM[d["decision"]], "detail": {"confidence": d.get("confidence")}}


ADAPTERS = {"B0": b0, "B1": b1, "B2": b2, "B4-S1": b4_s1, "B4-S1+B2": b4_s1_b2, "B5-H": b5_h, "CLAUDE": claude,
            "B6-E": _b6("B6-E"), "B6-EC": _b6("B6-EC"), "B6-H": _b6("B6-H"),
            "B6-E-v2": _b6v2("B6-E-v2"), "B6-EC-v2": _b6v2("B6-EC-v2"), "B6-H-v2": _b6v2("B6-H-v2")}


def run_policy(policy_id, x):
    _check(x)
    out = ADAPTERS[policy_id](x)
    if out["action"] not in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN"):
        raise ValueError(f"unknown action {out['action']}")
    return out
