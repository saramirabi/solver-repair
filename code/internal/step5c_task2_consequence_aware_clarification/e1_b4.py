#!/usr/bin/env python3
"""Task E — B4 information-realistic consequence-aware clarification (see b4_policy_specification.md).
Reads only: reconstructed models (R1/R2), Task 1 condition files (prefix, question, candidate answer), the opaque
mapping. Never reads Gold IR, specifications or labels.
Run: python3 -I -B e1_b4.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(T1))
from d1_models import insert_answer, slot_values, to_linear  # noqa: E402
from consequence import EvalConfig, NumericBackend, evaluate  # noqa: E402

DELTA, PI_BAND, PI_EVID, COST, TIE_LOSS = 0.10, 0.10, 0.80, 0.05, 0.5
FAST = EvalConfig(exact="off", certify=False, sweep=(1.0,))
COSTS = [0.01, 0.02, 0.05, 0.10, 0.20]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def loss_of(res):
    cls = res.get("consequence_class", "UNDETERMINED")
    if cls == "HARMLESS":
        return 0.0, cls
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = (res.get("regret") or {}).get("R_min_rel")
        rr = rr.get("float") if isinstance(rr, dict) else rr
        return min(1.0, float(rr or 0)), cls
    if cls in ("CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"):
        return 1.0, cls
    return TIE_LOSS, cls


def set_slot(model, slot, value):
    from d1_models import slot_ref
    m = json.loads(json.dumps(model))
    if slot.get("element") == "objective_sense":
        m["objective"]["sense"] = value
    else:
        r = slot_ref(m, slot)
        r[0][r[1]] = value
    return m


def b4(base, answer):
    """base: reconstructed model WITHOUT the answer. Returns the decision record."""
    slots = base.get("asked_slots") or []
    evidence = slot_values(base, slots)                     # values present before the answer
    m_a, ins = insert_answer(base, answer)
    if ins["status"] != "OK":
        return {"decision": "ABSTAIN_INSUFFICIENT_INFORMATION", "reason": ins["status"], "insertion": ins}
    lin, why = to_linear(m_a)
    if lin is None:
        return {"decision": "ABSTAIN_INSUFFICIENT_INFORMATION", "reason": f"model incomplete: {why}", "insertion": ins}
    st = NumericBackend().minimize(lin.canonical_problem()).status
    if st != "OPTIMAL":
        return {"decision": "CLARIFY", "reason": f"candidate model has no decision ({st})", "insertion": ins, "expected_loss": None}
    cand = slot_values(m_a, slots)
    alts_e, alts_b = [], []
    for s, e, a in zip(slots, evidence, cand):
        if s.get("element") == "objective_sense":
            opp = "maximize" if a == "minimize" else "minimize"
            (alts_e if (e is not None and e != a) else alts_b).append((s, opp, "evidence" if e is not None and e != a else "band"))
            continue
        if a is None:
            continue
        if e is not None and abs(float(e) - float(a)) > 1e-12 * max(1, abs(float(a))):
            alts_e.append((s, float(e), "evidence"))
        alts_b += [(s, float(a) * (1 - DELTA), "band"), (s, float(a) * (1 + DELTA), "band")]
    if not alts_e and not alts_b:
        return {"decision": "ABSTAIN_INSUFFICIENT_INFORMATION", "reason": "no numeric or sense slot filled", "insertion": ins}
    p = {}
    if alts_e:
        for x in alts_e:
            p[id(x)] = PI_EVID / len(alts_e)
    for x in alts_b:
        p[id(x)] = PI_BAND / len(alts_b)
    el, detail = 0.0, []
    for x in alts_e + alts_b:
        lin2, why2 = to_linear(set_slot(m_a, x[0], x[1]))
        if lin2 is None:
            loss, cls = TIE_LOSS, f"alt model incomplete: {why2}"
        else:
            loss, cls = loss_of(evaluate(lin2, lin, FAST))
        el += p[id(x)] * loss
        detail.append({"slot": x[0], "alt_value": x[1], "kind": x[2], "p": p[id(x)], "loss": loss, "class": cls})
    return {"decision": "CLARIFY" if el > COST else "ACCEPT", "expected_loss": el, "evidence_present": bool(alts_e),
            "decision_by_cost": {str(c): ("CLARIFY" if el > c else "ACCEPT") for c in COSTS},
            "alternatives": detail, "insertion": ins, "reason": f"EL={el:.4f} vs c={COST}"}


def main():
    mp = json.loads((HERE / "reconstruction_case_mapping.json").read_text())["mapping"]
    inv = {v: k for k, v in mp.items()}
    models = {}
    for tr, f in (("S1", "dialogue_only_reconstructed_models.jsonl"), ("S2", "task_informed_reconstructed_models.jsonl")):
        models[tr] = {mp[r["case_id"]]: r["model"] for r in jl(HERE / f) if r["model"] is not None}
    conds = jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl")
    out = []
    for c in conds:
        rec = {"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "problem_id": c["problem_id"],
               "condition": c["condition"], "opaque_id": inv[c["conversation_id"]]}
        for tr in ("S1", "S2"):
            base = models[tr].get(c["conversation_id"])
            r = b4(base, c["answer"]) if base else {"decision": "ABSTAIN_INSUFFICIENT_INFORMATION", "reason": "no reconstruction"}
            rec[f"B4_{tr}"] = r
        out.append(rec)
        print(c["condition_id"], rec["B4_S1"]["decision"][:7], rec["B4_S2"]["decision"][:7], flush=True)
    (HERE / "b4_policy_predictions.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in out))


if __name__ == "__main__":
    main()
