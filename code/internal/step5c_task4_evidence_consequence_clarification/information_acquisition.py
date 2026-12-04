"""Phase E — active information acquisition: question selection (POLICY SIDE; reads no files).

Four question types, never interchangeable:
  VERIFICATION        (CLARIFY_ANSWER)          observable contradiction about the answered value
  RISK_CONFIRMATION   (CLARIFY_ANSWER)          no contradiction, but the answered parameter is consequential
  MODEL_COMPLETION    (ASK_MISSING_INFORMATION) a missing model element blocks the consequence assessment
  DISAMBIGUATION      (ASK_MISSING_INFORMATION) the answer cannot be placed in the model uniquely
Expected information gain is NOT computed numerically (no calibrated model of user answers exists); a documented
decision-relevance heuristic is used instead: a question is worth asking only if its answer could change the
ACCEPT/CLARIFY decision (the decision interval is indeterminate) or is needed to place the value in the model.
"""

from __future__ import annotations

QTYPE_ACTION = {"VERIFICATION": "CLARIFY_ANSWER", "RISK_CONFIRMATION": "CLARIFY_ANSWER",
                "MODEL_COMPLETION": "ASK_MISSING_INFORMATION", "DISAMBIGUATION": "ASK_MISSING_INFORMATION"}


def _value_text(mapping):
    return ", ".join(mapping.get("source_spans") or [])[:120] or "your last answer"


def rank_missing(cons, mapping):
    """Order missing elements by relevance to the answered parameter (heuristic, documented):
    1 same row as an answered parameter, 2 objective sense, 3 objective coefficients, 4 other rows, 5 structure."""
    rows = {s.get("constraint_id") for s in mapping.get("answer_slots") or [] if s.get("constraint_id")}
    miss = cons.get("unknown_elements") or cons.get("resolvable_by_information") or []

    def pri(ref):
        head = ref.split(":")[0]
        if head in rows:
            return 1
        if ref == "obj:sense":
            return 2
        if head == "obj":
            return 3
        return 4 if ":" in ref else 5
    return sorted(miss, key=lambda r: (pri(r), r)), (min((pri(r) for r in miss), default=5))


def verification(evidence, mapping, cost):
    it = next((i for i in evidence["items"] if i["indicates"] == "POSSIBLE_INCORRECTNESS"), None)
    return {"type": "VERIFICATION", "action": "CLARIFY_ANSWER", "target": it["target_parameter"] if it else "answer",
            "text": f"I noticed a possible inconsistency ({it['subtype'] if it else 'evidence'}: {it['span'][:100] if it else ''}). Could you confirm the value you intended?",
            "reason": f"observable evidence {it['subtype'] if it else ''}", "cost": cost, "could_change_decision": True}


def risk_confirmation(cons, mapping, cost):
    return {"type": "RISK_CONFIRMATION", "action": "CLARIFY_ANSWER", "target": mapping.get("parameter_role") or "answer",
            "text": f"This value ({_value_text(mapping)}) could materially affect the solution. Can you confirm it is the intended value?",
            "reason": f"conditional consequence interval {cons['severity_interval']} ({cons['severity_basis']})", "cost": cost, "could_change_decision": True}


def model_completion(cons, mapping, cost):
    ranked, pri = rank_missing(cons, mapping)
    tgt = ranked[0] if ranked else "model structure"
    return {"type": "MODEL_COMPLETION", "action": "ASK_MISSING_INFORMATION", "target": tgt, "all_missing": ranked,
            "text": f"To check how your answer affects the plan I still need: {tgt}. Could you tell me that value?",
            "reason": "consequence unidentifiable and the decision interval is indeterminate; missing element ranked by relevance",
            "relevance_rank": pri, "cost": cost, "could_change_decision": True}


def disambiguation(mapping, cost):
    cands = mapping.get("mapping_candidates") or []
    return {"type": "DISAMBIGUATION", "action": "ASK_MISSING_INFORMATION", "target": "answer-to-parameter mapping",
            "text": f"Does '{_value_text(mapping)}' refer to " + (" or ".join(sorted({f"{c.get('parameter_role')} {c.get('constraint_reference') or ''}".strip() for c in cands})[:3]) or "which quantity in the model") + "?",
            "reason": mapping.get("ambiguity_reason") or "answer cannot be placed in the model uniquely", "cost": cost,
            "could_change_decision": "needed to place the value in the model"}


def ask_now_or_wait(cons, mapping):
    """ASK now if the most relevant missing element is in the answered row (the user is talking about it);
    otherwise WAIT (DEFER) — the ongoing elicitation is expected to supply it."""
    _, pri = rank_missing(cons, mapping)
    return ("ASK_NOW", "missing element in the answered constraint row") if pri == 1 else ("WAIT", "missing element outside the answered row; expected from ongoing elicitation")
