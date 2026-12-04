"""B6-*-v2 policies (POLICY SIDE; reads no files). Identical to the frozen Task 4 B6 pipeline (semantic mapper,
consequence module, decision rules, priors) except that error evidence comes from evidence_rules_v2.
  B6-E-v2   CLARIFY_ANSWER iff DIRECT_CONTRADICTION; otherwise ACCEPT_PROVISIONAL (weak cues are logged, not acted on)
  B6-EC-v2  frozen B6 rule_EC with v2 levels (CONTRADICTION->STRONG, WEAK->WEAK, NONE->NONE)
  B6-H-v2   frozen B6 rule_H with v2 levels
The original B6-E / B6-EC / B6-H remain registered unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step5c_task4_evidence_consequence_clarification"))
sys.path.insert(0, str(HERE))
import b6_policy as B6  # noqa: E402  (frozen Task 4)
import consequence_module as CM  # noqa: E402
import evidence_rules_v2 as EV2  # noqa: E402
import information_acquisition as IA  # noqa: E402
import semantic_mapper as SM  # noqa: E402

VERSION = "b6v2_policies.1.0"


def _compat(ev2):
    items = [dict(i, indicates="POSSIBLE_INCORRECTNESS") for i in ev2["items"] if i["class"] in ("DIRECT_CONTRADICTION", "WEAK_CUE")]
    return {"items": items, "incorrectness_evidence": EV2.level_to_v1(ev2["level"])}


def decide_v2(r1_model, prefix, question, answer, semantic_record=None):
    m_ext, mp = SM.map_answer(r1_model, prefix, question, answer, semantic_record)
    ev2 = EV2.extract_v2(prefix, question, answer, r1_model, mp, m_ext)
    cons = CM.estimate(m_ext, mp.get("answer_slots") or [], prefix)
    ctx = {"has_numbers": bool(EV2.ML.extract_quantities(answer)), "no_structure": m_ext is None and not (r1_model and r1_model.get("variables"))}
    ev = _compat(ev2)
    if ev2["level"] == "CONTRADICTION":
        e = {"action": "CLARIFY_ANSWER", "reason": "direct contradiction (v2)", "question": IA.verification(ev, mp, B6.COST)}
    else:
        e = {"action": "ACCEPT_PROVISIONAL", "reason": f"no direct contradiction (v2 level {ev2['level']}, {ev2['assessment']})", "question": None}
    dec = {"B6-E-v2": e, "B6-EC-v2": B6.rule_EC(ev, cons, mp, ctx)[0], "B6-H-v2": B6.rule_H(ev, cons, mp, ctx)}
    return {"mapping": mp, "evidence_v2": ev2, "consequence": cons, "decisions": dec, "prior_status": B6.PRIOR_STATUS}
