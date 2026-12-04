"""Evidence rules v2 — conservative, contradiction-grounded error evidence (POLICY SIDE; reads no files).

Classes are kept separate and never merged:
  DIRECT_CONTRADICTION  the answer conflicts with an explicitly established, user-stated value of the SAME parameter or
                        with an established mathematical relationship
  WEAK_CUE              linguistic uncertainty attached to a number (approximation / hesitation)
  AMBIGUITY             the answer has no unique parameter interpretation (from the mapper)
  MISSING_INFORMATION   the dialogue cannot verify or evaluate the answer
  LEGITIMATE_UPDATE     the user explicitly signals a change of a value (recorded, NOT error evidence)
Mathematical sensitivity / consequence is NEVER evidence. Rule changes vs v1 are justified in evidence_rule_changes.md.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step5c_task3_partial_model_clarification"))
from pm5 import ML, slot_values, subsystem_status, to_linear  # noqa: E402  (frozen Task 3 tooling, read-only)

VERSION = "evidence_rules_v2.0"
UPDATE = re.compile(r"\b(actually|i mean|correction|sorry|let me correct|to correct|update|updated|changed|instead|now it'?s|scratch that)\b", re.I)
HEDGE_NUM = re.compile(r"\b(about|around|roughly|approximately|maybe|perhaps|probably|let's say|i think|i guess|something like)\b[^.?!\d]{0,15}\$?\d", re.I)
OR_SO = re.compile(r"\d[\d,.]*\s*(?:\w+\s){0,2}or so\b", re.I)
INEQ = re.compile(r"\b(at most|at least|maximum|minimum|max|min|up to|no more than|no less than|not more than|not exceed|limit|limited|cap|can't exceed|cannot exceed)\b", re.I)
SUM_EQ = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:[a-z]+,?\s){0,3}(?:and|plus|\+)\s*(\d[\d,]*(?:\.\d+)?)\s*(?:[a-z]+,?\s){0,3}"
                    r"(?:for a total of|making a total of|making|totaling|totalling|which (?:makes|is|comes to)|that'?s|=)\s*(\d[\d,]*(?:\.\d+)?)", re.I)


def _item(cls, sub, span, target, expl):
    return {"class": cls, "subtype": sub, "span": span, "target_parameter": target, "explanation": expl,
            "indicates": {"DIRECT_CONTRADICTION": "POSSIBLE_INCORRECTNESS", "WEAK_CUE": "POSSIBLE_INCORRECTNESS_WEAK", "AMBIGUITY": "AMBIGUITY",
                          "MISSING_INFORMATION": "MISSING_INFORMATION", "LEGITIMATE_UPDATE": "UPDATE"}[cls]}


def _label(s):
    return f"{s.get('element')}[{s.get('constraint_id') or 'obj'}:{s.get('var') or '-'}]"


def _norm(t):
    return re.sub(r"\s+", " ", (t or "").strip())


def _same_value(a, b):
    """Equal up to rounding or percent<->fraction representation (unit normalisation, not tolerance tuning)."""
    a, b = float(a), float(b)
    return any(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for x, y in ((a, b), (a * 100, b), (a, b * 100)))


def _sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]


def extract_v2(prefix, question, answer, r1, mapping, m_ext):
    items = []
    user_text = _norm(" ".join(t["user"] for t in prefix))
    target = _label(mapping["answer_slots"][0]) if mapping.get("answer_slots") else "UNMAPPED"
    updating = bool(UPDATE.search(answer))
    if updating:
        items.append(_item("LEGITIMATE_UPDATE", "explicit_update_marker", UPDATE.search(answer).group(0), target,
                           "the user signals a deliberate change; a differing earlier value is not treated as a contradiction"))
    # C1 same-parameter contradiction with a USER-stated earlier value (sense handled by C4)
    if m_ext is not None and r1 and r1.get("variables"):
        for s in mapping.get("answer_slots") or []:
            if s.get("element") == "objective_sense":
                continue
            try:
                before = slot_values(r1, [s])[0]
            except Exception:  # noqa: BLE001
                before = None
            after = slot_values(m_ext, [s])[0]
            if before is None or after is None or _same_value(before, after):
                continue
            span = _earlier_span(r1, s)
            if not span or _norm(span) not in user_text:
                continue                                    # earlier value not stated by the user (agent paraphrase / reconstruction only)
            if updating:
                continue
            items.append(_item("DIRECT_CONTRADICTION", "C1_same_parameter_prior_value", f"earlier (user): '{span}' | answer: {after}", _label(s),
                               "the same parameter was explicitly stated by the user with a different value"))
    # C2a explicit sum equation inside one sentence without inequality wording
    for sent in _sentences(answer):
        m = SUM_EQ.search(sent)
        if m and not INEQ.search(sent):
            a, b, t = (float(x.replace(",", "")) for x in m.groups())
            if abs(a + b - t) > 1e-9 * max(1.0, abs(t)):
                items.append(_item("DIRECT_CONTRADICTION", "C2_explicit_sum_mismatch", m.group(0), target, "the stated parts do not add up to the stated total"))
    # C2b established constraints infeasible only with the answer
    if m_ext is not None:
        rows = {s.get("constraint_id") for s in mapping.get("answer_slots") or [] if s.get("constraint_id")}
        if rows:
            w, _ = subsystem_status(m_ext)
            wo, _ = subsystem_status(m_ext, drop_ids=rows)
            if w == "INFEASIBLE" and wo in ("OPTIMAL", "NO_KNOWN_ROWS"):
                items.append(_item("DIRECT_CONTRADICTION", "C2_infeasible_with_established_rows", "; ".join(mapping.get("source_spans") or [answer])[:300],
                                   target, "constraints already established become infeasible only when the answer is added"))
    # C3 invalid type / unit
    for q in ML.extract_quantities(answer):
        if q.value < 0:
            items.append(_item("DIRECT_CONTRADICTION", "C3_negative_quantity", q.raw, target, "negative value for a non-negative quantity"))
        if q.percent and q.value > 100:
            items.append(_item("DIRECT_CONTRADICTION", "C3_percent_over_100", q.raw, target, "percentage above 100"))
    # C4 goal reversal against a USER-stated goal
    s_ans = ML.stated_sense(answer)
    if s_ans in ("minimize", "maximize") and not updating:
        for t in prefix:
            p = ML.stated_sense(t["user"])
            if p in ("minimize", "maximize") and p != s_ans:
                items.append(_item("DIRECT_CONTRADICTION", "C4_goal_reversal_vs_user", f"earlier (user): '{t['user'][:120]}' | answer: '{answer[:120]}'",
                                   "objective_sense", f"the user earlier stated {p}; the answer states {s_ans}"))
                break
    # W1 uncertainty attached to a number
    m = HEDGE_NUM.search(answer) or OR_SO.search(answer)
    if m:
        items.append(_item("WEAK_CUE", "W1_number_hedge", m.group(0), target, "approximation / hesitation attached to a stated number"))
    # A / M
    if mapping["mapping_status"] in ("AMBIGUOUS", "PARTIALLY_MAPPED", "UNMAPPABLE") and ML.extract_quantities(answer):
        items.append(_item("AMBIGUITY", "A1_mapping_" + mapping["mapping_status"].lower(), answer[:300], target, mapping.get("ambiguity_reason") or "no unique interpretation"))
    if m_ext is None or to_linear(m_ext)[0] is None:
        items.append(_item("MISSING_INFORMATION", "M1_model_incomplete", question[:300], target,
                           "cannot verify or evaluate: " + ("no model with the answer" if m_ext is None else str(to_linear(m_ext)[1]))))
    classes = {i["class"] for i in items}
    level = "CONTRADICTION" if "DIRECT_CONTRADICTION" in classes else ("WEAK" if "WEAK_CUE" in classes else "NONE")
    assess = "INSUFFICIENT_TO_ASSESS" if (level == "NONE" and mapping["mapping_status"] not in ("MAPPED",)) else "ASSESSED"
    return {"version": VERSION, "items": items, "level": level, "assessment": assess, "ambiguity": "AMBIGUITY" in classes,
            "missing_information": "MISSING_INFORMATION" in classes, "legitimate_update": "LEGITIMATE_UPDATE" in classes,
            "classes": sorted(classes) or ["NONE"]}


def _earlier_span(r1, slot):
    """Verbatim span the reconstruction recorded for this parameter before the answer."""
    import json as _j
    from pm5 import slot_ref
    m = _j.loads(_j.dumps(r1))
    r = slot_ref(m, slot)
    return (r[0].get("span") if r else None)


def level_to_v1(level):
    """Map v2 levels onto the B6 decision-rule evidence levels (prior table unchanged)."""
    return {"CONTRADICTION": "STRONG", "WEAK": "WEAK", "NONE": "NONE"}[level]
