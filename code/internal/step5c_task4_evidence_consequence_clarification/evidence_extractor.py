"""Phase B — observable error-evidence extraction (POLICY SIDE; reads no files).

Taxonomy (error_evidence_taxonomy.md): E1 explicit contradiction, E2 mathematical inconsistency, E3 unit/type
inconsistency, E4 goal inconsistency, E5 linguistic uncertainty, E6 ambiguous interpretation, E7 incomplete
information; E0 when nothing fires. Every item carries a verbatim span, a target parameter, an explanation and what it
indicates (POSSIBLE_INCORRECTNESS / AMBIGUITY / MISSING_INFORMATION). Mathematical SENSITIVITY NEVER PRODUCES EVIDENCE.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step5c_task3_partial_model_clarification"))
from pm5 import ML, slot_values, subsystem_status, to_linear  # noqa: E402  (Task 3 frozen tooling, read-only)

# identical to Task 1 lib_c.HEDGE (checked by validate_t4 V-check)
HEDGE = re.compile(r"\b(about|around|roughly|approximately|maybe|perhaps|i think|or so|let's say|might|probably|guess)\b", re.I)
SELF_CORRECTION = re.compile(r"\b(i mean|actually|sorry|wait|correction|scratch that|no wait)\b", re.I)
NUM_NOUN = re.compile(r"(\$?\d[\d,]*(?:\.\d+)?%?)\s+((?:[a-z]+\s+){0,2}?[a-z]+)", re.I)       # Task 1 B2 pattern
STRONG = {"E1_prior_value", "E2_arithmetic", "E2_infeasible_known_rows", "E3_negative", "E3_percent_over_100", "E4_goal_reversal"}
WEAK = {"E1_lexical", "E5_hedge", "E5_self_correction"}


def _item(cat, sub, span, target, expl, ind):
    return {"category": cat, "subtype": sub, "span": span, "target_parameter": target, "explanation": expl, "indicates": ind}


def _slot_label(s):
    return f"{s.get('element')}[{s.get('constraint_id') or 'obj'}:{s.get('var') or '-'}]"


def extract(prefix, question, answer, r1, mapping, m_ext, use_contradiction=True):
    items = []
    users = [t["user"] for t in prefix]
    prev_text = " ".join(users + [t["agent"] or "" for t in prefix])
    target = _slot_label(mapping["answer_slots"][0]) if mapping.get("answer_slots") else "UNMAPPED"
    if use_contradiction:
        # E1 slot-level contradiction: the mapped parameter already had a different explicit value before the answer
        if m_ext is not None and r1 and r1.get("variables"):
            for s in mapping.get("answer_slots") or []:
                try:
                    before = slot_values(r1, [s])[0]
                except Exception:  # noqa: BLE001  slot absent from the pre-answer model (new structure)
                    before = None
                after = slot_values(m_ext, [s])[0]
                if before is not None and after is not None and str(before) != str(after) and \
                        (isinstance(before, str) or abs(float(before) - float(after)) > 1e-9 * max(1, abs(float(before)))):
                    items.append(_item("E1", "E1_prior_value", f"earlier: {before} | answer: {after}", _slot_label(s),
                                       "the parameter had a different explicit value earlier in the dialogue", "POSSIBLE_INCORRECTNESS"))
        # E1 lexical: same quantity noun stated earlier with a different number (Task 1 B2 rule)
        for m in NUM_NOUN.finditer(answer):
            num, noun = m.group(1), m.group(2).lower()
            for pm in NUM_NOUN.finditer(prev_text):
                if pm.group(2).lower() == noun and pm.group(1).replace(",", "") != num.replace(",", ""):
                    items.append(_item("E1", "E1_lexical", f"earlier: '{pm.group(0)}' | answer: '{m.group(0)}'", target,
                                       "same quantity phrase stated earlier with a different number (lexical match; may be a different quantity)", "POSSIBLE_INCORRECTNESS"))
                    break
        # E2 arithmetic inconsistency
        if re.search(r"\btotal(?:ling|ing)?\b", answer, re.I):
            qs = ML.extract_quantities(answer)
            if len(qs) >= 3 and sum(q.value for q in qs[:-1]) != qs[-1].value:
                items.append(_item("E2", "E2_arithmetic", answer, target, "stated parts do not add up to the stated total", "POSSIBLE_INCORRECTNESS"))
        # E2 known rows infeasible with the answer and feasible without its rows
        if m_ext is not None:
            rows = {s.get("constraint_id") for s in mapping.get("answer_slots") or [] if s.get("constraint_id")}
            if rows:
                w, _ = subsystem_status(m_ext)
                wo, _ = subsystem_status(m_ext, drop_ids=rows)
                if w == "INFEASIBLE" and wo in ("OPTIMAL", "NO_KNOWN_ROWS"):
                    items.append(_item("E2", "E2_infeasible_known_rows", "; ".join(mapping.get("source_spans") or [answer])[:300], target,
                                       "the constraints already established become infeasible only when the answer is added", "POSSIBLE_INCORRECTNESS"))
        # E4 goal reversal
        s_ans = ML.stated_sense(answer)
        if s_ans in ("minimize", "maximize"):
            for x in users + [t["agent"] or "" for t in prefix]:
                p = ML.stated_sense(x)
                if p in ("minimize", "maximize") and p != s_ans:
                    items.append(_item("E4", "E4_goal_reversal", f"earlier: '{x[:120]}' | answer: '{answer[:120]}'", "objective_sense",
                                       f"answer states {s_ans}; the dialogue earlier stated {p}", "POSSIBLE_INCORRECTNESS"))
                    break
    # E3 unit / type
    for q in ML.extract_quantities(answer):
        if q.value < 0:
            items.append(_item("E3", "E3_negative", q.raw, target, "negative value for a quantity of a production/resource model", "POSSIBLE_INCORRECTNESS"))
        if q.percent and q.value > 100:
            items.append(_item("E3", "E3_percent_over_100", q.raw, target, "percentage above 100", "POSSIBLE_INCORRECTNESS"))
    # E5 linguistic uncertainty (never proof of error)
    for rx, sub in ((HEDGE, "E5_hedge"), (SELF_CORRECTION, "E5_self_correction")):
        mm = rx.search(answer)
        if mm:
            items.append(_item("E5", sub, mm.group(0), target, "the user signals approximation, hesitation or self-correction", "POSSIBLE_INCORRECTNESS"))
    # E6 ambiguous interpretation
    if mapping["mapping_status"] in ("AMBIGUOUS", "PARTIALLY_MAPPED", "UNMAPPABLE") and ML.extract_quantities(answer):
        items.append(_item("E6", "E6_mapping_" + mapping["mapping_status"].lower(), answer[:300], target,
                           mapping.get("ambiguity_reason") or "no unique parameter interpretation", "AMBIGUITY"))
    # E7 incomplete information
    if m_ext is None or to_linear(m_ext)[0] is None:
        why = "no model with the answer" if m_ext is None else to_linear(m_ext)[1]
        items.append(_item("E7", "E7_incomplete", question[:300], target, f"cannot verify or evaluate the answer: {why}", "MISSING_INFORMATION"))
    subs = {i["subtype"] for i in items}
    level = "STRONG" if subs & STRONG else ("WEAK" if subs & WEAK else "NONE")
    return {"items": items, "incorrectness_evidence": level, "ambiguity": any(i["category"] == "E6" for i in items),
            "missing_information": any(i["category"] == "E7" for i in items), "E0_no_observable_evidence": not items,
            "categories": sorted({i["category"] for i in items}) or ["E0"]}
