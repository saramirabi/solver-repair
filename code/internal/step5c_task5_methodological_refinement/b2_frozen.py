"""B2 rule-based baseline — VERBATIM copy of Task 1 `s5_policies.b2` (plus its NUM_NOUN pattern and lib_c.HEDGE),
isolated so that the evaluation runner never imports the Task 1 module (which also contains Gold-IR helpers).
Text identity with the Task 1 source is checked by validate_task5.py. POLICY SIDE; reads no files."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "step5c_task2_consequence_aware_clarification"))
from d1_models import ML  # noqa: E402  (quantity extractor / sense detector only)

HEDGE = re.compile(r"\b(about|around|roughly|approximately|maybe|perhaps|i think|or so|let's say|might|probably|guess)\b", re.I)
NUM_NOUN = re.compile(r"(\$?\d[\d,]*(?:\.\d+)?%?)\s+((?:[a-z]+\s+){0,2}?[a-z]+)", re.I)


def b2(prefix, question, answer):
    signals = []
    users = [t["user"] for t in prefix]
    text_prev = " ".join(users + [t["agent"] or "" for t in prefix])
    if HEDGE.search(answer):
        signals.append("hedge")
    if re.search(r"\btotal(?:ling|ing)?\b", answer, re.I):
        qs = [q.value for q in ML.extract_quantities(answer)]
        if len(qs) >= 3 and sum(qs[:-1]) != qs[-1]:
            signals.append("arithmetic_inconsistency")
    # conflict with an earlier statement of the same quantity phrase (dialogue facts only)
    for m in NUM_NOUN.finditer(answer):
        num, noun = m.group(1), m.group(2).lower()
        for pm in NUM_NOUN.finditer(text_prev):
            if pm.group(2).lower() == noun and pm.group(1).replace(",", "") != num.replace(",", ""):
                signals.append(f"conflict:{noun}")
                break
    s_ans = ML.stated_sense(answer)
    if s_ans in ("minimize", "maximize"):
        prev = [ML.stated_sense(x) for x in users + [t["agent"] or "" for t in prefix]]
        if any(p in ("minimize", "maximize") and p != s_ans for p in prev):
            signals.append("goal_reversal_vs_earlier")
    vals = [abs(float(q.value)) for q in ML.extract_quantities(text_prev)]
    for q in ML.extract_quantities(answer):
        if q.value < 0:
            signals.append("negative_value")
        if q.percent and q.value > 100:
            signals.append("percent_over_100")
        if vals and abs(float(q.value)) > 1000 * max(vals):
            signals.append("magnitude_outlier")
    return ("CLARIFY" if signals else "ACCEPT"), sorted(set(signals))
