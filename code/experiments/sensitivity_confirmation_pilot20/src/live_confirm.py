"""LIVE SIDE — targeted confirmation questions and model repair.

Questions are neutral templates that quote the user's own stated value and wording. They never suggest another value.
"""

from __future__ import annotations

import re

from live_model import Built, solve, with_value

TEMPLATE = 'Earlier you said: "{span}". Could you confirm that this value ({value}{unit}) is correct?'


def fmt(v):
    return f"{v:g}"


def question_for(b: Built, pid: str) -> dict:
    p = next(q for q in b.params if q.pid == pid)
    unit = f" {p.unit}" if p.unit else ""
    span = re.sub(r"\s+", " ", p.span or "").strip()
    return {"pid": pid, "kind": p.kind, "msg": p.msg, "stated_value": p.value, "unit": p.unit,
            "question": TEMPLATE.format(span=span, value=fmt(p.value), unit=unit)}


def select(ranking, k):
    return [r["pid"] for r in ranking[:k]]


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_reply(reply: str, question: dict):
    """Live parser of a user reply. Returns ('CONFIRMED', None) or ('CORRECTED', value) or ('UNPARSED', None)."""
    t = reply.strip().lower()
    nums = [float(x.replace(",", "")) for x in NUM.findall(reply)]
    if t.startswith("yes") and (not nums or all(abs(n - question["stated_value"]) < 1e-12 for n in nums)):
        return "CONFIRMED", None
    if nums:
        val = nums[0]
        if question["kind"] == "ratio_fraction" and "%" in reply and val > 1:
            val = val / 100.0
        return "CORRECTED", val
    return "UNPARSED", None


def repair(b: Built, questions, replies):
    """Apply replies to the model, re-solve, and return (repaired model, trace)."""
    nb, trace = b, []
    for q, rep in zip(questions, replies):
        kind, val = parse_reply(rep, q)
        if kind == "CORRECTED":
            nb = with_value(nb, q["pid"], val)
        trace.append({"pid": q["pid"], "reply": rep, "parsed": kind, "new_value": val})
    s = solve(nb)
    return nb, trace, s
