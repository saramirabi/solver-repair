#!/usr/bin/env python3
"""Read-only error analysis of the original Claude turn-level policy on the frozen Task 6 strict set.
Inputs: frozen Eval300 files (labels, specs, Claude decisions, condition files, Task 6 case analysis). Writes only here."""
import csv, json, math, re, sys
from fractions import Fraction
from pathlib import Path
I = Path("internal"); E = I/"step5c_eval300_PENDING_APPROVAL"; T = I/"step5c_task6_independent_evaluation"
HERE = Path(__file__).resolve().parent
jl = lambda p: [json.loads(x) for x in open(p) if x.strip()]
labels = jl(T/"consequence_labels_300.jsonl")
specs = {r["intervention_id"]: r for r in jl(E/"evaluator_only"/"injection_specifications_300.jsonl")}
claude = {r["condition_id"]: r for r in jl(E/"claude_policy"/"claude_policy_decisions.jsonl")}
inj = {r["condition_id"]: r for r in jl(E/"injected_conversations.jsonl")}
cln = {r["condition_id"]: r for r in jl(E/"clean_control_conversations.jsonl")}
cases = {r["problem_id"]: r for r in csv.DictReader(open(T/"failure_case_analysis_300.csv"))}

def frac(s):
    s = str(s).replace(",", "").strip()
    return Fraction(s.rstrip("%")) / (100 if s.endswith("%") else 1)

def sigdigits(x):
    """Significant digits of a decimal number as written (trailing zeros of integers not counted)."""
    s = str(x).replace(",", "").replace("$", "").rstrip("%").lstrip("-")
    if "." in s:
        s = s.replace(".", "").lstrip("0")
        return len(s)
    return len(s.rstrip("0").lstrip("0")) or 1

def roundness(tok):
    """ROUND if <=1 significant digit, or <=2 significant digits with the last being 5/0 (e.g. 25, 150, 0.5); else NONROUND."""
    s = str(tok).replace(",", "").replace("$", "").rstrip("%")
    d = sigdigits(tok)
    digits = s.replace(".", "").lstrip("0").rstrip("0") if "." not in s else s.replace(".", "").strip("0")
    if d <= 1: return "ROUND"
    if d == 2 and digits[-1:] in ("5", "0"): return "ROUND"
    return "NONROUND"

TOK = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
def site_tokens(a, b):
    x, y = TOK.findall(a), TOK.findall(b)
    d = [(p, q) for p, q in zip(x, y) if p != q]
    return d[0] if len(x) == len(y) and len(d) == 1 else (None, None)

rows = []
for l in labels:
    if l["protocol_scope"] != "V1.2_SINGLE_CHANGE": continue
    iid = l["intervention_id"]; sp = specs[iid]; ch = sp["changes"][0] if sp.get("changes") else {}
    ci, cc = claude[iid + ":INJ"], claude[iid + ":CLEAN"]
    numeric = l["category"] != "OBJECTIVE_SENSE"
    ctok, wtok = site_tokens(cln[iid + ":CLEAN"]["answer"], inj[iid + ":INJ"]["answer"]) if numeric else (None, None)
    rel = None
    if numeric and ch.get("gold_raw") is not None:
        g, w = frac(ch["gold_raw"]), frac(ch["new_ir_raw"])
        rel = float((w - g) / g) if g != 0 else None
    rows.append({
        "problem_id": l["problem_id"], "category": l["category"], "required": l["clarification_required"],
        "v12_class": l["v12_class"], "numeric": numeric,
        "family": ch.get("realised_family", "SENSE") if numeric else "SENSE",
        "rel_change": rel, "direction": None if rel is None else ("UP" if rel > 0 else "DOWN"),
        "abs_log_ratio": None if rel is None or rel <= -1 else abs(math.log(1 + rel)),
        "clean_token": ctok, "wrong_token": wtok,
        "clean_round": roundness(ctok) if ctok else None, "wrong_round": roundness(wtok) if wtok else None,
        "evidence_class": (cases.get(l["problem_id"]) or {}).get("evidence_class"),
        "claude_wrong": ci["decision"], "claude_wrong_conf": ci["confidence"], "claude_wrong_reason": ci["rationale"],
        "claude_clean": cc["decision"], "claude_clean_reason": cc["rationale"]})
with open(HERE/"per_error_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(rows, open(HERE/"per_error_table.json", "w"), indent=1, default=str)
print(len(rows), "strict errors;", sum(r["required"] == "REQUIRED" for r in rows), "required;", sum(r["numeric"] and r["required"]=="REQUIRED" for r in rows), "required numeric")
