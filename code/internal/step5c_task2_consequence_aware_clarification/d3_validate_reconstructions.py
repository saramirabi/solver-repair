#!/usr/bin/env python3
"""Compare the FROZEN reconstructions with Gold IR (evaluation only; runs after d2 froze the files).
Run: python3 -I -B d3_validate_reconstructions.py
"""

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(T1))
from d1_models import insert_answer, to_linear  # noqa: E402
from lib_c import NumericBackend, gold_context, load_jsonl  # noqa: E402

cov = json.loads((HERE / "model_reconstruction_coverage.json").read_text())
for tr, name in (("R1", "dialogue_only_reconstructed_models.jsonl"), ("R2", "task_informed_reconstructed_models.jsonl")):
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == cov[tr]["sha256"], f"{name} changed after freeze"
mp = json.loads((HERE / "reconstruction_case_mapping.json").read_text())["mapping"]
sel = {s["conversation_id"]: s for s in load_jsonl(T1 / "selected_conversations.jsonl")}
clean = {r["conversation_id"]: r for r in load_jsonl(T1 / "clean_control_conversations.jsonl")}
nb = NumericBackend()


def opt(lin):
    r = nb.minimize(lin.canonical_problem())
    return (r.status, -r.value if (r.value is not None and lin.sense == "maximize") else r.value)


def numbers(lin):
    vals = [v for v in lin.c] + [v for row in lin.A for v in row] + [v for v in lin.row_lb + lin.row_ub if v is not None]
    return collections.Counter(round(abs(float(v)), 6) for v in vals if v not in (0, 0.0, 1, 1.0, -1, -1.0))


res = {}
for tr, name in (("R1", "dialogue_only_reconstructed_models.jsonl"), ("R2", "task_informed_reconstructed_models.jsonl")):
    rows, per = load_jsonl(HERE / name), []
    for r in rows:
        cid = mp[r["case_id"]]
        ctx = gold_context(sel[cid]["gold_problem"])
        g = ctx["model"]
        gs, gv = opt(g)
        rec = {"conversation_id": cid, "track": tr}
        if r["model"] is None:
            rec.update(complete_with_clean_answer=False)
            per.append(rec)
            continue
        m_clean, ins = insert_answer(r["model"], clean[cid]["answer"])       # evaluation only: clean answer, gold world
        lin, why = to_linear(m_clean)
        rec.update(insertion=ins["status"], complete_with_clean_answer=lin is not None, incomplete_reason=why,
                   sense_correct=(m_clean["objective"].get("sense") == g.sense))
        if lin is not None:
            s, v = opt(lin)
            gn, rn = numbers(g), numbers(lin)
            inter = sum((gn & rn).values())
            rec.update(n_vars_correct=lin.n == g.n, n_constraints_reconstructed=len(lin.A), n_constraints_gold=len(g.A),
                       optimal_value_matches_gold=(s == gs == "OPTIMAL" and abs(v - gv) <= 1e-6 * max(1, abs(gv))),
                       status=s, number_precision=inter / max(1, sum(rn.values())), number_recall=inter / max(1, sum(gn.values())))
        per.append(rec)
    n = len(per)
    comp = [p for p in per if p.get("complete_with_clean_answer")]
    res[tr] = {"n": n, "complete_with_clean_answer": len(comp),
               "sense_correct": sum(1 for p in per if p.get("sense_correct")),
               "n_vars_correct_among_complete": sum(1 for p in comp if p.get("n_vars_correct")),
               "optimal_value_matches_gold_among_complete": sum(1 for p in comp if p.get("optimal_value_matches_gold")),
               "mean_number_precision_complete": round(sum(p["number_precision"] for p in comp) / len(comp), 3) if comp else None,
               "mean_number_recall_complete": round(sum(p["number_recall"] for p in comp) / len(comp), 3) if comp else None,
               "incomplete_reasons": dict(collections.Counter((p.get("incomplete_reason") or "")[:40] for p in per if not p.get("complete_with_clean_answer"))),
               "per_case": per}
(HERE / "model_reconstruction_validation.json").write_text(json.dumps({"about": "Gold IR used here for EVALUATION ONLY, after the reconstructions were frozen (hash-checked).", **res}, indent=1, default=str) + "\n")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_case"} for k, v in res.items()}, indent=0))
