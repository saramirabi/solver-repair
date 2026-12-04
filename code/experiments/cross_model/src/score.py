#!/usr/bin/env python3
"""EVALUATION SIDE. Joins frozen judge outputs with the frozen Task 6 labels and computes, per (provider, model, prompt):
Recall, FCR, precision, net discrimination D, solver-alignment kappa, invalid-output rate, and detection by visibility
(contradiction vs none) and by roundness of the injected value. Invalid or missing outputs count as ACCEPT and are reported.
Run after the outputs of a configuration are complete:  python3 -I -B src/score.py"""
import glob, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
T = Path("internal/step5c_task6_independent_evaluation")
KEY = json.loads((HERE / "evaluation_only" / "case_key.json").read_text())
LAB = {json.loads(x)["problem_id"]: json.loads(x) for x in open(T / "consequence_labels_300.jsonl")}
EA = {r["problem_id"]: r for r in json.load(open(HERE.parent / "claude_error_analysis" / "per_error_table.json"))}


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def score(path):
    recs = {}
    for x in open(path):
        r = json.loads(x)
        if r.get("error") is None:
            recs[r["case_id"]] = r                          # last successful record per case
    ask, invalid = {}, 0
    for cid, k in KEY.items():
        r = recs.get(cid)
        ok = bool(r and r.get("valid"))
        invalid += not ok
        ask[(k["problem_id"], k["version"])] = ok and r["parsed"]["decision"] == "CLARIFY"
    probs = sorted({k["problem_id"] for k in KEY.values()})
    req = [p for p in probs if LAB[p]["clarification_required"] == "REQUIRED"]
    nontie = [p for p in probs if LAB[p]["clarification_required"] in ("REQUIRED", "NOT_REQUIRED")]
    tp = sum(ask[(p, "wrong")] for p in req)
    fc = sum(ask[(p, "clean")] for p in nontie)
    asked_nontie = sum(ask[(p, "wrong")] for p in nontie)
    D = sum(ask[(p, "wrong")] - ask[(p, "clean")] for p in req) / len(req)
    a = [ask[(p, "wrong")] for p in nontie]; y = [LAB[p]["clarification_required"] == "REQUIRED" for p in nontie]
    po = sum(i == j for i, j in zip(a, y)) / len(a); pa = sum(a) / len(a); py = sum(y) / len(y); pe = pa * py + (1 - pa) * (1 - py)
    con = [p for p in req if EA[p]["evidence_class"] == "DETECTABLE_BY_V2_CONTRADICTION"]
    inv = [p for p in req if p not in con]
    rnd = {g: [p for p in req if EA[p]["wrong_round"] == g] for g in ("ROUND", "NONROUND")}
    return {"file": Path(path).name, "cases_with_output": len(recs), "invalid_or_missing": invalid,
            "n_problems": len(probs), "n_required": len(req), "n_nontie": len(nontie),
            "recall": [tp, len(req), wilson(tp, len(req))], "FCR": [fc, len(nontie), wilson(fc, len(nontie))],
            "precision": [tp, asked_nontie] if asked_nontie else None, "D": round(D, 4),
            "kappa_y": round((po - pe) / (1 - pe), 4) if pe < 1 else None, "agreement_y": round(po, 4),
            "caught_contradiction": [sum(ask[(p, "wrong")] for p in con), len(con)],
            "caught_invisible": [sum(ask[(p, "wrong")] for p in inv), len(inv)],
            "caught_by_wrong_value_roundness": {g: [sum(ask[(p, "wrong")] for p in ps), len(ps)] for g, ps in rnd.items()}}


if __name__ == "__main__":
    res = [score(p) for p in sorted(glob.glob(str(HERE / "outputs" / "*.jsonl")))]
    (HERE / "evaluation_only" / "scores.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(json.dumps(r))
