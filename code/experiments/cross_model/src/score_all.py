#!/usr/bin/env python3
"""EVALUATION SIDE. Scores each (provider, model, prompt) output on all 300 problems, reported by stratum:
STRICT-NUMERIC (207), SENSE flips (28), STRICT-ALL (235, the Task 6 primary scope), MULTI-PARAMETER (65, exploratory).
Invalid or missing outputs count as ACCEPT and are reported. Run: python3 -I -B src/score_all.py"""
import glob, json, math
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
T = Path("internal/step5c_task6_independent_evaluation")
KEY = json.loads((HERE/"evaluation_only"/"case_key_all600.json").read_text())
LAB = {json.loads(x)["problem_id"]: json.loads(x) for x in open(T/"consequence_labels_300.jsonl")}
EA = {r["problem_id"]: r for r in json.load(open(HERE.parent/"claude_error_analysis"/"per_error_table.json"))}

def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(max(0, c-h), 3), round(min(1, c+h), 3)]

STRATA = {"STRICT_NUMERIC": lambda k: k["scope"] == "STRICT" and k["category"] != "OBJECTIVE_SENSE",
          "SENSE_FLIPS": lambda k: k["scope"] == "STRICT" and k["category"] == "OBJECTIVE_SENSE",
          "STRICT_ALL": lambda k: k["scope"] == "STRICT", "MULTI_PARAMETER_EXPLORATORY": lambda k: k["scope"] == "MULTI_PARAMETER"}

def score(path):
    recs = {}
    for x in open(path):
        r = json.loads(x)
        if r.get("error") is None: recs[r["case_id"]] = r
    ask, miss = {}, 0
    for cid, k in KEY.items():
        r = recs.get(cid); ok = bool(r and r.get("valid"))
        ask[(k["problem_id"], k["version"])] = ok and r["parsed"]["decision"] == "CLARIFY"
        miss += (not ok)
    out = {"file": Path(path).name, "conditions_with_valid_output": 600 - miss, "missing_or_invalid": miss, "strata": {}}
    for name, f in STRATA.items():
        probs = sorted({k["problem_id"] for k in KEY.values() if f(k)})
        req = [p for p in probs if LAB[p]["clarification_required"] == "REQUIRED"]
        nt = [p for p in probs if LAB[p]["clarification_required"] in ("REQUIRED", "NOT_REQUIRED")]
        tp = sum(ask[(p, "wrong")] for p in req); fc = sum(ask[(p, "clean")] for p in nt); asked = sum(ask[(p, "wrong")] for p in nt)
        D = sum(ask[(p, "wrong")]-ask[(p, "clean")] for p in req)/len(req) if req else None
        a = [ask[(p, "wrong")] for p in nt]; y = [LAB[p]["clarification_required"] == "REQUIRED" for p in nt]
        po = sum(i == j for i, j in zip(a, y))/len(a); pa = sum(a)/len(a); py = sum(y)/len(y); pe = pa*py+(1-pa)*(1-py)
        s = {"n_problems": len(probs), "n_required": len(req), "recall": [tp, len(req), wilson(tp, len(req))],
             "FCR": [fc, len(nt), wilson(fc, len(nt))], "precision": [tp, asked], "D": None if D is None else round(D, 4),
             "kappa_y": round((po-pe)/(1-pe), 4) if pe < 1 else None}
        if name == "STRICT_NUMERIC":
            con = [p for p in req if EA[p]["evidence_class"] == "DETECTABLE_BY_V2_CONTRADICTION"]; inv = [p for p in req if p not in con]
            s["caught_contradiction"] = [sum(ask[(p, "wrong")] for p in con), len(con)]
            s["caught_invisible"] = [sum(ask[(p, "wrong")] for p in inv), len(inv)]
            s["caught_by_wrong_value_roundness"] = {g: [sum(ask[(p, "wrong")] for p in req if EA[p]["wrong_round"] == g), sum(1 for p in req if EA[p]["wrong_round"] == g)] for g in ("ROUND", "NONROUND")}
        out["strata"][name] = s
    return out

if __name__ == "__main__":
    res = [score(p) for p in sorted(glob.glob(str(HERE/"outputs"/"*.jsonl")))]
    (HERE/"evaluation_only"/"scores_all600.json").write_text(json.dumps(res, indent=1))
    for r in res: print(json.dumps(r))
