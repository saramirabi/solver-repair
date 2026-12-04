"""Exclusion-adjusted DESCRIPTIVE estimate: net discrimination of the strict pairs re-weighted to the family mix of all 214 problems (direct standardisation by error family).
Assumes that, within a family, excluded problems behave like included ones (untestable; excluded outcomes are not missing at random by family, which is what this adjusts for, and may differ within family).
Bootstrap: pairs resampled within family (10,000). Families with no strict pair make the estimate undefined."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import rv8_lib as V
sys.path.insert(0, str(V.L.CG / "src")); import clean_pipeline as P, clean_pair_stats as CP   # noqa: E402
import csv
C = V.C; S2 = V.L.CG / "results" / "study2"; OUT = Path(__file__).resolve().parent / "results"; low = {"GPT": "gpt", "Gemini": "gemini", "Claude": "claude"}; prov = {"GPT": "openai", "Gemini": "gemini", "Claude": "anthropic"}
W = {f: sum(C.KEY[c]["family"] == f for c in C.IDS) / len(C.IDS) for f in C.FAM}; rng = np.random.default_rng(V.SEED); R = {"weights": W}
def std(rows, e, c):
    by = {f: np.array([r[e] - r[c] for r in rows if r["family"] == f], float) for f in C.FAM}
    if any(len(v) == 0 for v in by.values()): return None
    est = sum(W[f] * by[f].mean() for f in C.FAM); b = [sum(W[f] * by[f][rng.integers(0, len(by[f]), len(by[f]))].mean() for f in C.FAM) for _ in range(10000)]
    raw = float(np.mean([r[e] - r[c] for r in rows])); return dict(n=len(rows), raw=raw, standardised=float(est), ci=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], per_family={f: [int(len(by[f])), float(by[f].mean())] for f in C.FAM})
L = ["# Family-standardised net discrimination (descriptive, post hoc)", "", "Strict pairs re-weighted to the error-family mix of all 214 problems (" + ", ".join(f"{f} {100*w:.0f}%" for f, w in W.items()) + "). The strict samples contain few swaps, the family that is hardest to detect, so raw estimates overstate discrimination over the whole benchmark if excluded swaps behave like included ones.", "",
     "| Model | Measure | n | Raw net (points) | Standardised net [95% CI] |", "|---|---|---|---|---|"]
for m in V.MODELS:
    P.configure(prov[m]); brows, _ = CP.load_pairs(prov[m]); b = [r for r in brows if r["status"] == "VALID_PAIR"]
    pr = [r for r in csv.DictReader(open(S2 / f"{low[m]}_promptb_clean" / "prompt_b_decisions.csv"))] if (S2 / f"{low[m]}_promptb_clean" / "prompt_b_decisions.csv").exists() else []
    R[m] = dict(baseline_agent=std(b, "e", "c"))
    if pr:
        k = pr[0].keys(); st = [r for r in pr if r.get("status", r.get("validation_status")) == "VALID_PAIR"]
        for r in st: r["pe"] = int(r["erroneous_decision"] == "CLARIFY"); r["pc"] = int(r["clean_decision"] == "CLARIFY")
        R[m]["prompt_b"] = std(st, "pe", "pc")
    for key, lab in (("baseline_agent", "baseline agent (keyword)"), ("prompt_b", "Prompt B decision")):
        s = R[m].get(key); L.append(f"| {m} | {lab} | " + ("n/a | n/a | undefined (a family has no strict pair) |" if not s else f"{s['n']} | {100*s['raw']:+.1f} | {100*s['standardised']:+.1f} [{100*s['ci'][0]:+.1f}, {100*s['ci'][1]:+.1f}] |"))
(OUT / "family_standardised.json").write_text(json.dumps(R, indent=1)); (OUT / "family_standardised.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
