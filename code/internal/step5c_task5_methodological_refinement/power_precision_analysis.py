#!/usr/bin/env python3
"""Section 9 — precision / power analysis for n = 300 problems using PILOT (development, exploratory) paired effects.
Pilot effects are optimistic-biased (development data); the analysis is reported as a range, not a promise.
Run: python3 -I -B power_precision_analysis.py
"""

import json
import math
import random
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluator as EV  # noqa: E402

N_PROBLEMS = 300
Z, ZB = 1.959964, 0.841621


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def main():
    cfg = yaml.safe_load((HERE / "evaluation_config.yaml").read_text())
    rows = EV.build(HERE / "harness_runs/dev100", cfg, "dev100")
    S = [r for r in rows if r["category"] != "MULTI_PARAMETER"]
    contrasts = [("B6-E-v2", "B2"), ("B6-E", "B2"), ("B6-H", "B2"), ("B6-H-v2", "B2"), ("CLAUDE", "B2"), ("B6-EC-v2", "B6-E-v2")]
    req_share = sum(r["target"] == "REQUIRED" for r in S) / sum(r["condition"] == "INJECTED" for r in S)
    N = round(N_PROBLEMS * req_share)
    out = {"n_planned_problems": N_PROBLEMS, "expected_problems_entering_primary": N, "primary_outcome": "paired net discrimination (amendment A1)", "pilot": "90 strict development problems (exploratory; v2 rules designed after Task 4 failure analysis -> pilot v2 effect is optimistic)",
           "contrasts": {}}
    rng = random.Random(2027)
    for a, b in contrasts:
        sa, sb = EV.discrimination_scores(S, a), EV.discrimination_scores(S, b)
        d = [sa[p] - sb[p] for p in sorted(set(sa) & set(sb))]
        m = sum(d) / len(d)
        sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
        hw = Z * sd / math.sqrt(N)
        mde = (Z + ZB) * sd / math.sqrt(N)
        power = {f"delta={dl}": round(phi(dl * math.sqrt(N) / sd - Z), 3) if sd > 0 else None for dl in (0.025, 0.05, 0.10, 0.15, 0.20)}
        sims = []
        for _ in range(2000):
            s = [rng.choice(d) for _ in range(N)]
            ms = sum(s) / N
            ss = (sum((x - ms) ** 2 for x in s) / (N - 1)) ** 0.5
            sims.append(ms - Z * ss / math.sqrt(N) > 0)
        out["contrasts"][f"{a} vs {b}"] = {"pilot_n": len(d), "pilot_mean_difference": round(m, 4), "pilot_sd": round(sd, 4),
                                          "expected_ci95_halfwidth_n300": round(hw, 4), "minimum_detectable_effect_80pct_power": round(mde, 4),
                                          "power_normal_approx": power, "assurance_if_pilot_effect_true": round(sum(sims) / len(sims), 3)}
    n_req = N
    out["proportion_precision"] = {"expected_required_errors": n_req, "recall_ci95_halfwidth_at_p0.5": round(Z * math.sqrt(0.25 / n_req), 4),
                                   "clean_fcr_ci95_halfwidth_at_p0.2": round(Z * math.sqrt(0.16 / N_PROBLEMS), 4),
                                   "note": "binomial approximation; cluster bootstrap will be close because each problem contributes one condition per arm"}
    (HERE / "power_precision_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
