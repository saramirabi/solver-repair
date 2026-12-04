#!/usr/bin/env python3
"""Step 5B Task 2C-2 — prespecified, deterministic selection of mapping controls.

Rule (fixed before any control was adjudicated):
  Pool   = Task 2C-1 turns with preliminary_category == CANDIDATE_MODEL_ANSWER, no injection tag, and
           correctness_annotation_status != UNCERTAIN_VALIDATOR_ONLY_INCORRECT (those two are focus cases).
  Order  = pilot problem order [5, 33, 72, 282, 313, 377, 391, 616, 654, 43, 462, 251, 674], then turn order.
  Strata = one per parameter type plus repeated-occurrence and unit-normalisation strata (below).
           For each stratum, take the first PER_STRATUM pool turns satisfying it (a turn may serve several strata).
  Signals are purely mechanical (matcher hits / regex); they decide eligibility for a stratum only, never correctness.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapping_lib import (DEFAULT_PATHS, PILOT, extract_quantities, load_turns, match_quantity,  # noqa: E402
                         problem_context, stated_sense)

PER_STRATUM = 2
XY_RE = re.compile(r"(cannot exceed|can't exceed|can not exceed|can't be larger than|cannot be larger than|"
                   r"can't invest more in|no more than .* than|not more than .* than|at least as many|at least as much)", re.I)
DOMAIN_RE = re.compile(r"\b(whole (numbers?|units?)|integers?|fractions? of|partial|can'?t (make|sell|hire) (half|part))\b", re.I)

STRATA = [
    ("objective_coefficient", lambda s: "objective_coefficient" in s["kinds"]),
    ("objective_sense", lambda s: s["sense"] is not None),
    ("constraint_coefficient", lambda s: "constraint_coefficient" in s["kinds"]),
    ("constraint_rhs", lambda s: bool({"constraint_rhs", "sum_rhs"} & s["kinds"])),
    ("variable_bound", lambda s: bool({"variable_lower_bound", "variable_upper_bound"} & s["kinds"])),
    ("ratio_limit", lambda s: "ratio_limit" in s["kinds"]),
    ("xby_multiplier", lambda s: "xby_multiplier" in s["kinds"]),
    ("xy_relation", lambda s: s["xy"]),
    ("variable_domain", lambda s: s["domain"]),
    ("repeated_occurrence", lambda s: s["repeated"]),
    ("unit_millions", lambda s: s["millions"]),
    ("unit_percent", lambda s: s["percent"]),
]


def signals(turn, ctx):
    c = ctx[turn["nl4opt_line"]]
    group_sizes = {}
    for o in c["occ"]:
        group_sizes[o.param_group] = group_sizes.get(o.param_group, 0) + 1
    hits = [h for q in extract_quantities(turn["user_answer"]) for h in match_quantity(q, c["occ"], c["units"])]
    return {
        "kinds": {h["kind"] for h in hits},
        "sense": stated_sense(turn["user_answer"]),
        "xy": bool(XY_RE.search(turn["user_answer"])),
        "domain": bool(DOMAIN_RE.search(turn["user_answer"])),
        "repeated": any(group_sizes.get(h["param_group"], 1) > 1 for h in hits),
        "millions": any("millions" in h["rule"] for h in hits),
        "percent": any("percent" in h["rule"] for h in hits),
        "hits": hits,
    }


def select(paths=DEFAULT_PATHS):
    ctx = problem_context(paths)
    turns = load_turns(paths["turns_2c1"])
    pool = [t for t in turns if t["preliminary_category"] == "CANDIDATE_MODEL_ANSWER"
            and not t["annotations"].get("injection_tag")
            and t["correctness_annotation_status"] != "UNCERTAIN_VALIDATOR_ONLY_INCORRECT"]
    pool.sort(key=lambda t: (PILOT.index(t["nl4opt_line"]), t["source"], t["turn_index_client"]))
    sig = {t["turn_id"]: signals(t, ctx) for t in pool}
    chosen, coverage = {}, {}
    for name, pred in STRATA:
        picked = [t["turn_id"] for t in pool if pred(sig[t["turn_id"]])][:PER_STRATUM]
        coverage[name] = picked
        for tid in picked:
            chosen.setdefault(tid, []).append(name)
    return pool, sig, chosen, coverage


if __name__ == "__main__":
    pool, sig, chosen, coverage = select()
    print("pool:", len(pool))
    for k, v in coverage.items():
        print(f"{k:24s} {v}")
    print("selected turns:", len(chosen))
    T = {t["turn_id"]: t for t in pool}
    for tid, strata in chosen.items():
        print(f"\n{tid} {strata}\n  Q: {T[tid]['system_question'][:160]!r}\n  A: {T[tid]['user_answer']!r}\n  hits: {[(h['occ_id'], h['normalised_value']) for h in sig[tid]['hits']]} sense={sig[tid]['sense']}")
