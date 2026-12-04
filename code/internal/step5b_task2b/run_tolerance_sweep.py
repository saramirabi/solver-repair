#!/usr/bin/env python3
"""Step 5B Task 2B — extended NUMERIC tolerance-sensitivity sweep on identity models (M~ = M*) only.

Uses the existing evaluator unchanged. EvalConfig tolerances are scaled by
{0.01, 0.1, 1, 10, 100}; the evaluator's own robustness sweep (x0.1, x1, x10) runs inside each call.
Reads only; writes internal/step5b_task2b/results/tolerance_sweep.json.

  python3 -I internal/step5b_task2b/run_tolerance_sweep.py \
      --gold external/nl4opt-competition/generation_data/train.jsonl \
      --domain-overrides internal/step4/config/domain_overrides.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
sys.path[:0] = [str(IJCAI / "internal/step5b/src"), str(IJCAI / "internal/step4/src")]

from consequence import EvalConfig, LinearModel, Tolerances, evaluate  # noqa: E402
from consequence.evaluator import to_jsonable  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402
from ir_to_milp import convert_record, load_split  # noqa: E402

PILOT = [5, 33, 72, 282, 313, 377, 391, 616, 654, 43, 462, 251, 674]
MULTS = [0.01, 0.1, 1.0, 10.0, 100.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--domain-overrides", required=True, type=Path)
    a = ap.parse_args()
    ov = load_overrides(a.domain_overrides)
    rows = {ln: (h, rec) for ln, h, rec in load_split(a.gold, "train")}
    out = []
    for ln in PILOT:
        h, rec = rows[ln]
        m = LinearModel.from_conversion(convert_record(rec, split="train", line=ln, hash_id=h, domain_overrides=ov))
        rec_out = {"line": ln, "by_multiplier": {}}
        for mult in MULTS:
            t0 = time.perf_counter()
            r = evaluate(m, m, EvalConfig(exact="off", tolerances=Tolerances().scaled(mult)))
            reg = r.get("regret", {})
            rec_out["by_multiplier"][str(mult)] = {
                "class": r["consequence_class"], "certainty": r["certainty_status"],
                "relation": (r.get("feasible_set_relation") or {}).get("relation"),
                "inner_sweep": r.get("robustness_sweep"), "R_max_raw": reg.get("R_max_raw"),
                "eps_R": (r.get("numeric") or {}).get("eps", {}).get("R"),
                "O_cons": r["oracles"]["O_cons"]["recommendation"], "runtime_s": time.perf_counter() - t0}
        out.append(rec_out)
        print(ln, {k: (v["class"], v["certainty"].replace("EVALUATED_", ""), v["relation"]) for k, v in rec_out["by_multiplier"].items()})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/tolerance_sweep.json").write_text(json.dumps(to_jsonable({"multipliers": MULTS, "problems": out}), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
