#!/usr/bin/env python3
"""Step 4 validation + smoke solves over gold NL4OPT generation IR.

Reads:  /tmp/ijcai-step3/nl4opt-competition/generation_data/{train,dev,test}.jsonl
Writes: /tmp/ijcai-step4/results/ and /tmp/ijcai-step4/reports/
Does NOT modify original trees. No LLM / repair architecture.
Seed 42 for any sampling.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ir_to_milp import (
    ConversionResult,
    convert_split,
    result_summary_dict,
)

SEED = 42
GOLD_DIR = Path("/tmp/ijcai-step3/nl4opt-competition/generation_data")
OUT_DIR = Path("/tmp/ijcai-step4")
RESULTS = OUT_DIR / "results"
REPORTS = OUT_DIR / "reports"

# Frozen ID / eval policies (documented; converter still converts official IR).
EXCLUDE_DIALOGUE_FROM_CONSEQUENCE = {
    "train": {104},  # Gemini train dialogue 104 is copy of 103; official IR #104 is OK
}
QUARANTINE_GEMINI = {
    "dev99": "duplicates official #86; quarantine from dialogue-conditioned eval",
}


def smoke_solve(r: ConversionResult, *, time_limit: float = 2.0) -> Dict[str, Any]:
    """Attempt scipy.optimize.milp; return status dict. Never invents formulation."""
    from scipy.optimize import milp, Bounds, LinearConstraint

    out: Dict[str, Any] = {
        "split": r.split,
        "line": r.line,
        "hash_id": r.hash_id,
        "conversion_status": r.status,
        "sense": r.sense,
        "integrality_mode": r.integrality_mode,
        "n_vars": r.n_vars,
        "n_constraints": r.n_constraints,
    }
    if r.status != "ok":
        out["solve_status"] = "skipped_incomplete_or_failed"
        out["error"] = r.error
        return out

    try:
        kwargs = r.to_milp_kwargs()
        res = milp(
            c=kwargs["c"],
            integrality=kwargs["integrality"],
            bounds=kwargs["bounds"],
            constraints=kwargs["constraints"],
            options={"time_limit": time_limit, "disp": False},
        )
        # SciPy OptimizationResult: success, status, message, fun, x
        fun = None if res.fun is None or (isinstance(res.fun, float) and np.isnan(res.fun)) else float(res.fun)
        # Undo sense negation for reporting native objective value when maximized
        native_fun = fun
        if fun is not None and r.sense == "maximize":
            native_fun = -fun
        out.update(
            {
                "solve_status": "success" if res.success else "not_success",
                "scipy_status": int(res.status) if res.status is not None else None,
                "scipy_message": str(res.message),
                "fun_minimized": fun,
                "fun_native_sense": native_fun,
                "x": None if res.x is None else [float(v) for v in res.x],
            }
        )
    except Exception as e:
        out["solve_status"] = "exception"
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc(limit=3)
    return out


def pick_smoke_sample(
    results: List[ConversionResult],
    *,
    n_per_split: int,
    rng: random.Random,
) -> List[ConversionResult]:
    ok = [r for r in results if r.status == "ok"]
    if len(ok) <= n_per_split:
        return ok
    # Stratify a bit by integrality mode + obj type
    buckets: Dict[Tuple[str, str], List[ConversionResult]] = defaultdict(list)
    for r in ok:
        buckets[(r.integrality_mode or "?", r.obj_type or "?")].append(r)
    chosen: List[ConversionResult] = []
    keys = sorted(buckets.keys())
    # round-robin
    while len(chosen) < n_per_split and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(chosen) < n_per_split:
                i = rng.randrange(len(buckets[k]))
                chosen.append(buckets[k].pop(i))
    return chosen


def summarize_conversions(results: List[ConversionResult]) -> Dict[str, Any]:
    st = Counter(r.status for r in results)
    integ = Counter(r.integrality_mode for r in results if r.status == "ok")
    obj = Counter(r.obj_type for r in results if r.status == "ok")
    ctype = Counter()
    for r in results:
        if r.status == "ok":
            for t in r.const_types:
                ctype[t] += 1
    incomplete = [
        {"line": r.line, "hash_id": r.hash_id, "error": r.error, "notes": r.notes}
        for r in results
        if r.status == "incomplete"
    ]
    failed = [
        {"line": r.line, "hash_id": r.hash_id, "error": r.error}
        for r in results
        if r.status == "failed"
    ]
    return {
        "n": len(results),
        "status_counts": dict(st),
        "integrality_mode_ok": dict(integ),
        "obj_type_ok": dict(obj),
        "constraint_type_occurrences_ok": dict(ctype),
        "incomplete": incomplete,
        "failed": failed,
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-per-split", type=int, default=25)
    ap.add_argument("--smoke-all-ok", action="store_true", help="Solve every ok conversion (slow)")
    ap.add_argument("--time-limit", type=float, default=2.0)
    args = ap.parse_args()

    rng = random.Random(SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    all_summaries: Dict[str, Any] = {
        "seed": SEED,
        "gold_dir": str(GOLD_DIR),
        "policies": {
            "exclude_dialogue_from_consequence_eval": {
                k: sorted(v) for k, v in EXCLUDE_DIALOGUE_FROM_CONSEQUENCE.items()
            },
            "quarantine_gemini": QUARANTINE_GEMINI,
            "integrality": "integer-by-default; continuous only for clear money-allocation wording",
            "no_llm_no_repair": True,
            "do_not_modify_source_trees": True,
        },
        "splits": {},
        "smoke": {},
    }

    smoke_rows: List[Dict[str, Any]] = []
    t0 = time.time()

    for split in ("train", "dev", "test"):
        path = GOLD_DIR / f"{split}.jsonl"
        print(f"converting {split} from {path} ...", flush=True)
        results = convert_split(path, split)
        summary = summarize_conversions(results)
        all_summaries["splits"][split] = summary

        # Persist compact conversion log (matrices only for ok; large A kept)
        write_jsonl(
            RESULTS / f"conversion_{split}.jsonl",
            [result_summary_dict(r) for r in results],
        )
        # Lightweight index without matrices
        light = []
        for r in results:
            light.append(
                {
                    "split": r.split,
                    "line": r.line,
                    "hash_id": r.hash_id,
                    "status": r.status,
                    "error": r.error,
                    "n_vars": r.n_vars,
                    "sense": r.sense,
                    "obj_type": r.obj_type,
                    "integrality_mode": r.integrality_mode,
                    "n_constraints": r.n_constraints,
                    "const_types": r.const_types,
                    "notes": r.notes,
                    "exclude_from_consequence_dialogue_eval": (
                        r.line in EXCLUDE_DIALOGUE_FROM_CONSEQUENCE.get(split, set())
                    ),
                }
            )
        write_jsonl(RESULTS / f"conversion_index_{split}.jsonl", light)

        print(
            f"  {split}: {summary['status_counts']} "
            f"integ={summary['integrality_mode_ok']}",
            flush=True,
        )

        if args.smoke_all_ok:
            sample = [r for r in results if r.status == "ok"]
        else:
            sample = pick_smoke_sample(results, n_per_split=args.smoke_per_split, rng=rng)
            # Always include line 1 (canonical hotel example) + first continuous if any
            by_line = {r.line: r for r in results if r.status == "ok"}
            forced = []
            if 1 in by_line:
                forced.append(by_line[1])
            for r in results:
                if r.status == "ok" and r.integrality_mode == "continuous":
                    forced.append(r)
                    break
            for r in forced:
                if r.line not in {x.line for x in sample}:
                    sample.append(r)

        print(f"  smoke-solving {len(sample)} {split} instances ...", flush=True)
        split_smoke = []
        for r in sample:
            sres = smoke_solve(r, time_limit=args.time_limit)
            split_smoke.append(sres)
            smoke_rows.append(sres)
        smoke_counts = Counter(s["solve_status"] for s in split_smoke)
        all_summaries["smoke"][split] = {
            "n_attempted": len(split_smoke),
            "solve_status_counts": dict(smoke_counts),
            "lines": [s["line"] for s in split_smoke],
        }
        print(f"  smoke {split}: {dict(smoke_counts)}", flush=True)

    write_jsonl(RESULTS / "smoke_solves.jsonl", smoke_rows)
    all_summaries["elapsed_sec"] = round(time.time() - t0, 3)
    with open(RESULTS / "step4_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2, default=str)

    # Short machine report
    report_path = REPORTS / "step4-validation-run.md"
    lines = [
        "# Step 4 validation run (machine)",
        "",
        f"- seed: {SEED}",
        f"- gold: `{GOLD_DIR}`",
        f"- elapsed_sec: {all_summaries['elapsed_sec']}",
        "",
        "## Conversion",
        "",
    ]
    for split, summary in all_summaries["splits"].items():
        lines.append(f"### {split}")
        lines.append(f"- status: `{summary['status_counts']}`")
        lines.append(f"- integrality (ok): `{summary['integrality_mode_ok']}`")
        if summary["incomplete"]:
            lines.append(
                "- incomplete: "
                + ", ".join(f"line {x['line']} ({x['error']})" for x in summary["incomplete"])
            )
        if summary["failed"]:
            lines.append(
                "- failed: "
                + ", ".join(f"line {x['line']} ({x['error']})" for x in summary["failed"])
            )
        lines.append("")
    lines.append("## Smoke solves")
    lines.append("")
    for split, sm in all_summaries["smoke"].items():
        lines.append(
            f"- {split}: attempted={sm['n_attempted']} statuses=`{sm['solve_status_counts']}`"
        )
    lines.append("")
    report_path.write_text("\n".join(lines))
    print(f"wrote {RESULTS / 'step4_summary.json'}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
