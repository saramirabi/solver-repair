#!/usr/bin/env python3
"""Phases D/E — run the frozen B5 policies. E1: static target-turn decisions (200 conditions). E2: predefined
information release for deferred decisions. Reads NO labels. Verifies the B5 freeze first.
Run: python3 -I -B e_run.py
"""

import collections
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
sys.path.insert(0, str(HERE))
from protected import sha  # noqa: E402

fz = json.loads((HERE / "b5_freeze.json").read_text())
bad = [f for f, h in fz["files"].items() if sha(HERE / f) != h]
if bad:
    raise SystemExit(f"B5 freeze violated: {bad}")
import b5_policy as B  # noqa: E402
from a_information_states import jl, load_inputs  # noqa: E402

ALL = B.VARIANTS + list(B.ABLATIONS) + ["B5-H-no_mapping"]


def main():
    conds, r1 = load_inputs()
    mp = json.loads((T2 / "reconstruction_case_mapping.json").read_text())["mapping"]
    r2 = {mp[r["case_id"]]: r["model"] for r in jl(T2 / "task_informed_reconstructed_models.jsonl")}
    preds, meth, e2, rt = [], [], [], collections.defaultdict(float)
    rel_audit = collections.Counter()
    for c in conds:
        t0 = time.perf_counter()
        o = B.decide(r1.get(c["conversation_id"]), c["prefix"], c["question"], c["answer"])
        rt["e1_total"] += time.perf_counter() - t0
        for k, v in o["runtime_s"].items():
            rt[k] += v
        dec = o["decisions"]
        need_e2 = any(dec[k]["action"] == "DEFER" for k in ALL if k != "B5-H-no_mapping")
        e2rec = None
        if need_e2:
            t0 = time.perf_counter()
            e2rec = B.reevaluate(r2.get(c["conversation_id"]), c["answer"], o["state"], c["prefix"])
            rt["e2_total"] += time.perf_counter() - t0
            ins = e2rec["state"]["insertion"]["status"]
            rel_audit[f"release_insertion_{ins}"] += 1
            rel_audit[f"release_applicability_{e2rec['state']['applicability']}"] += 1
        final = {}
        for k in ALL:
            a = dec[k]["action"]
            f1 = "FORCED_VERIFY" if a == "DEFER" else a
            if a != "DEFER":
                f2, how = a, "immediate"
            elif k == "B5-H-no_mapping" or e2rec is None:
                f2, how = "FORCED_VERIFY", "no release evaluation for this variant"
            else:
                a2 = e2rec["decisions"][k]["action"]
                f2, how = ("FORCED_VERIFY", "still unresolved at release") if a2 == "DEFER" else (a2, "resolved at release")
            final[k] = {"immediate": a, "eventual_E1": f1, "eventual_E2": f2, "E2_resolution": how}
        st = o["state"]
        preds.append({"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "problem_id": c["problem_id"],
                      "applicability": st["applicability"], "evidence_any": st["evidence_any"], "insertion": st["insertion"]["status"],
                      "decisions": dec, "final": final})
        meth.append({"condition_id": c["condition_id"], "state": st, "methods": o["methods"]})
        if e2rec:
            e2.append({"condition_id": c["condition_id"], "state": e2rec["state"], "methods": e2rec["methods"],
                       "decisions": {k: v["action"] for k, v in e2rec["decisions"].items()}})
        print(c["condition_id"], st["applicability"][:4], dec["B5-H"]["action"], final["B5-H"]["eventual_E2"], flush=True)
    w = lambda n, rows: (HERE / n).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))  # noqa: E731
    w("b5_e1_predictions.jsonl", preds)
    w("b5_method_results.jsonl", meth)
    w("b5_e2_reevaluations.jsonl", e2)
    (HERE / "e2_release_audit.json").write_text(json.dumps({
        "release_definition": "single-step release at the final decision point: Task 2 R2 values of all OTHER parameters (verbatim spans from the task statement); the candidate answer overwrites the asked slot",
        "status": "SECONDARY, COUNTERFACTUAL-ASSISTED: assumes the rest of the elicitation would state the other parameters exactly as the task statement does; original later turns NOT reused",
        "n_conditions_reevaluated": len(e2), **dict(sorted(rel_audit.items()))}, indent=1) + "\n")
    (HERE / "b5_runtime.json").write_text(json.dumps({"note": "wall-clock seconds on this machine; not part of the reproducibility hash",
                                                      "n_conditions": len(conds), **{k: round(v, 3) for k, v in rt.items()},
                                                      "mean_e1_per_condition_s": round(rt["e1_total"] / len(conds), 4)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
