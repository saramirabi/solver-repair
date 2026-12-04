#!/usr/bin/env python3
"""Independent 300-problem evaluation — pre-registered analysis (preregistered_analysis_plan.md, amendment A1,
statistical_analysis_plan.md). Uses the FROZEN Task 5 evaluator unchanged for the primary and Holm-family analysis and
adds the pre-specified secondary layer (cluster-bootstrap CIs, utility grid, decision curve, identifiability H3,
category tables, multi-parameter exploratory table, failure analysis). Refuses unless all freezes are intact and labels
were produced after the predictions were frozen. Writes final_evaluation_results_300.json.
Run: python3 -I -B z_analyze.py
"""

import collections
import copy
import datetime
import hashlib
import json
import random
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
I = HERE.parent
T5 = I / "step5c_task5_methodological_refinement"
sys.path.insert(0, str(T5))
import evaluator as EV  # noqa: E402

B = 10000
SEED = 2027
COSTS = json.loads((T5 / "cost_and_recovery_assumptions.json").read_text())
POLS = ["B0", "B1", "B2", "CLAUDE", "B4-S1", "B4-S1+B2", "B5-H", "B6-E", "B6-EC", "B6-H", "B6-E-v2", "B6-EC-v2", "B6-H-v2"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def ts(p):
    return datetime.datetime.fromisoformat(json.loads(Path(p).read_text()).get("frozen_at_utc") or json.loads(Path(p).read_text())["created_utc"]).timestamp()


def freeze_chain():
    m5 = json.loads((T5 / "experiment_freeze_manifest.json").read_text())
    ok5 = all(sha((T5 / f).resolve()) == h for f, h in m5["files"].items())
    oks = {}
    for man in ("injection_dataset_freeze_manifest_300.json", "upstream_freeze_manifest_300.json", "predictions_freeze_manifest_300.json"):
        m = json.loads((HERE / man).read_text())
        oks[man] = all(sha(HERE / f) == h for f, h in m["files"].items())
    t = {"task5_protocol_and_policy_freeze": ts(T5 / "experiment_freeze_manifest.json"), "dataset_freeze": ts(HERE / "injection_dataset_freeze_manifest_300.json"),
         "upstream_freeze": ts(HERE / "upstream_freeze_manifest_300.json"), "predictions_freeze": ts(HERE / "predictions_freeze_manifest_300.json"),
         "labels_written": (HERE / "evaluator_only/consequence_labels.jsonl").stat().st_mtime}
    order = list(t.values()) == sorted(t.values())
    return {"task5_freeze_intact": ok5, **oks, "chronological_order_ok": order,
            "timestamps_utc": {k: datetime.datetime.fromtimestamp(v, datetime.timezone.utc).isoformat(timespec="seconds") for k, v in t.items()}}


def boot_ci(R, fn, B=2000, seed=SEED):
    byp = collections.defaultdict(list)
    for r in R:
        byp[r["problem_id"]].append(r)
    keys = sorted(byp)
    rng = random.Random(seed)
    v = sorted(x for x in (fn([y for k in (rng.choice(keys) for _ in keys) for y in byp[k]]) for _ in range(B)) if x is not None)
    return [round(v[int(.025 * len(v))], 4), round(v[int(.975 * len(v)) - 1], 4)] if v else None


def identifiability(R):
    """H3: share of clarification-required injected errors with NO discriminating direct contradiction under evidence v2
    (agent-side evidence recomputed with the frozen b6v2 pipeline)."""
    sys.path.insert(0, str(T5))
    import b6v2_policies as V2
    cfg = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())
    ds = copy.deepcopy(cfg["datasets"]["eval300"])
    root = (T5 / ds["root"]).resolve()
    r1 = {p["conversation_id"]: p["model"] for p in jl(root / ds["artifacts"]["r1_models"])}
    idmap = json.loads((root / ds["artifacts"]["semantic_id_map"]).read_text())["mapping"]
    sem = {idmap[r["case_id"]]: r for f in ds["artifacts"]["semantic_records"] for r in json.loads((root / f).read_text())["cases"]}
    conds = {c["condition_id"]: c for f in ds["condition_files"] for c in jl(root / f)}
    by = collections.defaultdict(dict)
    for r in R:
        by[r["problem_id"]][r["condition"]] = r
    n = disc = 0
    for v in by.values():
        if "INJECTED" not in v or v["INJECTED"]["target"] != "REQUIRED":
            continue
        n += 1
        sub = {}
        for cond in ("INJECTED", "CLEAN"):
            c = conds[v[cond]["condition_id"]]
            o = V2.decide_v2(r1.get(c["conversation_id"]), c["dialogue_prefix"], c["question"], c["answer"], sem.get(c["condition_id"]))
            sub[cond] = {i["subtype"] for i in o["evidence_v2"]["items"] if i["class"] == "DIRECT_CONTRADICTION"}
        disc += bool(sub["INJECTED"] - sub["CLEAN"])
    p = 1 - disc / n if n else None
    se = (p * (1 - p) / n) ** 0.5 if n else None
    return {"n_required": n, "with_discriminating_contradiction": disc, "share_without": round(p, 4) if p is not None else None,
            "ci95_wald": [round(p - 1.96 * se, 4), round(p + 1.96 * se, 4)] if n else None, "H3_supported_(>=0.5)": (p - 1.96 * se) >= 0.5 if n else None}


def failure_analysis(R, pol):
    miss, fc = collections.Counter(), collections.Counter()
    for r in R:
        a = EV.act(r, pol)
        if r["target"] == "REQUIRED" and a != "CLARIFY_ANSWER":
            miss[(r["category"], a)] += 1
        if r["condition"] == "CLEAN" and a == "CLARIFY_ANSWER":
            fc[r["category"]] += 1
    return {"missed_required_by_category_and_action": {f"{c}|{a}": n for (c, a), n in sorted(miss.items())},
            "clean_false_clarifications_by_category": dict(fc)}


def main():
    chain = freeze_chain()
    if not (chain["task5_freeze_intact"] and all(chain[m] for m in ("injection_dataset_freeze_manifest_300.json", "upstream_freeze_manifest_300.json",
                                                                       "predictions_freeze_manifest_300.json")) and chain["chronological_order_ok"]):
        raise SystemExit(f"freeze chain broken: {chain}")
    run = str(HERE / "harness_run")
    cfg = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())
    rows = EV.build(run, cfg, "eval300")
    strict = [r for r in rows if r["category"] != "MULTI_PARAMETER"]
    multi = [r for r in rows if r["category"] == "MULTI_PARAMETER"]
    pre = EV.evaluate(run, "eval300", B=B, seed=SEED, scope="STRICT_V12")
    combined = EV.evaluate(run, "eval300", B=2000, seed=SEED, scope="COMBINED")
    pols = [p for p in POLS if p in pre["per_policy"]]
    ci = {p: {"recall": boot_ci(strict, lambda s, p=p: EV.secondary(s, p)["recall"]), "precision": boot_ci(strict, lambda s, p=p: EV.secondary(s, p)["precision"]),
              "clean_fcr": boot_ci(strict, lambda s, p=p: EV.secondary(s, p)["clean_fcr"]),
              "harmless_clarification_rate": boot_ci(strict, lambda s, p=p: EV.secondary(s, p)["harmless_clarification_rate"]),
              "net_discrimination": boot_ci(strict, lambda s, p=p: (lambda d: sum(d.values()) / len(d) if d else None)(EV.discrimination_scores(s, p))),
              "utility_central": boot_ci(strict, lambda s, p=p: EV.secondary(s, p, 0.75, 0.05)["model_based_utility_loss"])} for p in pols}
    grid = {p: {f"r={r},c={c}": round(EV.secondary(strict, p, r, c)["model_based_utility_loss"], 4) for r in COSTS["sensitivity_grid"]["r"]
                for c in COSTS["sensitivity_grid"]["c"]} for p in pols}
    best = {}
    for r in COSTS["sensitivity_grid"]["r"]:
        for c in COSTS["sensitivity_grid"]["c"]:
            k = f"r={r},c={c}"
            best[k] = min(pols, key=lambda p: grid[p][k])
    cats = sorted({r["category"] for r in strict})
    by_cat = {c: {p: {k: EV.secondary([r for r in strict if r["category"] == c], p)[k] for k in ("recall", "clean_fcr", "n_required")} for p in pols} for c in cats}
    regret = {p: (lambda xs: round(sum(xs) / len(xs), 4) if xs else None)([r["loss"] for r in strict if r["condition"] == "INJECTED" and r["target"] == "REQUIRED"
                                                                           and EV.act(r, p) != "CLARIFY_ANSWER" and r["loss"] is not None and r["loss"] < 1])
              for p in pols}
    labels = jl(HERE / "evaluator_only/consequence_labels.jsonl")
    out = {"status": "INDEPENDENT EVALUATION (confirmatory for the pre-registered primary and Holm family; all else secondary/exploratory as pre-specified)",
           "freeze_chain": chain,
           "sample": {"problems": len({r["problem_id"] for r in rows}), "conditions": len(rows), "strict_v12_problems": len({r["problem_id"] for r in strict}),
                      "multi_parameter_problems": len({r["problem_id"] for r in multi}),
                      "class_distribution_strict": dict(collections.Counter(l["consequence_class"] for l in labels if l["category"] != "MULTI_PARAMETER")),
                      "required_strict": sum(r["target"] == "REQUIRED" for r in strict), "ties_strict": sum(r["target"] == "UNRESOLVED" for r in strict)},
           "primary": pre["primary_H1_B6-E-v2_minus_B2"], "primary_definition": pre["primary_definition"],
           "superseded_original_H1": pre["superseded_original_H1_per_problem_accuracy"],
           "holm_family": pre["secondary_comparisons"], "per_policy": pre["per_policy"], "mean_discrimination": pre["mean_discrimination"],
           "decision_curve": pre["net_benefit_decision_curve"], "bootstrap_ci_strict": ci, "utility_grid_strict": grid, "best_policy_by_grid_cell": best,
           "conditional_regret_of_missed_suboptimal": regret, "by_category_strict": by_cat,
           "H3_identifiability": identifiability(strict),
           "failure_analysis": {p: failure_analysis(strict, p) for p in ("B2", "B6-E-v2", "CLAUDE", "B6-H")},
           "multi_parameter_exploratory": {p: {k: EV.secondary(multi, p)[k] for k in ("recall", "clean_fcr", "precision", "n_required")} for p in pols},
           "combined_exploratory_primary": combined["primary_H1_B6-E-v2_minus_B2"]}
    (HERE / "final_evaluation_results_300.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({"primary": out["primary"], "sample": out["sample"], "H3": out["H3_identifiability"]}, indent=1))


if __name__ == "__main__":
    main()
