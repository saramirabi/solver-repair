#!/usr/bin/env python3
"""Pilot20 driver (design A1). Stages, in order:
  ingest  copy subagent outputs into live_output/ and hash them
  live    build model, solve, sensitivity, rankings, question selections (live modules only)
  freeze  write confirmation_questions.jsonl and its hash BEFORE any simulator call
  eval    oracle-simulated replies, live repair, offline v1.2 scoring, metrics
Usage: python3 -I -B src/run_pipeline.py --cases P20-01,P20-05   (smoke)   |   --all
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import EVAL_ONLY, LIVE_IN, LIVE_OUT, PILOT, frozen_records, sha_file  # noqa: E402
import baselines as BL  # noqa: E402
import eval_side as ES  # noqa: E402
import live_confirm as LC  # noqa: E402
import live_model as LM  # noqa: E402
import live_sensitivity as LS  # noqa: E402
from metrics import prop  # noqa: E402

SCRATCH = PILOT / "live_output" / "raw_subagent_outputs"   # archived copies of the subagent outputs
TMP = Path("<scratch>/pilot20")
KS = (1, 2, 3)
ABLATIONS = ("no_feasibility", "no_objective", "no_decision")

# design configuration (A1 paths are the original ones, unchanged)
DESIGNS = {
    "A1": {"live_in": LIVE_IN, "live_out": LIVE_OUT, "plan": "subagent_batch_plan.json", "index": "live_input_index.json"},
    "A2": {"live_in": PILOT / "live_input_A2", "live_out": LIVE_OUT / "A2", "plan": "subagent_batch_plan_A2.json", "index": "live_input_index_A2.json"},
}
CFG = DESIGNS["A1"]
RESTATE = {}


def restatements():
    """A2 evaluation side: messages where the rewriter recorded a restatement of the corrupted value."""
    p = EVAL_ONLY / "a2_rewrite_audit.json"
    if not p.exists():
        return {}
    return {c: tuple(x["msg"] for x in r["candidates"] if x["class"] == "SAME_PARAM") for c, r in json.loads(p.read_text()).items()}


# ------------------------------------------------------------------ ingest
def ingest():
    plan = json.loads((EVAL_ONLY / CFG["plan"]).read_text())
    rec = {}
    for batch in plan:                                   # archive new subagent outputs once (never overwrite an archived file)
        src, dst = TMP / f"{batch}_out.jsonl", SCRATCH / f"{batch}_out.jsonl"
        if src.exists() and not dst.exists():
            dst.write_bytes(src.read_bytes())
    LIVE_OUT_D = CFG["live_out"]
    for kind, sub in (("ext", "extractions"), ("cb", "claude_baseline")):
        (LIVE_OUT_D / sub).mkdir(parents=True, exist_ok=True)
        for batch, ids in plan.items():
            if not batch.startswith(kind + "_"):
                continue
            out = SCRATCH / f"{batch}_out.jsonl"
            if not out.exists():
                rec[batch] = "NOT_RUN"
                continue
            rows = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
            got = [r.get("input_id") for r in rows]
            rec[batch] = {"sha256": sha_file(out), "n": len(rows), "missing": sorted(set(ids) - set(got)), "unexpected": sorted(set(got) - set(ids))}
            for r in rows:
                if r.get("input_id") in ids:
                    (LIVE_OUT_D / sub / f"{r['input_id']}.json").write_text(json.dumps(r, indent=1))
    (LIVE_OUT_D / "ingest_record.json").write_text(json.dumps(rec, indent=1))
    return rec


# ------------------------------------------------------------------ live stage (no evaluation data)
def claude_pids(b, cb):
    """Map the Claude baseline's ranked values to extracted parameters (live: message id + value only)."""
    out = []
    for item in (cb or {}).get("ranked", [])[:3]:
        v = item.get("value")
        hits = [p.pid for p in b.params if p.msg == item.get("msg") and v is not None and
                any(abs(p.value - a) <= 1e-9 * max(1.0, abs(a)) for a in (float(v), float(v) / 100))] if b and b.ok else []
        out.append({"msg": item.get("msg"), "span": item.get("span"), "value": v, "would_ask": item.get("would_ask"),
                    "pid": hits[0] if len(hits) == 1 else None, "map": "unique" if len(hits) == 1 else f"{len(hits)} matches"})
    return out


def live(input_id):
    msgs = json.loads((CFG["live_in"] / f"{input_id}.json").read_text())["messages"]
    ext_p = CFG["live_out"] / "extractions" / f"{input_id}.json"
    cb_p = CFG["live_out"] / "claude_baseline" / f"{input_id}.json"
    cb = json.loads(cb_p.read_text()) if cb_p.exists() else None
    if not ext_p.exists():
        return {"input_id": input_id, "extraction": "MISSING", "built": None, "cb": claude_pids(None, cb)}
    b = LM.build(json.loads(ext_p.read_text()), msgs, percent_coefficients_as_fraction=CFG.get("pct_fix", False))
    res = {"input_id": input_id, "extraction": "OK" if b.ok else f"INCOMPLETE: {b.reason}", "built": b, "issues": b.issues,
           "n_params": len(b.params), "n_user_params": len(LS.eligible(b)) if b.ok else 0}
    if not b.ok:
        res["cb"] = claude_pids(None, cb)
        return res
    base, rows = LS.run(b)
    res |= {"base": base, "rows": rows, "rank": {a or "full": LS.rank(b, rows, a) for a in (None,) + ABLATIONS}}
    sel = {}
    for k in KS:
        sel[f"SENS-k{k}"] = LC.select(res["rank"]["full"], k)
        for a in ABLATIONS:
            sel[f"SENS-{a}-k{k}"] = LC.select(res["rank"][a], k)
        sel[f"FIRST-k{k}"] = BL.first_k(b, k)
        sel[f"LAST-k{k}"] = BL.last_k(b, k)
        for s in BL.RANDOM_SEEDS:
            sel[f"RANDOM{s}-k{k}"] = BL.random_k(b, k, s, input_id)
    sel["ALL"] = BL.confirm_all(b)
    sel["SENS-noconfirm"] = []
    res["cb"] = claude_pids(b, cb)
    for k in KS:
        sel[f"CLAUDE_EOD-k{k}"] = [c["pid"] for c in res["cb"][:k] if c["pid"]]
    sel["CLAUDE_EOD-would_ask"] = [c["pid"] for c in res["cb"] if c["pid"] and c["would_ask"]]
    res["selections"] = sel
    res["questions"] = {pol: [LC.question_for(b, pid) for pid in pids] for pol, pids in sel.items()}
    return res


# ------------------------------------------------------------------ evaluation stage
def outcome_cls(c):
    return "HARMLESS" if c == "HARMLESS" else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--design", default="A1", choices=sorted(DESIGNS))
    ap.add_argument("--pct-fix", action="store_true", help="post-hoc percent-unit schema correction (live side, gold-blind)")
    a = ap.parse_args()
    ap2 = a
    global CFG, RESTATE
    CFG = dict(DESIGNS[a.design]) | {"pct_fix": a.pct_fix}
    RESTATE = restatements() if a.design == "A2" else {}
    ingest_rec = ingest()
    priv = ES.private()
    idx = json.loads((EVAL_ONLY / CFG["index"]).read_text())
    cases = sorted(priv) if a.all else [c for c in a.cases.split(",") if c]
    labels = frozen_records()[0]
    claude_hist = frozen_records()[3]

    # LIVE for every (case, version) first; questions frozen before any simulator call
    L = {(c, v): live(idx[f"{c}:{v}"]["input_id"]) for c in cases for v in ("wrong", "clean")}
    qrows = []
    for (c, v), r in sorted(L.items()):
        for pol, qs in (r.get("questions") or {}).items():
            for i, q in enumerate(qs):
                qrows.append({"input_id": r["input_id"], "policy": pol, "order": i + 1} | q)
    out = PILOT / f"confirmation_questions{'' if a.tag == 'main' else '_' + a.tag}.jsonl"
    out.write_text("".join(json.dumps(q, sort_keys=True) + "\n" for q in qrows))
    qhash = sha_file(out)

    # EVAL
    sens_rows, rank_rows, traces, case_rows, cb_rows = [], [], [], [], []
    for c in cases:
        case = priv[c]
        lab = labels[case["problem_id"]]
        for v in ("wrong", "clean"):
            r = L[(c, v)]
            b = r.get("built")
            site = idx[f"{c}:{v}"]["site_msg"]
            pid, why = ES.map_injected(b, case, site, v, RESTATE.get(c, ())) if b is not None and b.ok else (None, f"model not built: {r['extraction']}")
            for row in r.get("rows", []):
                sens_rows.append({"case_id": c, "version": v} | {k: row.get(k) for k in (
                    "pid", "kind", "delta", "base_value", "new_value", "unit", "msg", "skipped", "reason", "note", "status",
                    "S1_status_change", "S2_base_plan_infeasible", "S3_decision_change", "S4_objective_impact")})
            for abl, rk in (r.get("rank") or {}).items():
                for x in rk:
                    rank_rows.append({"case_id": c, "version": v, "ranking": abl, "pid": x["pid"], "rank": x["rank"], "score": x["score"],
                                      "is_site_parameter": x["pid"] == pid})
            site_rank = {abl: next((x["rank"] for x in rk if x["pid"] == pid), None) for abl, rk in (r.get("rank") or {}).items()}
            row = {"case_id": c, "version": v, "stratum": None, "extraction": r["extraction"],
                   "n_user_params": r.get("n_user_params", 0), "base_status": getattr(r.get("base"), "status", None),
                   "site_param_extracted": pid is not None, "site_param_mapping": why,
                   "site_rank_full": site_rank.get("full"), "n_ranked": len((r.get("rank") or {}).get("full", []))}
            for abl in ABLATIONS:
                row[f"site_rank_{abl}"] = site_rank.get(abl)
            # claude end-of-dialogue baseline: targeting judged directly on the dialogue (msg + value), not on the extraction
            inj_v, _ = ES._num(case["injected_ir_raw"] if v == "wrong" else case["gold_raw"])
            for i, cbi in enumerate(r.get("cb", []), 1):
                hit = cbi["msg"] == site and cbi["value"] is not None and any(abs(float(cbi["value"]) - t) <= 1e-9 * max(1.0, abs(t)) for t in (inj_v, inj_v * 100))
                cb_rows.append({"case_id": c, "version": v, "position": i, "targets_site_value": hit, "would_ask": cbi["would_ask"], "mapped_pid": cbi["pid"]})
            row["claude_eod_site_position"] = next((x["position"] for x in cb_rows if x["case_id"] == c and x["version"] == v and x["targets_site_value"]), None)
            # policies: simulate + repair + score
            if v == "wrong":
                row["extracted_model_unrepaired_e2e"] = ES.end_to_end(b, case)["consequence_class"] if b is not None and b.ok else "NO_MODEL"
                row["extracted_model_unrepaired_e2e_domain_aligned"] = ES.end_to_end(b, case, True)["consequence_class"] if b is not None and b.ok else "NO_MODEL"
                row["historical_claude_turn_decision"] = claude_hist[case["intervention_id"] + ":INJ"]["decision"]
            for pol, qs in (r.get("questions") or {}).items():
                replies = [ES.simulate_reply(q, case, pid if v == "wrong" else None) for q in qs]
                nb, tr, s = LC.repair(b, qs, replies)
                targeted = pid is not None and any(q["pid"] == pid for q in qs)
                corrected = next((t["new_value"] for t in tr if t["pid"] == pid and t["parsed"] == "CORRECTED"), None)
                trace = {"case_id": c, "version": v, "policy": pol, "n_questions": len(qs), "targeted_site_param": targeted,
                         "trace": tr, "final_status": s.status}
                if v == "wrong" and (pol.startswith(("SENS-k", "CLAUDE_EOD", "FIRST", "LAST", "ALL", "SENS-noconfirm")) or pol.startswith("SENS-no_")):
                    trace["param_level_after"] = ES.parameter_level(case, corrected)["consequence_class"]
                    trace["e2e_after"] = ES.end_to_end(nb, case)
                    trace["e2e_after_domain_aligned"] = ES.end_to_end(nb, case, True)
                traces.append(trace)
            case_rows.append(row)
    for row in case_rows:
        row["stratum"] = next(x["stratum"] for x in csv.DictReader(open(PILOT / "selection_manifest.csv")) if x["case_id"] == row["case_id"])

    sfx = "" if a.tag == "main" else "_" + a.tag
    def wcsv(name, rows):
        if rows:
            with open(PILOT / f"{name}{sfx}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)
    wcsv("sensitivity_results", sens_rows)
    wcsv("parameter_rankings", rank_rows)
    wcsv("case_level_results", case_rows)
    wcsv("claude_eod_baseline", cb_rows)
    (PILOT / f"repair_traces{sfx}.jsonl").write_text("".join(json.dumps(t, default=str, sort_keys=True) + "\n" for t in traces))
    agg = aggregate(cases, case_rows, traces, cb_rows)
    agg |= {"questions_file_sha256_before_simulation": qhash, "ingest": ingest_rec, "design": a.design, "n_cases": len(cases)}
    (PILOT / f"aggregate_metrics{sfx}.json").write_text(json.dumps(agg, indent=1, default=str))
    print(json.dumps({k: agg[k] for k in ("n_cases", "extraction", "retrieval_full", "targeting", "repair_e2e") if k in agg}, indent=1, default=str))


def aggregate(cases, case_rows, traces, cb_rows):
    n = len(cases)
    W = [r for r in case_rows if r["version"] == "wrong"]
    C = [r for r in case_rows if r["version"] == "clean"]
    agg = {"extraction": {"model_built_wrong": prop(sum(r["extraction"] == "OK" for r in W), n),
                          "model_built_clean": prop(sum(r["extraction"] == "OK" for r in C), n),
                          "solver_optimal_wrong": prop(sum(r["base_status"] == "OPTIMAL" for r in W), n),
                          "erroneous_param_extracted": prop(sum(r["site_param_extracted"] for r in W), n)}}
    agg["retrieval_full"] = {f"top{k}": prop(sum(1 for r in W if r["site_rank_full"] and r["site_rank_full"] <= k), n) for k in (1, 2, 3, 5)}
    for abl in ABLATIONS:
        agg[f"retrieval_{abl}"] = {f"top{k}": prop(sum(1 for r in W if r[f"site_rank_{abl}"] and r[f"site_rank_{abl}"] <= k), n) for k in (1, 2, 3, 5)}
    agg["clean_site_param_topk_full"] = {f"top{k}": prop(sum(1 for r in C if r["site_rank_full"] and r["site_rank_full"] <= k), n) for k in (1, 2, 3)}
    agg["claude_eod_site_in_topk"] = {f"top{k}": prop(sum(1 for r in W if r["claude_eod_site_position"] and r["claude_eod_site_position"] <= k), n) for k in KS}
    agg["claude_eod_clean_site_in_topk"] = {f"top{k}": prop(sum(1 for r in C if r["claude_eod_site_position"] and r["claude_eod_site_position"] <= k), n) for k in KS}
    tw = [t for t in traces if t["version"] == "wrong"]
    tc = [t for t in traces if t["version"] == "clean"]
    pols = sorted({t["policy"] for t in tw if not t["policy"].startswith("RANDOM")})
    agg["targeting"], agg["repair_param_level"], agg["repair_e2e"], agg["questions"], agg["residual_after_repair"] = {}, {}, {}, {}, {}
    agg["repair_e2e_domain_aligned_ORACLE_ASSIST"] = {}
    for pol in pols:
        ts = {t["case_id"]: t for t in tw if t["policy"] == pol}
        agg["targeting"][pol] = prop(sum(t["targeted_site_param"] for t in ts.values()), n)
        agg["repair_param_level"][pol] = prop(sum(t.get("param_level_after") == "HARMLESS" for t in ts.values()), n)
        agg["repair_e2e"][pol] = prop(sum((t.get("e2e_after") or {}).get("consequence_class") == "HARMLESS" for t in ts.values()), n)
        agg["repair_e2e_domain_aligned_ORACLE_ASSIST"][pol] = prop(sum((t.get("e2e_after_domain_aligned") or {}).get("consequence_class") == "HARMLESS" for t in ts.values()), n)
        qn = [ts[c]["n_questions"] if c in ts else 0 for c in cases]
        agg["questions"][pol] = {"mean": round(statistics.mean(qn), 3), "median": statistics.median(qn)}
        agg["residual_after_repair"][pol] = {}
        for t in ts.values():
            k = (t.get("e2e_after") or {}).get("consequence_class", "NO_MODEL")
            agg["residual_after_repair"][pol][k] = agg["residual_after_repair"][pol].get(k, 0) + 1
    for k in KS:
        per_seed = []
        for s in BL.RANDOM_SEEDS:
            ts = [t for t in tw if t["policy"] == f"RANDOM{s}-k{k}"]
            per_seed.append(sum(t["targeted_site_param"] for t in ts))
        agg["targeting"][f"RANDOM-k{k}"] = {"per_seed_numerators": per_seed, "denominator": n, "mean_rate": round(statistics.mean(per_seed) / n, 4) if n else None}
    agg["historical_claude_turn_level"] = {"note": "turn-level policy at the site turn; ACCEPT on all selected cases by construction",
                                           "asked": prop(sum(r.get("historical_claude_turn_decision") == "CLARIFY" for r in W), n)}
    agg["clean_questions_per_conversation"] = {pol: round(statistics.mean([t["n_questions"] for t in tc if t["policy"] == pol] or [0]), 3)
                                              for pol in ("SENS-k1", "SENS-k2", "SENS-k3", "ALL", "CLAUDE_EOD-would_ask")}
    agg["clean_site_param_targeted"] = {pol: prop(sum(t["targeted_site_param"] for t in tc if t["policy"] == pol), n) for pol in ("SENS-k1", "SENS-k2", "SENS-k3")}
    agg["unrepaired_extracted_model_e2e"] = {}
    for r in W:
        agg["unrepaired_extracted_model_e2e"][r["extracted_model_unrepaired_e2e"]] = agg["unrepaired_extracted_model_e2e"].get(r["extracted_model_unrepaired_e2e"], 0) + 1
    return agg


if __name__ == "__main__":
    main()
