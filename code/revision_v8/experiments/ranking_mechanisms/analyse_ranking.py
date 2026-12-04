"""Phase 5: why does last-mentioned confirmation recover at least as much as sensitivity ranking? Offline, post hoc, descriptive.
Population per model: consequential, verified, NON-DIRECTION errors of the policy-run dialogues whose extraction is aligned and in which at least one injected cell is located
(direction errors have no confirmable value). 'Error parameter' = an extracted parameter that realises an injected cell (location-based, not value-based)."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import rv8_lib as V
OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True); C = V.C
REP = {m: {json.loads(x)["conv_id"]: json.loads(x) for x in open(V.ROOT / "experiments" / "decision_repair" / "outputs" / f"repair_cases_{m}.jsonl")} for m in V.MODELS}
def one(a):
    m, cid = a; x = V.prepare(m, cid, "policy")
    if x["failure"] or not x["verified"] or x["label"] != "REQUIRED" or x["family"] == "DIRECTION": return None
    E = set(x["by_param"]); N = len(x["params"])
    if not E: return dict(model=m, conv_id=cid, family=x["family"], located=False)
    rank = lambda order: min(order.index(p) for p in E) + 1
    sc = x["sens_score"]; es = max((sc.get(p, 0.0) for p in E), default=0.0); allsc = sorted((sc.get(p, 0.0) for p in x["params"]), reverse=True)
    kinds = sorted({d[0] for d in x["cells"]}); ment = [p for p in x["params"] if p in x["pos"]]; ep = [p for p in E if p in x["pos"]]
    last_turn = max((x["pos"][p][1] for p in ep), default=None); first_turn = min((x["pos"][p][0] for p in ep), default=None)
    r = REP[m][cid]["cond"]
    return dict(model=m, conv_id=cid, family=x["family"], located=True, N=N, n_error_params=len(E), kind="objective" if kinds == ["c"] else "constraint coefficient" if kinds == ["A"] else "limit or bound" if all(k in ("lo", "hi", "lb", "ub") for k in kinds) else "mixed",
                rank_sens=rank(x["sens"]), rank_first=rank(x["first"]), rank_last=rank(x["last"]), sens_ok=x["sens_ok"], err_score=float(min(es, 1e9)), err_score_zero=es <= 1e-12, share_params_score_pos=float(np.mean([v > 1e-12 for v in allsc])) if allsc else None,
                n_params_higher_score=sum(v > es + 1e-12 for v in allsc), error_mentioned=bool(ep), norm_last_mention=None if last_turn is None else (last_turn + 1) / x["n_client_turns"], norm_first_mention=None if first_turn is None else (first_turn + 1) / x["n_client_turns"],
                norm_error_turn=None if not x["first_turn"] else x["first_turn"] / x["n_client_turns"], n_client_turns=x["n_client_turns"], agent_turns=x["agent_turns"], pb=x["asked_judge"], lp_status=x["lp_status"], all_located=all(x["locs"].values()),
                rec={c: (r[c]["p_harmless"] if "p_harmless" in r[c] else float(r[c]["cls"] == "HARMLESS")) for c in ("policy", "policy_sensitivity_k3", "policy_last_k3", "policy_first_k3", "policy_random_k3", "oracle_selection", "confirm_sensitivity_k3", "confirm_last_k3")})
if __name__ == "__main__":
    with Pool(6) as p: R = [r for r in p.map(one, [(m, c) for m in V.MODELS for c in C.IDS]) if r]
    (OUT / "ranking_cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in R)); S = {}; L = ["# Why sensitivity does not identify the wrong parameter (offline, post hoc, descriptive)", "",
        "Population: consequential, verified, non-direction errors of the policy-run dialogues with an aligned extraction and at least one located injected cell. Ranks are positions of the best-ranked error parameter (1 = asked first). Small samples; no hypothesis is tested unless a test is named.", ""]
    med = lambda v: float(np.median(v)) if len(v) else None
    for m in V.MODELS:
        X = [r for r in R if r["model"] == m and r["located"]]; n = len(X); nl = sum(1 for r in R if r["model"] == m and not r["located"])
        hit = lambda key, k: sum(r[key] <= k for r in X)
        rnd = lambda k: float(np.mean([1 - np.prod([(r["N"] - r["n_error_params"] - i) / (r["N"] - i) for i in range(min(k, r["N"]))]) if r["N"] - r["n_error_params"] >= min(k, r["N"]) else 1.0 for r in X]))
        s = dict(n=n, not_located=nl, mean_N=float(np.mean([r["N"] for r in X])), hit={k: dict(sensitivity=hit("rank_sens", k), first=hit("rank_first", k), last=hit("rank_last", k), random_expected=rnd(k) * n) for k in (1, 2, 3, 5)},
                 median_rank=dict(sensitivity=med([r["rank_sens"] for r in X]), first=med([r["rank_first"] for r in X]), last=med([r["rank_last"] for r in X])),
                 err_score_zero=sum(r["err_score_zero"] for r in X), mean_share_params_with_positive_score=float(np.mean([r["share_params_score_pos"] for r in X if r["share_params_score_pos"] is not None])),
                 median_params_with_higher_score=med([r["n_params_higher_score"] for r in X]), sens_unavailable=sum(not r["sens_ok"] for r in X),
                 error_turn_position=dict(median=med([r["norm_error_turn"] for r in X if r["norm_error_turn"]]), last_third=sum(1 for r in X if r["norm_error_turn"] and r["norm_error_turn"] > 2 / 3), first_third=sum(1 for r in X if r["norm_error_turn"] and r["norm_error_turn"] <= 1 / 3), n=sum(1 for r in X if r["norm_error_turn"])),
                 last_mention_position=dict(median=med([r["norm_last_mention"] for r in X if r["norm_last_mention"]]), last_third=sum(1 for r in X if r["norm_last_mention"] and r["norm_last_mention"] > 2 / 3), n=sum(1 for r in X if r["norm_last_mention"])))
        strat = {}
        def cut(name, groups):
            strat[name] = {g: dict(n=len(v), **{c: float(np.mean([r["rec"][c] for r in v])) for c in ("policy", "policy_sensitivity_k3", "policy_last_k3", "policy_random_k3", "oracle_selection")}, hit3_sens=sum(r["rank_sens"] <= 3 for r in v), hit3_last=sum(r["rank_last"] <= 3 for r in v)) for g, v in groups.items() if v}
        cut("family", {f: [r for r in X if r["family"] == f] for f in ("SIGN", "UNIT_SCALE", "SWAP", "NUMERIC")}); cut("parameter_type", {k: [r for r in X if r["kind"] == k] for k in ("objective", "constraint coefficient", "limit or bound", "mixed")})
        cut("judge", {"judge asked": [r for r in X if r["pb"]], "judge did not ask": [r for r in X if not r["pb"]]}); cut("error_score", {"error parameter has zero sensitivity": [r for r in X if r["err_score_zero"]], "positive sensitivity": [r for r in X if not r["err_score_zero"]]})
        cut("extraction", {"extracted model solvable (LP)": [r for r in X if r["lp_status"] == "OPTIMAL"], "infeasible or unbounded": [r for r in X if r["lp_status"] != "OPTIMAL"]})
        mt = med([r["agent_turns"] for r in X]); cut("dialogue_length", {f"at most {mt:.0f} agent turns": [r for r in X if r["agent_turns"] <= mt], f"more than {mt:.0f}": [r for r in X if r["agent_turns"] > mt]})
        cut("error_position", {"error stated in first two thirds": [r for r in X if r["norm_error_turn"] and r["norm_error_turn"] <= 2 / 3], "in last third": [r for r in X if r["norm_error_turn"] and r["norm_error_turn"] > 2 / 3]})
        d = [int(r["rank_last"] <= 3) - int(r["rank_sens"] <= 3) for r in X]; s["hit3_last_minus_sens"] = dict(ci=V.boot(d), last_only=sum(v > 0 for v in d), sens_only=sum(v < 0 for v in d), p=V.mcnemar(sum(v > 0 for v in d), sum(v < 0 for v in d)))
        s["strata"] = strat; S[m] = s
        L += [f"## {m} (n = {n}; {nl} further cases with no located injected cell; mean {s['mean_N']:.1f} confirmable values)", "", "| k | sensitivity hit | first-mentioned | last-mentioned | random (expected) |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['sensitivity']} ({100*v['sensitivity']/n:.0f}%) | {v['first']} ({100*v['first']/n:.0f}%) | {v['last']} ({100*v['last']/n:.0f}%) | {v['random_expected']:.1f} ({100*v['random_expected']/n:.0f}%) |" for k, v in s["hit"].items()]
        h = s["hit3_last_minus_sens"]
        L += ["", f"- Top-3 hit, last minus sensitivity: {100*h['ci'][0]:+.1f} points [{100*h['ci'][1]:+.1f}, {100*h['ci'][2]:+.1f}]; last only {h['last_only']}, sensitivity only {h['sens_only']}; exact McNemar p = {h['p']:.3g}.",
              f"- Median rank of the error parameter: sensitivity {s['median_rank']['sensitivity']}, first-mentioned {s['median_rank']['first']}, last-mentioned {s['median_rank']['last']}.",
              f"- H3 (sensitivity measures influence, not wrongness): the error parameter has zero sensitivity in {s['err_score_zero']}/{n} cases; on average {100*s['mean_share_params_with_positive_score']:.0f}% of all extracted values have a positive score; median number of values scoring higher than the error parameter: {s['median_params_with_higher_score']}. Ranking unavailable (extracted LP not optimal; falls back to extraction order): {s['sens_unavailable']}/{n}.",
              f"- H1 (errors late in the dialogue): median position of the client turn that first states the error = {s['error_turn_position']['median']:.2f} of the dialogue; first third {s['error_turn_position']['first_third']}, last third {s['error_turn_position']['last_third']} of {s['error_turn_position']['n']}.",
              f"- H2 (critical values restated late): median position of the LAST mention of the error value = {s['last_mention_position']['median']:.2f}; in the last third for {s['last_mention_position']['last_third']} of {s['last_mention_position']['n']}.", ""]
        for name, tb in strat.items():
            L += [f"Recovery by {name.replace('_', ' ')} (share recovered; top-3 hits):", "", "| Group | n | policy | + sens. top-3 | + last top-3 | + random top-3 | oracle | top-3 hit sens. / last |", "|---|---|---|---|---|---|---|---|"]
            L += [f"| {g} | {v['n']} | {100*v['policy']:.0f}% | {100*v['policy_sensitivity_k3']:.0f}% | {100*v['policy_last_k3']:.0f}% | {100*v['policy_random_k3']:.0f}% | {100*v['oracle_selection']:.0f}% | {v['hit3_sens']} / {v['hit3_last']} |" for g, v in tb.items()] + [""]
    (OUT / "ranking_stats.json").write_text(json.dumps(S, indent=1)); (OUT / "ranking_report.md").write_text("\n".join(L) + "\n"); print("\n".join(L)[:5500])
