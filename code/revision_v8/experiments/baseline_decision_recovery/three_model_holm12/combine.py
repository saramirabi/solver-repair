"""Combines the frozen per-model baseline-versus-policy results (../results/baseline_recovery_stats.json, run 2026-11-15) into one table with Holm correction
over ALL 12 contrasts (3 models x 4 arm pairs). Read-only on the source; writes only into this folder. No re-estimation: n, rates, intervals and raw p-values are copied."""
import csv, json, collections
from pathlib import Path
H = Path(__file__).resolve().parent; SRC = H.parent / "results" / "baseline_recovery_stats.json"; S = json.load(open(SRC)); M = ("GPT", "Gemini", "Claude")
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0.0] * len(ps); m = 0.0
    for r, i in enumerate(o): m = max(m, min(1.0, (len(ps) - r) * ps[i])); out[i] = m
    return out
rows = []
for m in M:
    for x in S[m]["compare"]:
        rows.append(dict(model=m, arm=x["arm"], n_paired=S[m]["n_paired"], baseline=x["baseline"][0], baseline_lo=x["baseline"][1], baseline_hi=x["baseline"][2], policy=x["policy"][0], policy_lo=x["policy"][1], policy_hi=x["policy"][2],
                         diff=x["diff"][0], diff_lo=x["diff"][1], diff_hi=x["diff"][2], policy_only=x["policy_only"], baseline_only=x["baseline_only"], p_mcnemar=x["p"], p_holm_within_model=x["p_holm"],
                         gold_feasible_diff=x["feas_diff"][0], policy_judge_event=x["policy_judge"][0], diff_judge_event=x["diff_judge"][0]))
for r, h in zip(rows, holm([r["p_mcnemar"] for r in rows])): r["p_holm_12"] = h; r["significant_holm_12"] = h < 0.05; r["significant_within_model"] = r["p_holm_within_model"] < 0.05
for m in M:
    t = S[m]; rows.append(dict(model=m, arm="Oracle selection (upper bound, not deployable)", n_paired=t["n_paired"], baseline=t["baseline"]["table"]["oracle"]["recovered"][0], baseline_lo=t["baseline"]["table"]["oracle"]["recovered"][1], baseline_hi=t["baseline"]["table"]["oracle"]["recovered"][2],
                               policy=t["policy"]["table"]["oracle"]["recovered"][0], policy_lo=t["policy"]["table"]["oracle"]["recovered"][1], policy_hi=t["policy"]["table"]["oracle"]["recovered"][2], diff=t["oracle_diff"][0], diff_lo=t["oracle_diff"][1], diff_hi=t["oracle_diff"][2]))
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(H / "results" / "baseline_vs_policy_three_models.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
att = {m: dict(n_paired=S[m]["n_paired"], **{arm: dict(failures=S[m][arm]["failures"], evaluable=S[m][arm]["evaluable"], extraction_reproduces_label=S[m][arm]["extraction_reproduces_label"], asked_keyword=S[m][arm]["asked_keyword"], asked_judge=S[m][arm]["asked_judge"], solver_flags=S[m][arm]["solver_flag"], confirm_questions_per_dialogue=S[m][arm]["mean_confirm_questions"]) for arm in ("baseline", "policy")}) for m in M}
(H / "results" / "baseline_vs_policy_three_models.json").write_text(json.dumps(dict(source=str(SRC), correction="Holm over 12 contrasts (3 models x 4 arm pairs), exact McNemar", seed=20271113, bootstrap_resamples=10000, attrition=att, rows=rows), indent=1))
for r in rows[:12]: print(f"{r['model']:7s} {r['arm'][:36]:36s} {100*r['baseline']:5.1f} -> {100*r['policy']:5.1f}  {100*r['diff']:+5.1f} [{100*r['diff_lo']:+.1f}, {100*r['diff_hi']:+.1f}]  p={r['p_mcnemar']:.3g} holm12={r['p_holm_12']:.3g} within={r['p_holm_within_model']:.3g}")
