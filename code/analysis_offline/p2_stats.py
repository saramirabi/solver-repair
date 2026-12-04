"""Phases 2-3: cross-model statistics (within-model and common subset) and error-family analysis. Offline; deterministic (seed in common.py)."""
import json, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
D = {m: C.load_model(m) for m in C.MODELS}; R = C.RES; R.mkdir(exist_ok=True)
pct = lambda x: f"{100*x:.0f}%"; ci = lambda t, s=100: f"{s*t[0]:.0f} [{s*t[1]:.0f}, {s*t[2]:.0f}]"
def cohens_h(p1, p2): return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
def base_questions(model):                       # keyword proxy: agent messages that match the lenient keywords and contain a question mark
    c = C.MODELS[model]; out = []
    for cid in C.IDS:
        f = C.CG / "private" / c["base"] / f"{cid}.json"
        if f.exists(): out.append(sum(bool(C.LENIENT.search(m["Agent"])) and "?" in m["Agent"] for m in json.load(open(f))["dialogue"] if "Agent" in m))
    return float(np.mean(out))
def analyse(rows, label):
    cs = [r for r in rows if r["cat"] == "cons"]; hm = [r for r in rows if r["cat"] == "harm"]; o = {"n_cons": len(cs), "n_harm": len(hm)}
    bk = np.array([r["base"]["lenient"] for r in cs], float); pn = np.array([r["pol"]["pb"] for r in cs], float); pk = np.array([r["pol"]["lenient"] for r in cs], float)
    hb = np.array([r["base"]["lenient"] for r in hm], float); hp = np.array([r["pol"]["pb"] for r in hm], float); hpk = np.array([r["pol"]["lenient"] for r in hm], float)
    for tag, a, b in (("native", bk, pn), ("keyword", bk, pk)):
        n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
        o[f"recall_{tag}"] = dict(baseline=C.boot_ci(a), policy=C.boot_ci(b), abs_improvement=C.boot_ci(b - a), rel_improvement=float(b.mean() / a.mean() - 1) if a.mean() else None,
                                  discordant=[n10, n01], p_mcnemar=C.mcnemar_exact(n10, n01), cohens_h=float(cohens_h(b.mean(), a.mean())), odds_ratio=float((n01 + .5) / (n10 + .5)))
    for tag, a, b in (("native", hb, hp), ("keyword", hb, hpk)):
        n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
        o[f"harmless_{tag}"] = dict(baseline=C.boot_ci(a), policy=C.boot_ci(b), abs_increase=C.boot_ci(b - a), discordant=[n10, n01], p_mcnemar=C.mcnemar_exact(n10, n01), cohens_h=float(cohens_h(b.mean(), a.mean())))
    # precision over injected errors (no clean controls): asked on consequential / asked on any injected error
    for who, ac, ah in (("baseline", bk.sum(), hb.sum()), ("policy", pn.sum(), hp.sum())): o[f"precision_{who}"] = float(ac / (ac + ah)) if ac + ah else None
    o["uncorrected"] = {str(p): dict(baseline=C.boot_ci(1 - p * bk), policy=C.boot_ci(1 - p * pn), diff=C.boot_ci((1 - p * pn) - (1 - p * bk))) for p in (1.0, 0.7, 0.5)}
    return o
res = {}
for m in C.MODELS:
    rows = C.paired(D[m]) + C.paired(D[m], "harm"); a = analyse(rows, m)
    a["questions_per_conv_policy"] = float(np.mean([r["pol"]["asked_n"] for r in D[m].values() if r["pol"]])); a["questions_per_conv_baseline_proxy"] = base_questions(m)
    e = C.read_ext(m); V = [r for r in e.values() if r["label"] == "REQUIRED" and r["verified"] == "True" and r["extracted"] == "True"]
    pb = lambda r: r["pb_asked"] == "True"; sv = lambda r: r["solver"] in ("INFEASIBLE", "UNBOUNDED"); top = lambda r, k: r["rank"] not in ("", None) and float(r["rank"]) <= k
    a["coverage"] = {str(k): C.boot_ci([pb(r) or sv(r) or (k > 0 and top(r, k)) for r in V]) for k in (0, 1, 2, 3, 5)}; a["coverage_n"] = len(V); res[m] = a
# Holm families (exploratory; NOT the preregistered Study 1 protocol)
names = list(C.MODELS)
F1 = C.holm([res[m]["recall_native"]["p_mcnemar"] for m in names]); F2 = C.holm([res[m]["harmless_native"]["p_mcnemar"] for m in names])
F1k = C.holm([res[m]["recall_keyword"]["p_mcnemar"] for m in names]); F2k = C.holm([res[m]["harmless_keyword"]["p_mcnemar"] for m in names])
for i, m in enumerate(names): res[m]["holm"] = dict(recall_native=F1[i], harmless_native=F2[i], recall_keyword=F1k[i], harmless_keyword=F2k[i])
# Analysis B: common subset
common = None
for m in names:
    s = {r["pid"] for r in D[m].values() if r["base"] and r["pol"] and r["base"]["verified"] and r["pol"]["verified"]}; common = s if common is None else common & s
resB = {}; excl = {}
for m in names:
    rows = [r for r in D[m].values() if r["pid"] in common and r["base"] and r["pol"]]; resB[m] = analyse(rows, m)
    excl[m] = {"eligible_in_model": len(C.paired(D[m])) + len(C.paired(D[m], "harm")), "excluded_by_common_subset": len(C.paired(D[m])) + len(C.paired(D[m], "harm")) - len(rows)}
json.dump(dict(within=res, common=resB, common_n=len(common), excl=excl), open(R / "cross_model_stats.json", "w"), indent=1)
# ------------------------------------------------------------ report
L = ["# Statistical comparison report", "", "All analyses are offline, deterministic (seed %d) and use only stored outputs. **Exploratory**: none of the Study 2 tests is part of the Study 1 preregistration; Holm correction is applied within the families defined below. Differences between models are NOT causal: agent, client, judge and extraction models change together." % C.SEED, "",
     "## Definitions", "", "- **Unit of analysis:** one problem (one conversation per problem); the bootstrap resamples problems (10,000 resamples) = problem-cluster bootstrap.",
     "- **Paired set:** problems whose injected error is confirmed in the client text in BOTH the baseline run and the policy run and that have the same consequence label (consequential or harmless).",
     "- **Asked (native):** policy = the judge's CLARIFY on or after the error turn; baseline = keyword rule on the agent's replies (the baseline has no native decision). **Asked (keyword):** the same keyword rule on both arms (like-for-like).",
     "- **Precision over injected errors:** asked-consequential / (asked-consequential + asked-harmless). There are no error-free dialogues, so this is not precision over clean answers.",
     "- **Uncorrected:** 1 - rho * asked, rho = assumed probability that the user corrects when asked (simulated, never observed).",
     "- **Tests:** exact McNemar on discordant pairs; effect sizes are the absolute difference, Cohen's h and the discordant odds ratio (Haldane correction). Holm families: F1 = recall tests over the three models, F2 = harmless-clarification tests over the three models.", ""]
def table(res_, title):
    L = [f"## {title}", "", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    g = lambda f: " | ".join(f(res_[m]) for m in names)
    L.append("| Paired consequential / harmless (n) | " + g(lambda d: f"{d['n_cons']} / {d['n_harm']}") + " |")
    for tag, nm in (("native", "policy native vs baseline keyword"), ("keyword", "keyword on both arms")):
        L.append(f"| Recall, baseline ({tag}) % | " + g(lambda d: ci(d[f'recall_{tag}']['baseline'])) + " |")
        L.append(f"| Recall, policy ({tag}) % | " + g(lambda d: ci(d[f'recall_{tag}']['policy'])) + " |")
        L.append(f"| **Absolute improvement ({nm}), points** | " + g(lambda d: ci(d[f'recall_{tag}']['abs_improvement'])) + " |")
        L.append(f"| Relative improvement ({tag}) | " + g(lambda d: "n/a" if d[f'recall_{tag}']['rel_improvement'] is None else f"{100*d[f'recall_{tag}']['rel_improvement']:+.0f}%") + " |")
        L.append(f"| McNemar discordant (baseline-only / policy-only), p ({tag}) | " + g(lambda d: f"{d[f'recall_{tag}']['discordant'][0]} / {d[f'recall_{tag}']['discordant'][1]}, p={d[f'recall_{tag}']['p_mcnemar']:.2g}") + " |")
        L.append(f"| Cohen's h, odds ratio ({tag}) | " + g(lambda d: f"{d[f'recall_{tag}']['cohens_h']:.2f}, {d[f'recall_{tag}']['odds_ratio']:.1f}") + " |")
        L.append(f"| Harmless asked, baseline -> policy ({tag}) % | " + g(lambda d: f"{100*d[f'harmless_{tag}']['baseline'][0]:.0f} -> {100*d[f'harmless_{tag}']['policy'][0]:.0f}  (increase {ci(d[f'harmless_{tag}']['abs_increase'])})") + " |")
        L.append(f"| McNemar harmless (baseline-only / policy-only), p ({tag}) | " + g(lambda d: f"{d[f'harmless_{tag}']['discordant'][0]} / {d[f'harmless_{tag}']['discordant'][1]}, p={d[f'harmless_{tag}']['p_mcnemar']:.2g}") + " |")
    L.append("| Precision over injected errors, baseline -> policy | " + g(lambda d: f"{d['precision_baseline']:.2f} -> {d['precision_policy']:.2f}") + " |")
    for p in ("1.0", "0.7", "0.5"):
        L.append(f"| Uncorrected at rho={p}: baseline -> policy % (difference [CI]) | " + g(lambda d: f"{100*d['uncorrected'][p]['baseline'][0]:.0f} -> {100*d['uncorrected'][p]['policy'][0]:.0f} ({ci(d['uncorrected'][p]['diff'])})") + " |")
    return L + [""]
L += table(res, "Analysis A: within-model (paired baseline vs policy)")
L += ["Holm-adjusted p-values (exploratory), policy native vs baseline keyword: recall " + ", ".join(f"{m} {res[m]['holm']['recall_native']:.2g}" for m in names) + "; harmless " + ", ".join(f"{m} {res[m]['holm']['harmless_native']:.2g}" for m in names) + ".", "Like-for-like keyword version: recall " + ", ".join(f"{m} {res[m]['holm']['recall_keyword']:.2g}" for m in names) + "; harmless " + ", ".join(f"{m} {res[m]['holm']['harmless_keyword']:.2g}" for m in names) + ".", ""]
L += ["## Question cost", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names), "| Clarification questions per conversation, policy (native count) | " + " | ".join(f"{res[m]['questions_per_conv_policy']:.2f}" for m in names) + " |", "| Confirmation-style agent questions per conversation, baseline (keyword proxy, includes routine confirmations) | " + " | ".join(f"{res[m]['questions_per_conv_baseline_proxy']:.2f}" for m in names) + " |", "", "The two rows are different measures; the baseline proxy is an upper-biased count. The policy's added cost is better read from the harmless-error clarification increase above and the question-cost analysis (Phase 4).", ""]
L += ["## Verification coverage (policy-run dialogues with an extraction; % of consequential errors reached by judge + solver + top-k)", "", "| k | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
for k in ("0", "1", "2", "3", "5"): L.append(f"| {k} | " + " | ".join(ci(res[m]["coverage"][k]) for m in names) + " |")
L += [f"| n | " + " | ".join(str(res[m]['coverage_n']) for m in names) + " |", "", "Coverage = the policy would ask about the injected value; it is not repair. The set differs from the paired set because extraction exists only for policy-run dialogues.", ""]
L += [f"## Analysis B: common subset", "", f"Problems with a verified error in both runs of all three models: {len(common)} (consequential and harmless). Exclusions per model: " + "; ".join(f"{m}: {excl[m]['excluded_by_common_subset']} of {excl[m]['eligible_in_model']}" for m in names) + ".", ""]
L += table(resB, "Analysis B results on the common subset")
L += ["Differences between models are not causal; the common subset only removes the difference in which problems are evaluated.", ""]
(R / "statistical_report.md").write_text("\n".join(L) + "\n")
# forest plot
fig, ax = plt.subplots(figsize=(3.4, 2.3)); y = 0
for lab, rr in (("within-model", res), ("common subset", resB)):
    for m in names:
        t = rr[m]["recall_native"]["abs_improvement"]; ax.errorbar(100 * t[0], y, xerr=[[100 * (t[0] - t[1])], [100 * (t[2] - t[0])]], fmt="o", color={"GPT": "#1f4e79", "Gemini": "#c55a11", "Claude": "#2e7d32"}[m], capsize=2); ax.text(-38, y, f"{m} ({lab})", fontsize=6, va="center"); y -= 1
ax.axvline(0, color="grey", lw=0.8); ax.set_yticks([]); ax.set_xlim(-40, 60); ax.set_xlabel("policy - baseline, % consequential errors asked about (95% CI)", fontsize=6.5); ax.tick_params(labelsize=6.5)
fig.tight_layout(); fig.savefig(R / "forest_recall.pdf"); plt.close(fig)
# ------------------------------------------------------------ Phase 3: error families
FL = ["# Error-family report", "", "Per family and model. 'Total' = injected problems in the dialogue set; 'consequential' = by the evaluator; 'verified' = injected value confirmed in the client text (policy run); detection and miss counts are on the policy-run verified consequential errors; baseline/policy asked and harmless clarification are on the paired sets. Observability labels (direct contradiction / weak / none) exist only for the 30 GPT misses (author-judged); they are NOT human judgments and are not available for Gemini or Claude.", ""]
heat = {}; fam_rows = []
for m in names:
    ext = C.read_ext(m); sel = C.read_ext(m, True)
    for f in C.FAM:
        al = [r for r in D[m].values() if r["family"] == f]; cons = [r for r in al if r["cat"] == "cons"]; vc = [r for r in cons if r["pol"] and r["pol"]["verified"]]
        pc = [r for r in C.paired(D[m]) if r["family"] == f]; ph = [r for r in C.paired(D[m], "harm") if r["family"] == f]
        missed = [r for r in vc if not r["pol"]["pb"]]
        cov3 = [x for x in ext.values() if x["family"] == f and x["label"] == "REQUIRED" and x["verified"] == "True" and x["extracted"] == "True"]
        u3 = sum(x["pb_asked"] == "True" or x["solver"] in ("INFEASIBLE", "UNBOUNDED") or (x["rank"] not in ("", None) and float(x["rank"]) <= 3) for x in cov3)
        row = dict(model=m, family=f, total=len(al), consequential=len(cons), verified_cons=len(vc), paired_cons=len(pc), baseline_asked=sum(r["base"]["lenient"] for r in pc), policy_asked=sum(r["pol"]["pb"] for r in pc), missed_cons=len(missed),
                   paired_harm=len(ph), harm_baseline=sum(r["base"]["lenient"] for r in ph), harm_policy=sum(r["pol"]["pb"] for r in ph), coverage_top3=u3, coverage_n=len(cov3))
        fam_rows.append(row); heat[(m, f)] = (row["policy_asked"] / row["paired_cons"] if row["paired_cons"] else np.nan, u3 / len(cov3) if cov3 else np.nan)
import csv
with open(R / "family_table.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(fam_rows[0])); w.writeheader(); w.writerows(fam_rows)
FL += ["| Model | Family | Total | Conseq. | Verified conseq. | Paired conseq. | Baseline asked | Policy asked | Missed by policy | Paired harmless | Harmless asked base->policy | Coverage top-3 (judge+solver+k=3) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
FL += [f"| {r['model']} | {r['family']} | {r['total']} | {r['consequential']} | {r['verified_cons']} | {r['paired_cons']} | {r['baseline_asked']} | {r['policy_asked']} | {r['missed_cons']} | {r['paired_harm']} | {r['harm_baseline']} -> {r['harm_policy']} | {r['coverage_top3']}/{r['coverage_n']} |" for r in fam_rows]
rk = {m: [heat[(m, f)][0] for f in C.FAM] for m in names}
from itertools import combinations
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
FL += ["", "## Is the same family hard for every model?", "", "Policy recall by family (paired consequential):", "", "| Family | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
FL += [f"| {f} | " + " | ".join("n/a" if np.isnan(heat[(m, f)][0]) else f"{100*heat[(m, f)][0]:.0f}%" for m in names) + " |" for f in C.FAM]
FL += ["", "Spearman rank correlation of family recall (5 families, descriptive only): " + ", ".join(f"{a}-{b}: {spearman(rk[a], rk[b]):.2f}" for a, b in combinations(names, 2)) + ".", "", "Numeric and swap errors are the lowest-recall families for all three models (see table); the ordering of the easier families (direction, sign, unit/scale) varies by model.", ""]
(R / "family_report.md").write_text("\n".join(FL) + "\n")
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.1))
for ax, idx, ttl in ((axs[0], 0, "policy: consequential errors asked about"), (axs[1], 1, "policy + solver + top-3 coverage")):
    M = np.array([[heat[(m, f)][idx] for m in names] for f in C.FAM]); im = ax.imshow(M, vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=7); ax.set_yticks(range(5)); ax.set_yticklabels(C.FAM, fontsize=6.5); ax.set_title(ttl, fontsize=7)
    for i in range(5):
        for j in range(3): ax.text(j, i, "n/a" if np.isnan(M[i, j]) else f"{100*M[i,j]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > .6 else "black")
fig.tight_layout(); fig.savefig(R / "family_heatmap.pdf"); plt.close(fig)
print("done; common n =", len(common))
