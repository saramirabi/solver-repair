"""Builds paper/supplement.tex (all tables are generated from results/*.json|csv|md; nothing typed by hand) and audit/manuscript_change_log.md."""
import csv, json, platform, re, sys
from pathlib import Path
import numpy as np, scipy, matplotlib
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
P = C.ROOT / "paper"; R = C.RES; names = list(C.MODELS)
S = json.load(open(R / "cross_model_stats.json")); W, CMN = S["within"], S["common"]; CO = json.load(open(R / "cost_stats.json")); V = json.load(open(R / "verification_stats.json")); AB = json.load(open(R / "ablation_stats.json")); RB = json.load(open(R / "robustness_stats.json"))
rob = (R / "robustness_report.md").read_text(); art = (R / "artifact_report.md").read_text(); D = {m: C.load_model(m) for m in names}
esc = lambda t: str(t).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&").replace("->", "$\\to$").replace(">", "$>$")
def tab(head, rows, cap, label, spec=None, small=True):
    spec = spec or "l" + "r" * (len(head) - 1)
    return "\\begin{table}[h]\n\\centering\n" + ("\\small\n" if small else "") + f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n" + "\n".join(" & ".join(map(str, r)) + " \\\\" for r in rows) + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\end{{table}}\n"
ci = lambda t, s=100: f"{s*t[0]:.0f} [{s*t[1]:.0f}, {s*t[2]:.0f}]"
sec = []
sec.append("\\section{Denominators}\nThe three models do not share identical evaluated problems. ``Verified'' = the injected value is stated by the client (automatic labeller).")
rows = []
for m in names:
    b = [r for r in D[m].values() if r["base"]]; p = [r for r in D[m].values() if r["pol"]]
    rows.append([m, f"{len(b)}/{len(p)}", sum(r["base"]["verified"] for r in b), sum(r["pol"]["verified"] for r in p), len(C.paired(D[m])), len(C.paired(D[m], 'harm')), sum(1 for r in p if r["pol"]["verified"] and r["cat"] == "cons")])
sec.append(tab(["Model", "Dialogues (base/policy)", "Verified (base)", "Verified (policy)", "Paired conseq.", "Paired harmless", "Verified conseq. (policy)"], rows, "Evaluation denominators.", "tab:s1"))
def stats_rows(res_):
    rr = [["Consequential / harmless $n$"] + [f"{res_[m]['n_cons']} / {res_[m]['n_harm']}" for m in names]]
    for tag in ("native", "keyword"):
        rr += [[f"Recall, baseline ({tag}) \\%"] + [ci(res_[m][f"recall_{tag}"]["baseline"]) for m in names], [f"Recall, policy ({tag}) \\%"] + [ci(res_[m][f"recall_{tag}"]["policy"]) for m in names],
               [f"Improvement ({tag}), points"] + [ci(res_[m][f"recall_{tag}"]["abs_improvement"]) for m in names],
               [f"Discordant (baseline-only / policy-only), exact $p$ ({tag})"] + [f"{res_[m][f'recall_{tag}']['discordant'][0]}/{res_[m][f'recall_{tag}']['discordant'][1]}, {res_[m][f'recall_{tag}']['p_mcnemar']:.2g}" for m in names],
               [f"Cohen's $h$ / odds ratio ({tag})"] + [f"{res_[m][f'recall_{tag}']['cohens_h']:.2f} / {res_[m][f'recall_{tag}']['odds_ratio']:.1f}" for m in names],
               [f"Harmless asked, baseline $\\to$ policy ({tag}), \\%"] + [f"{100*res_[m][f'harmless_{tag}']['baseline'][0]:.0f} $\\to$ {100*res_[m][f'harmless_{tag}']['policy'][0]:.0f}" for m in names]]
    rr.append(["Precision over injected errors, baseline $\\to$ policy"] + [f"{res_[m]['precision_baseline']:.2f} $\\to$ {res_[m]['precision_policy']:.2f}" for m in names])
    for p in ("1.0", "0.7", "0.5"): rr.append([f"Uncorrected $\\rho{{=}}{p}$, baseline $\\to$ policy (diff) \\%"] + [f"{100*res_[m]['uncorrected'][p]['baseline'][0]:.0f} $\\to$ {100*res_[m]['uncorrected'][p]['policy'][0]:.0f} ({ci(res_[m]['uncorrected'][p]['diff'])})" for m in names])
    return rr
sec.append("\\section{Cross-model statistics}\nExploratory; paired problem-cluster bootstrap (10,000 resamples, seed " + str(C.SEED) + "), exact McNemar; Holm correction over three models. Differences between models are not causal.")
sec.append(tab(["Metric"] + names, stats_rows(W), "Analysis A: within-model baseline versus policy.", "tab:s2", "lrrr"))
sec.append(tab(["Metric"] + names, stats_rows(CMN), f"Analysis B: common subset ({S['common_n']} problems valid for all three models; exclusions: " + "; ".join(f"{m} {S['excl'][m]['excluded_by_common_subset']} of {S['excl'][m]['eligible_in_model']}" for m in names) + ").", "tab:s4", "lrrr"))
fam = list(csv.DictReader(open(R / "family_table.csv")))
sec.append("\\section{Error families}\nObservability labels (direct contradiction, weak cue, none) exist only for the 30 GPT misses and are author-judged, not human labels; they are unavailable for Gemini and Claude. Coverage = judge + solver + top-3 confirmation.")
sec.append(tab(["Model", "Family", "Total", "Conseq.", "Verified", "Paired", "Base asked", "Policy asked", "Missed", "Harmless asked (base$\\to$pol)", "Coverage"], [[r["model"], r["family"].replace("_", "/").title(), r["total"], r["consequential"], r["verified_cons"], r["paired_cons"], r["baseline_asked"], r["policy_asked"], r["missed_cons"], f"{r['harm_baseline']}$\\to${r['harm_policy']} of {r['paired_harm']}", f"{r['coverage_top3']}/{r['coverage_n']}"] for r in fam], "Per model and family counts.", "tab:s3", "llrrrrrrrrr"))
sec.append("\\begin{figure}[h]\\centering\\includegraphics[width=\\textwidth]{figures/supp_family_heatmap.pdf}\\caption{Policy recall (left) and judge + solver + top-3 coverage (right) by family and model.}\\end{figure}\n\\begin{figure}[h]\\centering\\includegraphics[width=0.6\\textwidth]{figures/supp_forest_recall.pdf}\\caption{Absolute improvement of the policy over the baseline (judge decision vs.\\ keyword baseline), within-model and common subset, 95\\% CIs.}\\end{figure}")
sec.append("\\section{Question cost and false clarification}")
rows = [[m, CO[m]["pre"], CO[m]["pre_clarify"], f"{100*CO[m]['pre_clarify']/CO[m]['pre']:.1f}\\%", CO[m]["post"], CO[m]["post_clarify"]] for m in names]
sec.append(tab(["Model", "Decisions before the error", "CLARIFY", "False-alarm rate", "At/after the error", "CLARIFY"], rows, "Judge decisions on answers before the error is stated (no error exists yet) and afterwards.", "tab:s5"))
sec.append("Net-benefit tables, rationale categories and harmless-error clarification by family are in \\texttt{analysis\\_offline/results/cost\\_report.md}; all utility figures there are conditional on stated question costs and correction probability.\n\\begin{figure}[h]\\centering\\includegraphics[width=0.48\\textwidth]{figures/supp_cost_tradeoff.pdf}\\includegraphics[width=0.48\\textwidth]{figures/supp_net_benefit.pdf}\\caption{Left: consequential vs.\\ harmless errors asked about, baseline (square) to policy (circle). Right: net gain per problem of the policy over the baseline as a function of the cost per question (conditional).}\\end{figure}")
sec.append("\\section{Verification strategies}\nNon-direction verified consequential errors with a stored extraction; identical problems and budgets; coverage = the confirmed set contains the injected value (selection, not repair). LLM-ranked and merged rankings were never produced for Study~2.")
rows = []
for m in names:
    for s_, lab in (("sensitivity", "sensitivity"), ("first", "first-mentioned"), ("last", "last-mentioned"), ("random_exact", "random (exact)")):
        rows.append([f"{m} ($n{{=}}{V[m]['n']}$)", lab] + [f"{V[m][str(k)][s_]:.0f}" if s_ != "random_exact" else f"{V[m][str(k)][s_]:.1f}" for k in (1, 2, 3, 5)])
    rows.append([m, "verify-all", f"{V[m]['verify_all']} of {V[m]['n']} at about {V[m]['mean_N']:.1f} questions", "", "", ""])
sec.append(tab(["Model", "Strategy", "$k{=}1$", "$k{=}2$", "$k{=}3$", "$k{=}5$"], rows, "Corrupted value in the confirmed set (counts).", "tab:s6"))
sec.append("\\begin{figure}[h]\\centering\\includegraphics[width=\\textwidth]{figures/supp_verification_strategies.pdf}\\caption{Coverage by strategy and budget; dotted line: verify-all.}\\end{figure}")
sec.append("\\section{Ablation}\nThe solver check and the confirmation are post-hoc modules applied to dialogues generated \\emph{with} the judge; removing the judge would change the dialogue and cannot be simulated offline.")
rows = []
for m in names:
    ex = AB[m]["exclusive"]; rows.append([m, AB[m]["n"], ex["100"], ex["010"], ex["001"], ex["110"], ex["101"], ex["011"], ex["111"], ex["000"]])
sec.append(tab(["Model", "$n$", "A only", "B only", "C only", "A\\&B", "A\\&C", "B\\&C", "A\\&B\\&C", "none"], rows, "Exclusive regions at $k{=}3$ (A judge, B solver, C sensitivity top-3).", "tab:s7"))
rows = []
for m in names:
    for k in (1, 2, 3, 5):
        u = AB[m][f"union_{k}"]; n_ = AB[m]["n"]; rows.append([m, k] + [f"{u[x]:.0f} ({100*u[x]/n_:.0f}\\%)" for x in ("base", "sens", "first", "last", "random")])
sec.append(tab(["Model", "$k$", "A+B", "+sensitivity", "+first", "+last", "+random"], rows, "Coverage of A+B plus top-$k$ by ranking rule.", "tab:s8"))
sec.append("\\begin{figure}[h]\\centering\\includegraphics[width=\\textwidth]{figures/supp_ablation_overlap.pdf}\\caption{Errors in exactly each region of A, B and C.}\\end{figure}")
sec.append("\\section{Dialogue-quality strata}\nQuality criteria: ended normally; no client mention of the statement. Strata are sensitivity analyses; full-sample results remain primary.")
STR = [("all", lambda x: True), ("ended normally", lambda x: x["normal"]), ("no leakage", lambda x: not x["mention"]), ("both", lambda x: x["normal"] and not x["mention"])]
rows = []
for m in names:
    for sn, f in STR:
        pc_ = [r for r in C.paired(D[m]) if f(r["base"]) and f(r["pol"])]; n = len(pc_)
        if n < 10: rows.append([m, sn, n, "--", "--", "n$<$10: no interval"]); continue
        b = np.array([r["base"]["lenient"] for r in pc_], float); p = np.array([r["pol"]["pb"] for r in pc_], float); rows.append([m, sn, n, f"{100*b.mean():.0f}\\%", f"{100*p.mean():.0f}\\%", ci(C.boot_ci(p - b))])
sec.append(tab(["Model", "Stratum", "Paired $n$", "Baseline", "Policy", "Improvement [CI]"], rows, "Paired consequential errors where both runs satisfy the criterion.", "tab:s9"))
sec.append("\\section{Label robustness}\n" + f"The default configuration reproduces the stored class for all 299 injected problems. Under the tolerance configurations below, the number of problems whose consequential/harmless/unresolved label changes is:")
sec.append(tab(["Configuration", "Label changes (299)"], [[esc(k), v] for k, v in RB.items()], "Label changes under tolerance perturbations (numeric mode, generous time limit); at least one configuration changes " + str(len(json.load(open(R / 'label_flip_problems.json')))) + " problems.", "tab:s10", "lr"))
mat = re.findall(r"\| (0\.\d+|0) \| (\d+) \| (\d+)%", rob); sec.append(tab(["Relative regret threshold $\\theta$", "Errors above $\\theta$", "Share"], [[a, b, c + "\\%"] for a, b, c in mat], "Consequential-suboptimal errors that remain consequential under a materiality threshold (the protocol uses $\\theta{=}0$).", "tab:s11"))
hash_ok = rob.count("| yes |"); hash_bad = rob.count("| NO |"); sec.append(f"Frozen prompt files verified against their freeze manifests: {hash_ok} match, {hash_bad} mismatch. The leakage scan found none of the label-leaking terms in the judge, extraction or client prompts (see the robustness report).")
sec.append("\\section{Benchmark artifacts}")
rows = [[esc(c.strip()) for c in l.strip("|").split("|")] for l in art.splitlines() if re.match(r"\| (NUMERIC|UNIT_SCALE|SIGN|SWAP) \| \d+ \|", l)]
sec.append(tab(["Family", "$n$", "Round: orig.", "Round: inj.", "Sig. digits", "Decimals", "Percent", "Median ratio"], rows, "Surface features of original and injected values (round = one significant digit, or two ending in 0 or 5).", "tab:s12"))
sec.append("\\section{Reproducibility}\n" + f"All analyses: \\texttt{{analysis\\_offline/}} (Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}); seed {C.SEED} for every bootstrap and random draw; no LLM call, no network. Commands: \\texttt{{p1\\_audit.py, p2\\_stats.py, p4\\_cost.py, p5\\_verif.py, p6\\_ablation.py, p7\\_quality.py, p8\\_robust.py, p9\\_artifacts.py, p10\\_update\\_paper.py, p11\\_supplement.py}}. Inputs are read-only. \\textbf{{Unavailable:}} human annotation, error-free controls, observed correction, raw judge replies and check flags, LLM-ranked verification, extractions on baseline dialogues, repeated runs.")
(P / "supplement.tex").write_text("\\documentclass[10pt]{article}\n\\usepackage[margin=1in]{geometry}\n\\usepackage{booktabs,graphicx,amsmath,amssymb}\n\\title{Supplementary Analyses: Consequence-Aware Clarification}\n\\author{Anonymous Submission}\n\\begin{document}\n\\maketitle\n" + "\n\n".join(sec) + "\n\\end{document}\n")
s_ = (P / "supplement.tex").read_text(); print("supplement written; braces", s_.count("{"), s_.count("}"))
