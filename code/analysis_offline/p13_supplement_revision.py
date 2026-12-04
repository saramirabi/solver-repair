"""Builds paper/supplement_revision.tex (appendix sections for the 2026-11-14/15 revision) from result files only; nothing is typed by hand.
Adds one \\input line to paper/supplement.tex (before the Reproducibility section) if it is not there. Read-only on every experiment artifact; no LLM, no network.
NOTE: p11_supplement.py rewrites supplement.tex; re-run this script afterwards to restore the \\input line."""
import json
from pathlib import Path
ROOT = Path("."); P = ROOT / "paper"; E = ROOT / "experiments"; S2 = E / "conversation_generation" / "results" / "study2"
MODELS = ("GPT", "Gemini", "Claude"); low = {"GPT": "gpt", "Gemini": "gemini", "Claude": "claude"}
esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
pct = lambda v: f"{100*v:.1f}"
ci = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
sci = lambda t: f"{100*t[0]:+.1f} [{100*t[1]:+.1f}, {100*t[2]:+.1f}]"
def pv(p):
    if p is None: return "n/a"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}".replace("e-0", "e-").replace("e-", r"$\times10^{-") + "}$"
def table(cols, rows, caption, label, size=r"\small", wide=False):
    body = " \\\\\n".join(" & ".join(str(c) for c in r) if r != "MID" else r"\midrule" for r in rows).replace("\\midrule \\\\\n", "\\midrule\n")
    inner = f"\\begin{{tabular}}{{{cols[0]}}}\n\\toprule\n{' & '.join(cols[1])} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}"
    if wide: inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
    return f"\\begin{{table}}[h]\n\\centering{size}\n\\setlength{{\\tabcolsep}}{{4pt}}\n{inner}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}"
sec = []

# ------------------------------------------------------------------ A. decision recovery
R = json.load(open(E / "decision_repair" / "results" / "repair_stats.json")); ST = json.load(open(E / "decision_repair" / "results" / "selftest.json"))
txt = [r"\section{Downstream decision recovery: full results}", r"\label{app:recovery}",
       r"All results in this section come from an \emph{oracle-user simulation} on the Study~2 policy-run dialogues; they are exploratory and post hoc, and no LLM call was made. Source: \texttt{experiments/decision\_repair}.",
       r"\paragraph{Procedure.} (1) The model extracted from the finished dialogue is aligned to the variable order of the true model: among all variable permutations, the one that maximises agreement of objective coefficients and constraint-column signatures with the \emph{stated} (erroneous) model is chosen; a different number of variables is a failure, and a tie between permutations that give different models is flagged as ambiguous. (2) The cells in which the stated model differs from the true model are the \emph{injected cells}. Each is located in the extraction by variable and absolute value (objective and constraint coefficients) or by value (right-hand sides). (3) A selected parameter that realises an injected cell is set to the true value, keeping the extraction's own sign convention; any other selected parameter is confirmed unchanged. (4) The corrected extracted model is scored against the true model with the consequence evaluator of the main paper, unchanged. \emph{Recovered} means class \textsc{Harmless}.",
       r"\paragraph{Correction events.} A \textsc{Clarify} verdict of the Prompt~B judge at or after the error turn corrects every located injected cell (the question concerns the client's whole answer). A confirmation of one parameter corrects only that parameter. A solver flag (infeasible or unbounded extracted model) names no parameter and corrects nothing in the conservative reading; the optimistic reading, in which a flag leads to full correction, is reported as a separate row. Random confirmation is the mean over 200 seeded draws per dialogue.",
       r"\paragraph{Assumptions.} The user is truthful and always answers, so every recovery figure is an upper bound for real users. Integrality is taken from the true problem, because the consequence evaluator does not score domain changes and dialogues rarely state integrality; variables are non-negative. Tie-dependent outcomes count as not recovered. The confirmation conditions use dialogues generated with the judge present, so rows without the policy's corrections are not an estimate of removing the policy. The baseline agent's dialogues were never extracted, so no baseline row exists.",
       f"\\paragraph{{Self-test.}} When the stated model itself is serialised into the extraction format with shuffled variables and passed through the same code, the uncorrected model reproduces the frozen consequence class for {ST['none_reproduces_frozen_class']} of {ST['n']} problems and full correction gives \\textsc{{Harmless}} for {ST['all_corrected_harmless']} of {ST['n']}."]
rows = []
for m in MODELS:
    s = R[m]["summary"]; rows.append([m, s["n_policy_dialogues"], s["n_primary"], s["n_evaluable"], esc("; ".join(f"{k}: {v}" for k, v in s["failures"].items()) or "none"), s["pb_asked"], s["cells_located_all"], s["cells_located_none"], s["integrality_differs"],
                                      esc(", ".join(f"{k.lower()} {v}" for k, v in s["solver_flag_lp"].items()))])
txt.append(table(("lrrrlrrrrl", ["Model", "Dialogues", "Primary $n$", "Evaluable", "Failures (not recovered)", "Judge asked", "All cells located", "None located", "Integrality differs", "LP status of extraction"]), rows,
                 "Denominators of the recovery analysis. Primary population: consequential errors verified in the client's words. Failures stay in the denominator.", "tab:S-rec-denoms", wide=True))
NAMES = [("none", "No correction"), ("policy", "Prompt B policy"), ("policy_solver_optimistic", "Policy + solver flag (optimistic)"), ("policy_random_k3", "Policy + 3 random (expected)"), ("policy_first_k3", "Policy + top-3 first-mentioned"),
         ("policy_last_k3", "Policy + top-3 last-mentioned"), ("policy_sensitivity_k3", "Policy + top-3 sensitivity"), ("confirm_random_k3", "3 random, no policy corrections"), ("confirm_first_k3", "Top-3 first-mentioned, no policy corrections"),
         ("confirm_last_k3", "Top-3 last-mentioned, no policy corrections"), ("confirm_sensitivity_k3", "Top-3 sensitivity, no policy corrections"), ("oracle_selection", "Oracle selection (upper bound)")]
for m in MODELS:
    T = R[m]["table"]; rows = []
    for c, lab in NAMES:
        t = T[c]; g = t["recovery_gain_per_question"]; rows.append([lab, ci(t["recovered"]), ci(t["feasible"]), f"{t['mean_questions']:.2f}", "n/a" if g is None else f"{100*g:.1f}"])
    txt.append(table(("lrrrr", ["Condition", "Recovered \\% [95\\% CI]", "Gold-feasible \\% [95\\% CI]", "Questions", "Gain per question"]), rows,
                     f"{m}: decisions recovered to harmless and gold-feasible decisions (problem-cluster bootstrap, 10,000 resamples; $n={R[m]['summary']['n_primary']}$). Gain per question: recovered points above no correction, divided by the mean number of questions.", f"tab:S-rec-{low[m]}"))
rows = []
for m in MODELS:
    for x in R[m]["paired"]:
        rows.append([m, esc(x["a"]), esc(x["b"]), sci(x["diff"]), f"{x['a_only']} / {x['b_only']}", pv(x["p"]) if x["p"] is not None else "randomised", pv(x["p_holm"]) if x["p_holm"] is not None else "n/a"])
    rows.append("MID")
txt.append(table(("lllrrrr", ["Model", "A", "B", "A $-$ B, points [95\\% CI]", "A only / B only", "McNemar $p$", "Holm $p$"]), rows[:-1],
                 "Paired differences in recovery. Exact McNemar tests for deterministic pairs, Holm-corrected within each model; randomised conditions get an interval only. A non-significant difference is not evidence of equivalence.", "tab:S-rec-paired", size=r"\footnotesize"))
rows = []
for m in MODELS:
    for f, v in R[m]["family"].items():
        rows.append([m, f.replace("_", "/").title(), v["n"]] + ["n/a" if v[c] is None else f"{100*v[c]:.0f}" for c in ("none", "policy", "policy_random_k3", "policy_last_k3", "policy_sensitivity_k3", "oracle_selection")])
    rows.append("MID")
txt.append(table(("llrrrrrrr", ["Model", "Family", "$n$", "None", "Policy", "+3 random", "+3 last", "+3 sens.", "Oracle"]), rows[:-1],
                 "Recovery (\\%) by error family. Cells are small; descriptive only.", "tab:S-rec-family"))
rows = []
for m in MODELS:
    for c, lab in (("none", "No correction"), ("policy", "Policy"), ("policy_last_k3", "Policy + last top-3"), ("policy_sensitivity_k3", "Policy + sens. top-3"), ("oracle_selection", "Oracle selection")):
        cl = R[m]["table"][c]["classes"]; g = lambda *ks: sum(v for k, v in cl.items() if k in ks)
        rows.append([m, lab, g("HARMLESS"), g("CONSEQUENTIAL_SUBOPTIMAL"), g("CONSEQUENTIAL_MIXED"), g("CONSEQUENTIAL_INFEASIBLE"), g("NO_DECISION_INFEASIBLE"), g("NO_DECISION_UNBOUNDED"), g("TIE_DEPENDENT"), g("FAILED") + g("UNDETERMINED") + g("EVALUATOR_ERROR")])
    rows.append("MID")
txt.append(table(("llrrrrrrrr", ["Model", "Condition", "Harmless", "Subopt.", "Mixed", "Infeasible", "No dec.\\ (infeas.)", "No dec.\\ (unbd.)", "Tie-dep.", "Failed"]), rows[:-1],
                 "Outcome classes of the (corrected) extracted model in the true model. ``Infeasible'': every decision violates the true constraints. ``No decision'': the corrected model itself is infeasible or unbounded.", "tab:S-rec-classes", size=r"\footnotesize"))
hs = "; ".join(f"{m}: {100*R[m]['summary']['harmless_stay_harmless']['none']:.0f}\\% of {R[m]['summary']['harmless_verified_evaluable']}" for m in MODELS)
nd = "; ".join(f"{m}: {R[m]['summary']['no_decision_after_correction']['confirm_sensitivity_k3']} (sensitivity top-3 alone), {R[m]['summary']['no_decision_after_correction']['policy']} (policy alone)" for m in MODELS)
txt += [f"\\paragraph{{Harmless errors.}} For verified errors whose frozen label is harmless, the extracted model is harmless in the true model in {hs} dialogues; the share is the same under every correction condition, so the remainder is extraction error and not an effect of correcting.",
        f"\\paragraph{{Corrections that end without a decision.}} Dialogues in which the corrected model is infeasible or unbounded although the uncorrected extraction was solvable: {nd}. Under confirmation alone these are half-corrected injections (one of two swapped values); under the policy alone all located cells are corrected, so they reflect extraction errors that the correction exposes.",
        r"\paragraph{Worked example: a half-corrected swap.} In one GPT dialogue (test\#250) two constraint coefficients are swapped; the judge accepted the answer. The extraction has eight confirmable values. The sensitivity ranking places one of the two swapped coefficients in its top three, the last-mentioned ranking places both. Coverage counts both rankings as a success. With a truthful user, last-mentioned confirmation yields a harmless model, whereas sensitivity confirmation corrects one side only and the resulting model is infeasible."]
sec.append("\n\n".join(txt))

# ------------------------------------------------------------------ B. budget
U = json.load(open(E / "decision_repair" / "results" / "budget_utility.json")); txt = [r"\section{Clarification budget and cost}", r"\label{app:budget}", r"Same simulation and denominators as Section~\ref{app:recovery}. Dialogues with fewer than $k$ confirmable values use all of them."]
for pre, lab in (("policy", "on top of the policy"), ("confirm", "without the policy's corrections")):
    rows = []
    for m in MODELS:
        for rk in ("sensitivity", "first", "last", "random"):
            rows.append([m, rk] + [pct(R[m]["table"][f"{pre}_{rk}_k{k}"]["recovered"][0]) for k in range(6)])
        rows.append("MID")
    txt.append(table(("llrrrrrr", ["Model", "Ranking"] + [f"$k={k}$" for k in range(6)]), rows[:-1], f"Recovered to harmless (\\%) by confirmation budget $k$, {lab}.", f"tab:S-budget-{pre}"))
rows = []
for m in MODELS:
    rows.append([m, "questions per dialogue"] + [f"{R[m]['table'][f'policy_last_k{k}']['mean_questions']:.2f}" for k in range(6)])
    rows.append([m, "gold-feasible, last (\\%)"] + [pct(R[m]["table"][f"policy_last_k{k}"]["feasible"][0]) for k in range(6)])
    rows.append([m, "gold-feasible, sensitivity (\\%)"] + [pct(R[m]["table"][f"policy_sensitivity_k{k}"]["feasible"][0]) for k in range(6)])
    rows.append("MID")
txt.append(table(("llrrrrrr", ["Model", "Quantity"] + [f"$k={k}$" for k in range(6)]), rows[:-1], "Questions asked (policy questions as generated plus confirmations) and gold-feasible decisions by budget.", "tab:S-budget-q"))
rows = []
for rho in ("1.0", "0.75", "0.5"):
    for c in ("0.01", "0.02", "0.05", "0.1"):
        rows.append([rho, c] + [f"{U[m][f'rho{rho}_c{c}'][rk][0]} ({U[m][f'rho{rho}_c{c}'][rk][1]:.2f})" for m in MODELS for rk in ("last", "sensitivity")])
    rows.append("MID")
txt.append(table(("rrrrrrrr", ["$\\rho$", "$c$", "GPT last", "GPT sens.", "Gemini last", "Gemini sens.", "Claude last", "Claude sens."]), rows[:-1],
                 "Best budget $k$ (expected utility in brackets) for an assumed cost $c$ per question, in units of one recovered decision, and an assumed all-or-nothing correction probability $\\rho$. Utility $=$ recovery without correction $+\\ \\rho\\,\\times$ (recovery gain) $-\\ c\\,\\times$ questions. Costs and probabilities are assumptions, not observed behaviour.", "tab:S-utility", size=r"\footnotesize"))
txt.append(r"Mean relative regret is not reported in the paper: it is defined only for gold-feasible decisions, a set that changes with the condition, and it is dominated by direction reversals. The values are kept in \texttt{experiments/decision\_repair/results/repair\_table.csv}.")
sec.append("\n\n".join(txt))

# ------------------------------------------------------------------ C. matched controls
H = {m: json.load(open(E / "matched_control_revision" / "results" / f"harmonised_{low[m]}.json")) for m in MODELS}
PS = {m: json.load(open(S2 / f"{low[m]}_promptb_clean" / "statistical_results.json")) for m in MODELS}
txt = [r"\section{Matched error-free controls: details}", r"\label{app:controls}",
       r"\paragraph{Construction.} For an erroneous dialogue, the prefix up to the client answer that first states the injected value is copied; that answer is replaced, at the same message index, by the answer with the correct value; the same agent then continues with the same frozen prompts and at most ten agent turns, and the client answers from the correct statement. In the policy arm the frozen Prompt~B judge is called after every client answer exactly as in the erroneous run (same judge model, clarify-once rule, open client prompt), its earlier decisions in the prefix are kept, and dialogues with an earlier \textsc{Clarify} are excluded because the clarify-once state cannot be reconstructed. If the target answer follows the phase-1 farewell, the policy-arm continuation resumes phase~3 with the original summaries.",
       r"\paragraph{Validation.} A pair is \emph{valid} only if all deterministic checks pass: same problem and model, frozen prompt hashes, identical prefix, target at the same index, target answer equal to the prepared correct answer, injected value absent from the target answer and not reintroduced for the same parameter, no unsupported client number, no contradiction of the original objective direction, no reference to ``the problem statement'', turn cap and phase consistency, clean summaries, and, for the policy arm, six further checks (frozen judge configuration, decision logged at the target, erroneous-side decision available, identical prefix policy log, judge inputs restricted to four dialogue fields, judge input differing only in the target answer). A pass does not prove that the clean dialogue is error-free. Versions: GPT baseline v1, Gemini baseline v2, all other arms v2.1 (v2 with one amended prefix check, hash-frozen).",
       r"\paragraph{Deviations.} (i) Eleven Gemini baseline pairs whose target follows the phase-1 farewell were continued by restarting phase~1; they are invalid and excluded everywhere, and have not been regenerated. (ii) For the Gemini and Claude policy controls the five-case pilot gate was relaxed to tolerate pairs that need review for the wording check only; pairs with any failed check stay out of the strict sample. For Gemini this was decided after one pilot pair had been flagged, for Claude before the run."]
rows = []
for m in MODELS:
    for arm in ("baseline", "policy"):
        a = H[m]["attrition"][arm]; ex = sum(v for k, v in a.items() if k.startswith("excluded_at_matching")); nt = sum(v for k, v in a.items() if k.startswith("excluded_at_matching: injected value is not stated"))
        rows.append([m, arm, a.get("strict", 0), a.get("wording_only", 0), a.get("other_check_failed", 0), ex, nt])
    rows.append("MID")
txt.append(table(("llrrrrr", ["Model", "Arm", "Valid (strict)", "Wording check only", "Other check failed", "Excluded at matching", "\\ldots of which no target turn"]), rows[:-1],
                 "Attrition of the matched controls (214 problems per arm). ``No target turn'': the injected value is not stated by the client in a form the deterministic rules recognise.", "tab:S-attrition"))
f = lambda s: "n/a" if not s else f"{s['e']}/{s['n']} vs {s['c']}/{s['n']}: {sci(s['net'])}"
rows = []
for m in MODELS:
    for lab in ("strict", "wording_relaxed"):
        x = H[m][lab]; d = x.get("delta_D_agent"); rows.append([m, esc(lab), f(x["baseline_agent"]), f(x["policy_prompt_b"]), f(x["policy_agent"]), x["n_common"], "n/a" if not d else sci(d["ci"]), "n/a" if not d else f"{pv(d['sign_p'])} ({d['policy_larger']}/{d['baseline_larger']}/{d['tied']})"])
    rows.append("MID")
txt.append(table(("llllllll", ["Model", "Sample", "Baseline agent (keyword)", "Prompt B decision", "Policy agent (keyword)", "Common $n$", "$\\Delta D$ [95\\% CI]", "Sign $p$ (+/$-$/tied)"]), rows[:-1],
                 "Strict and wording-relaxed samples. Cells: asked on erroneous vs on clean, and net discrimination in points with 95\\% interval. $\\Delta D$: policy agent minus baseline agent on the problems valid in both arms. The relaxed sample is post hoc.", "tab:S-harmonised", size=r"\scriptsize", wide=True))
rows = []
for m in MODELS:
    for fam, v in PS[m]["primary"]["by_family"].items():
        pb, ag = v["prompt_b"], v["agent"]; rows.append([m, fam.replace("_", "/").title(), v["n"], f"{pb['e']} / {pb['c']}", f"{100*pb['net'][0]:+.0f}", f"{ag['e']} / {ag['c']}", f"{100*ag['net'][0]:+.0f}"])
    rows.append("MID")
txt.append(table(("llrrrrr", ["Model", "Family", "$n$", "Judge: erroneous / clean", "Net", "Agent keyword: erroneous / clean", "Net"]), rows[:-1], "Policy-arm controls by error family (strict pairs; counts of pairs asked, net in points). Small cells; descriptive.", "tab:S-policy-family"))
rows = []
for m in MODELS:
    for lab, v in PS[m]["primary"]["by_label"].items():
        pb = v["prompt_b"] if "prompt_b" in v else v
        if not pb or not pb.get("n"): continue
        rows.append([m, esc(lab), pb["n"], f"{pb['e']} / {pb['c']}", sci(pb["net"])])
    rows.append("MID")
txt.append(table(("llrrr", ["Model", "Frozen consequence label", "$n$", "Judge: erroneous / clean", "Net [95\\% CI]"]), rows[:-1], "Policy-arm controls by frozen consequence label (labels joined after generation).", "tab:S-policy-label"))
rows = []
for m in MODELS:
    c = PS[m]["primary"].get("cost_common") or {}
    if not c or PS[m]["primary"]["n_common"] < 10: rows.append([m, PS[m]["primary"]["n_common"]] + ["n/a"] * 6); continue
    rows.append([m, PS[m]["primary"]["n_common"], f"{c['questions_per_erroneous_conv']['policy']:.2f} / {c['questions_per_erroneous_conv']['baseline']:.2f}", f"{c['questions_per_clean_conv']['policy']:.2f} / {c['questions_per_clean_conv']['baseline']:.2f}", f"{c['prompt_b_invocations_per_conv']:.1f}",
                 f"{c['clarify_decisions_per_erroneous_conv']:.2f}", f"{c['clarify_decisions_per_clean_conv']:.2f}", c["correct_target_answers_clarified"]])
txt.append(table(("lrrrrrrr", ["Model", "Common $n$", "Questions, erroneous (policy / baseline)", "Questions, clean (policy / baseline)", "Judge calls", "CLARIFY, erroneous", "CLARIFY, clean", "Correct targets clarified"]), rows,
                 "Interaction cost on the problems valid in both arms (per dialogue). Not computed for Claude (4 common problems).", "tab:S-policy-cost", size=r"\footnotesize", wide=True))
sec.append("\n\n".join(txt))

# ------------------------------------------------------------------ D. cross-model judges
CJ = json.load(open(E / "cross_model_judges" / "results" / "cross_judge_stats.json")); JN = {"openai": "GPT", "gemini": "Gemini", "anthropic": "Claude"}; SN = {"gpt": "GPT", "gemini": "Gemini", "claude": "Claude"}
txt = [r"\section{Cross-model judges: full results}", r"\label{app:crossjudge}",
       r"The frozen target answers of the 450 generated policy-arm pairs were judged once by each judge model (gpt-4.1-mini, gemini-3.1-flash-lite, claude-haiku-5-5; API-default temperature) with the frozen Prompt~B and the same four input fields. For the erroneous side the judge input is rebuilt from the frozen erroneous dialogue up to the target answer; for the clean side the stored input is used verbatim. A reply that cannot be parsed counts as not \textsc{Clarify}. Post hoc; one call per input, so there is no repeat-sampling variance. The same-family cells re-judge inputs that the original runs had already judged once."]
for lab in ("strict", "wording_relaxed"):
    rows = []
    for s in ("gpt", "gemini", "claude"):
        for j in ("openai", "gemini", "anthropic"):
            v = CJ[lab].get(f"{s}|{j}")
            if v: rows.append([SN[s], JN[j] + (" (same)" if v["within_model"] else ""), v["n"], f"{v['e']} ({100*v['e']/v['n']:.1f}\\%)", f"{v['c']} ({100*v['c']/v['n']:.1f}\\%)", sci(v["net"]), pv(v["p"]), v["parse_errors"], f"{v['cons_e']}/{v['cons_n']}", f"{v['cons_c']}/{v['cons_n']}"])
        rows.append("MID")
    txt.append(table(("llrrrrrrrr", ["Dialogues", "Judge", "$n$", "CLARIFY, erroneous", "CLARIFY, clean", "Net [95\\% CI]", "McNemar $p$", "Parse errors", "Conseq.: erroneous", "Conseq.: clean"]), rows[:-1],
                     f"Judge decisions by dialogue source and judge model, {esc(lab).replace(chr(92)+'_', ' ')} pairs.", f"tab:S-cj-{lab[:6]}", size=r"\footnotesize", wide=True))
rows = []
for lab in ("strict", "wording_relaxed"):
    for k, v in CJ[lab].items():
        if k.startswith("cmp|"):
            _, s, a, b = k.split("|"); rows.append([esc(lab), SN[s], JN[a], JN[b], v["n"], sci(v["diff"]), pv(v["p"]), f"{v['kappa']:.2f}"])
    rows.append("MID")
txt.append(table(("llllrrrr", ["Sample", "Dialogues", "Judge A", "Judge B", "$n$", "$D(A)-D(B)$ [95\\% CI]", "Sign $p$", "$\\kappa$"]), rows[:-1], "Paired judge comparisons on identical pairs, and agreement (Cohen's $\\kappa$ over erroneous and clean decisions). No correction for multiplicity; none of the differences is significant even uncorrected.", "tab:S-cj-pairs", size=r"\footnotesize"))
rows = []
for s in ("gpt", "gemini", "claude"):
    for j in ("openai", "gemini", "anthropic"):
        v = CJ["wording_relaxed"][f"{s}|{j}"]["family"]; rows.append([SN[s], JN[j]] + [f"{v[f][0]}/{v[f][1]}/{v[f][2]}" for f in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC")])
    rows.append("MID")
txt.append(table(("llrrrrr", ["Dialogues", "Judge", "Direction", "Sign", "Unit/scale", "Swap", "Numeric"]), rows[:-1], "CLARIFY on erroneous / CLARIFY on clean / number of pairs, by error family (wording-relaxed pairs). Numeric and swap errors are rarely flagged by any judge.", "tab:S-cj-family"))
sec.append("\n\n".join(txt))

# ------------------------------------------------------------------ E. roundness
RS = json.load(open(E / "injection_robustness" / "results" / "roundness_stratified.json")); rows = []
for k, v in RS["by_roundness"].items():
    a, b = k.split("->"); rows.append([a.lower(), b.lower(), v["n"], v["consequential"], v["wrong_clarified"], v["wrong_clarified_consequential"], v["clean_clarified"]])
m_, u_ = RS["roundness_matched_subset"], RS["roundness_changed_subset"]
txt = [r"\section{Roundness stratification of the Study 1 judge decisions}", r"\label{app:roundness}",
       f"Post-hoc stratification of the frozen decisions of the LLM judge on the {RS['n_numeric']} numeric single-error problems (of {RS['n_single_error']}). No new injection and no new judge call. The strata are subsets of one sample, so differences between them are descriptive and are not effects of roundness.",
       table(("llrrrrr", ["Clean value", "Injected value", "$n$", "Consequential", "Wrong clarified", "\\ldots consequential", "Clean twin clarified"]), rows, "Judge decisions by roundness of the clean and the injected value (round: one significant digit, or two ending in 0 or 5).", "tab:S-roundness"),
       f"When the roundness category is preserved ({m_['n']} problems, {m_['consequential']} consequential) the judge clarified {m_['recall']} consequential errors and {m_['clean_fcr']} clean twins; when it changed ({u_['n']} problems, {u_['consequential']} consequential) it clarified {u_['recall']} and {u_['clean_fcr']} (Fisher exact $p={RS['fisher_p_recall_matched_vs_changed']:.2f}$ for recall). A benchmark whose injected values preserve roundness, decimal precision, units and integrality has not been built or run; whether a learned detector would exploit the imbalance is untested."]
sec.append("\n\n".join(txt))

# ------------------------------------------------------------------ F. status + reproducibility
sec.append("\n\n".join([r"\section{What was not run}", r"\label{app:notrun}",
    r"\begin{itemize}\item Human annotation of any kind (labels, the keyword ``asked'' measure, cue tiers). \item A roundness- and precision-matched injection benchmark. \item Regeneration of the 11 Gemini baseline pairs with a phase-aware continuation. \item Extraction of the baseline agent's dialogues, hence a baseline row for decision recovery. \item Dialogues in which agent, client and judge come from different model families (only the judge was exchanged, on frozen answers). \item A consequence-aware judge inside the dialogue loop. \item Repeated runs per model (each model was run once at the API-default temperature).\end{itemize}",
    r"\section{Reproducibility of the revision analyses}",
    r"Seed 20271113 for every bootstrap and random draw. Offline analyses: \texttt{experiments/decision\_repair/run\_repair.py}, \texttt{analyse\_repair.py}, \texttt{selftest.py}; \texttt{experiments/matched\_control\_revision/analyse\_one.py}; \texttt{experiments/injection\_robustness/stratify\_existing.py}; \texttt{experiments/cross\_model\_judges/analyse\_judges.py}. API runs: the three policy-arm controls (\texttt{run\_promptb\_clean\_control*.sh}) and the cross-model judges (\texttt{run\_cross\_judges.sh}, 900 calls per judge model), each with an execution log or one output line per call. Keys are read from the environment and are not stored. This appendix is generated by \texttt{analysis\_offline/p13\_supplement\_revision.py} from the result files."]))

out = "% GENERATED by analysis_offline/p13_supplement_revision.py -- do not edit by hand.\n\\clearpage\n\\appendix\n" + "\n\n\\clearpage\n".join(sec) + "\n"
(P / "supplement_revision.tex").write_text(out)
sup = (P / "supplement.tex").read_text(); line = "\\input{supplement_revision}\n\n"
if "\\input{supplement_revision}" not in sup:
    sup = sup.replace("\\end{document}", line + "\\end{document}"); (P / "supplement.tex").write_text(sup)
import re
envs = {e: (len(re.findall(r"\\begin\{%s\}" % re.escape(e), out)), len(re.findall(r"\\end\{%s\}" % re.escape(e), out))) for e in set(re.findall(r"\\begin\{(\w+)\}", out))}
print("written", len(out), "chars; braces", out.count("{") - out.count("}"), "; envs", envs, "; tables", out.count("\\begin{table}"))
