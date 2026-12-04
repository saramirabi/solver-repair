"""Phase 1 / 5 / 6 analysis of outputs/repair_cases_<model>.jsonl (no LLM, no network). Writes results/*.json|md|csv and plots.
PRIMARY population per model: policy-run dialogues whose injected error is CONSEQUENTIAL (frozen label REQUIRED) and verified in the client's words.
Intention-to-treat: every such dialogue stays in the denominator; extraction/mapping/evaluator failures count as NOT recovered and are listed.
Recovery = the decisions of the (corrected) extracted model are HARMLESS in the gold model (existing set-valued evaluator). ORACLE-USER simulation; exploratory, post hoc."""
import csv, json, sys, collections
from math import comb
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; RES = HERE / "results"; RES.mkdir(exist_ok=True)
MODELS = ["GPT", "Gemini", "Claude"]; KS = (0, 1, 2, 3, 4, 5); RANK = ("sensitivity", "first", "last", "random"); SEED = 20271113; NB = 10000
def load(m): return [json.loads(x) for x in open(OUT / f"repair_cases_{m}.jsonl")]
def rec(r, c):                       # P(recovered) for a case under condition c (failures -> 0)
    if r["failure"]: return 0.0
    v = r["cond"][c]; return v["p_harmless"] if "p_harmless" in v else float(v["cls"] == "HARMLESS")
def feas(r, c):
    if r["failure"]: return 0.0
    v = r["cond"][c]; return v["p_feasible"] if "p_feasible" in v else float(v["profile"] == "ALL_FEASIBLE")
def regret(r, c):
    if r["failure"]: return None
    v = r["cond"][c]; return v.get("mean_rel_regret") if "p_harmless" in v else v["rel_regret"]
def boot(x, seed=SEED):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); idx = rng.integers(0, len(x), (NB, len(x))); b = x[idx].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def mcnemar(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); m = 0
    for r, i in enumerate(o): m = max(m, min(1.0, (len(ps) - r) * ps[i])); out[i] = m
    return out
def questions(r, c):                  # questions asked under a condition (policy questions as generated + confirmations, capped by the number of confirmable parameters)
    pol = r["policy_questions"] if c.startswith("policy") else 0
    k = int(c.rsplit("_k", 1)[1]) if "_k" in c else 0
    if c == "oracle_selection": return 1
    return pol + min(k, r.get("n_confirmable", k))

R = {}; L = ["# Downstream decision recovery (oracle-user simulation)", "",
             "Exploratory and post hoc. A truthful simulated user corrects a value only when the selected parameter realises the injected error; the corrected *extracted* model is solved and scored against the gold model with the existing set-valued consequence evaluator. This is not observed user behaviour. Coverage is not repair: the tables below report repair.",
             "Confirmation conditions are applied to dialogues generated with the Prompt B judge present; `confirm_*` rows are therefore not a causal estimate of removing the policy. The baseline agent's dialogues were never extracted, so no baseline row can be computed on this track (blocked: needs extraction calls).", ""]
for m in MODELS:
    rows = load(m); prim = [r for r in rows if r["label"] == "REQUIRED" and r["verified"]]; n = len(prim); fails = collections.Counter(r["failure"].split(":")[0] for r in prim if r["failure"])
    ev = [r for r in prim if not r["failure"]]
    S = dict(n_policy_dialogues=len(rows), n_primary=n, failures=dict(fails), n_evaluable=len(ev), map_status=dict(collections.Counter(r.get("map_status") for r in ev)),
             integrality_differs=sum(bool(r.get("integrality_differs")) for r in ev), cells_located_all=sum(r["n_located_cells"] == r["n_cells"] for r in ev), cells_located_none=sum(r["n_located_cells"] == 0 for r in ev),
             stated_model_class_matches_label=sum(r["stated_model"]["cls"] == r["gold_class"] for r in ev), solver_flag_lp=dict(collections.Counter(r["solver_status_lp"] for r in ev)), pb_asked=sum(r["pb"] for r in prim))
    conds = ["none", "policy", "policy_solver_optimistic", "oracle_selection"] + [f"{p}_{rk}_k{k}" for p in ("confirm", "policy") for rk in RANK for k in KS]
    T = {}
    for c in conds:
        x = [rec(r, c) for r in prim]; f = [feas(r, c) for r in prim]; rg = [regret(r, c) for r in ev]; rgd = [v for v in rg if v is not None]; q = [questions(r, c) for r in prim]
        cls = collections.Counter(("FAILED" if r["failure"] else r["cond"][c].get("cls", "RANDOMISED")) for r in prim)
        T[c] = dict(recovered=boot(x), feasible=boot(f), mean_rel_regret_defined=float(np.mean(rgd)) if rgd else None, n_regret_defined=len(rgd), mean_questions=float(np.mean(q)), classes=dict(cls))
    base = T["none"]["recovered"][0]
    for c in conds: T[c]["recovery_gain_per_question"] = (T[c]["recovered"][0] - base) / T[c]["mean_questions"] if T[c]["mean_questions"] else None
    # paired comparisons at k=3 on top of the policy (Holm within the model)
    cmp = [("policy_sensitivity_k3", "policy"), ("policy_sensitivity_k3", "policy_last_k3"), ("policy_sensitivity_k3", "policy_first_k3"), ("policy_sensitivity_k3", "policy_random_k3"), ("policy", "none"), ("oracle_selection", "policy_sensitivity_k3")]
    P = []
    for a, b in cmp:
        d = [rec(r, a) - rec(r, b) for r in prim]; ci = boot(d); det = all(v in (-1.0, 0.0, 1.0) for v in d)
        P.append(dict(a=a, b=b, diff=ci, a_only=sum(v > 0 for v in d), b_only=sum(v < 0 for v in d), p=mcnemar(sum(v == 1 for v in d), sum(v == -1 for v in d)) if det else None))
    ps = [x["p"] for x in P if x["p"] is not None]; hp = iter(holm(ps))
    for x in P: x["p_holm"] = next(hp) if x["p"] is not None else None
    # by family, key conditions
    fam = {}
    for f_ in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"):
        sub = [r for r in prim if r["family"] == f_]
        fam[f_] = dict(n=len(sub), **{c: float(np.mean([rec(r, c) for r in sub])) if sub else None for c in ("none", "policy", "policy_sensitivity_k3", "policy_last_k3", "policy_random_k3", "oracle_selection")})
    # harmless-labelled verified errors: does correction ever break a harmless model?
    harm = [r for r in rows if r["label"] == "NOT_REQUIRED" and r["verified"] and not r["failure"]]
    S["harmless_verified_evaluable"] = len(harm); S["harmless_stay_harmless"] = {c: float(np.mean([rec(r, c) for r in harm])) if harm else None for c in ("none", "policy", "policy_sensitivity_k3", "oracle_selection")}
    # partial corrections that end in NO_DECISION (e.g. half-corrected swaps)
    S["no_decision_after_correction"] = {c: sum((not r["failure"]) and str(r["cond"][c].get("cls", "")).startswith("NO_DECISION") and not str(r["cond"]["none"]["cls"]).startswith("NO_DECISION") for r in prim) for c in ("policy", "policy_sensitivity_k3", "policy_last_k3", "confirm_sensitivity_k3")}
    R[m] = dict(summary=S, table=T, paired=P, family=fam)
    pc = lambda v: f"{100*v[0]:.1f}% [{100*v[1]:.1f}, {100*v[2]:.1f}]"
    L += [f"## {m}", "", f"- Policy-run dialogues: {len(rows)}; primary population (consequential, verified): **{n}**; evaluable after extraction and mapping: {len(ev)}; failures (kept in the denominator as not recovered): {dict(fails) or 'none'}.",
          f"- Mapping status (evaluable): {S['map_status']}; all injected cells located in the extraction: {S['cells_located_all']}, none located: {S['cells_located_none']}; extracted integrality differs from gold (gold integrality used): {S['integrality_differs']}.",
          f"- Prompt B asked about the error (judge CLARIFY at or after the error turn): {S['pb_asked']}/{n}. LP status of the extracted model: {S['solver_flag_lp']}.", "",
          "| Condition | Recovered to HARMLESS [95% CI] | Gold-feasible decision | Mean rel. regret (where defined; n) | Questions / dialogue | Recovery gain per question |", "|---|---|---|---|---|---|"]
    show = ["none", "policy", "policy_solver_optimistic", "policy_random_k3", "policy_first_k3", "policy_last_k3", "policy_sensitivity_k3", "confirm_random_k3", "confirm_first_k3", "confirm_last_k3", "confirm_sensitivity_k3", "oracle_selection"]
    nm = {"none": "No correction (extracted model as is)", "policy": "Prompt B policy", "policy_solver_optimistic": "Prompt B + solver flag (optimistic: a flag leads to full correction)", "oracle_selection": "Oracle parameter selection (upper bound, not deployable)"}
    for c in show:
        t = T[c]; lab = nm.get(c) or (("Prompt B + " if c.startswith("policy") else "No policy questions + ") + c.split("_")[1] + " top-3 confirmation")
        g = t["recovery_gain_per_question"]; mr = t["mean_rel_regret_defined"]
        L.append(f"| {lab} | {pc(t['recovered'])} | {pc(t['feasible'])} | {'n/a' if mr is None else f'{mr:.3f}'} ({t['n_regret_defined']}) | {t['mean_questions']:.2f} | {'n/a' if g is None else f'{100*g:.1f} pts'} |")
    L += ["", "Paired differences in recovery (problem-cluster bootstrap, 10,000 resamples; exact McNemar where both conditions are deterministic; Holm within the model):", "", "| A | B | A minus B (points) [95% CI] | A only / B only | p | Holm p |", "|---|---|---|---|---|---|"]
    for x in P: L.append(f"| {x['a']} | {x['b']} | {100*x['diff'][0]:+.1f} [{100*x['diff'][1]:+.1f}, {100*x['diff'][2]:+.1f}] | {x['a_only']} / {x['b_only']} | {'n/a (randomised)' if x['p'] is None else f'{x[chr(112)]:.3g}'} | {'n/a' if x['p_holm'] is None else f'{x[chr(112)+chr(95)+chr(104)+chr(111)+chr(108)+chr(109)]:.3g}'} |")
    L += ["", "Recovery by error family (share recovered):", "", "| Family | n | none | policy | policy + sens. top-3 | policy + last top-3 | policy + random top-3 | oracle selection |", "|---|---|---|---|---|---|---|---|"]
    for f_, v in fam.items(): L.append(f"| {f_} | {v['n']} | " + " | ".join("n/a" if v[c] is None else f"{100*v[c]:.0f}%" for c in ("none", "policy", "policy_sensitivity_k3", "policy_last_k3", "policy_random_k3", "oracle_selection")) + " |")
    L += ["", f"Outcome classes, policy + sensitivity top-3: {T['policy_sensitivity_k3']['classes']}", f"Outcome classes, no correction: {T['none']['classes']}", f"Outcome classes, oracle selection: {T['oracle_selection']['classes']}",
          f"Corrections that end in an infeasible or unbounded model although the uncorrected one was solvable (e.g. one of two swapped values corrected): {S['no_decision_after_correction']}.",
          f"Harmless verified errors (n={S['harmless_verified_evaluable']}), share HARMLESS after each condition: {S['harmless_stay_harmless']}.", ""]
(RES / "repair_stats.json").write_text(json.dumps(R, indent=1)); (RES / "repair_report.md").write_text("\n".join(L) + "\n")
# budget curves (Phase 6)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
col = {"sensitivity": "#2f5d7c", "first": "#8a8a8a", "last": "#c98a2b", "random": "#b5483a"}
fig, ax = plt.subplots(2, 3, figsize=(6.9, 3.9), sharex=True)
for j, m in enumerate(MODELS):
    T = R[m]["table"]
    for rk in RANK:
        ax[0, j].plot(KS, [100 * T[f"policy_{rk}_k{k}"]["recovered"][0] for k in KS], "-o", ms=2.5, lw=1, color=col[rk], label=rk)
        ax[0, j].plot(KS, [100 * T[f"confirm_{rk}_k{k}"]["recovered"][0] for k in KS], ":", lw=1, color=col[rk])
        ax[1, j].plot(KS, [T[f"policy_{rk}_k{k}"]["mean_rel_regret_defined"] for k in KS], "-o", ms=2.5, lw=1, color=col[rk])
    ax[0, j].axhline(100 * T["oracle_selection"]["recovered"][0], color="k", lw=.6, ls="--"); ax[0, j].set_title(f"{m} (n={R[m]['summary']['n_primary']})", fontsize=8); ax[0, j].set_ylim(0, 100); ax[1, j].set_xlabel("confirmed values k")
ax[0, 0].set_ylabel("recovered to harmless (%)"); ax[1, 0].set_ylabel("mean rel. regret\n(feasible cases)"); ax[0, 0].legend(frameon=False, fontsize=6.5, ncol=2, loc="lower right")
plt.tight_layout(); fig.savefig(RES / "fig_recovery_vs_budget.pdf"); fig.savefig(RES / "fig_recovery_vs_budget.png", dpi=150)
# cost-adjusted utility (assumed question cost c and all-or-nothing correction probability rho; NOT observed behaviour)
U = {}; LU = ["# Clarification budget and cost (assumed costs; oracle-user simulation)", "", "Expected utility per dialogue = none + rho x (recovery(condition) - none) - c x questions, with an assumed per-question cost c (in units of one recovered decision) and an assumed all-or-nothing correction probability rho. These are assumptions, not observed user behaviour.", ""]
for m in MODELS:
    T = R[m]["table"]; U[m] = {}; LU += [f"## {m}", "", "Recovery (%) and marginal recovery per extra confirmation, policy + sensitivity / last / random / first:", "", "| k | sens. | marg. | last | marg. | random | marg. | first | marg. | questions (sens.) | unneeded confirmations upper bound |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in KS:
        cells = []
        for rk in ("sensitivity", "last", "random", "first"):
            v = 100 * T[f"policy_{rk}_k{k}"]["recovered"][0]; pv = 100 * T[f"policy_{rk}_k{k-1}"]["recovered"][0] if k else None; cells += [f"{v:.1f}", "" if pv is None else f"{v-pv:+.1f}"]
        LU.append(f"| {k} | " + " | ".join(cells) + f" | {T[f'policy_sensitivity_k{k}']['mean_questions']:.2f} | {max(0, k-1)} of {k} |" if k else f"| 0 | " + " | ".join(cells) + f" | {T['policy_sensitivity_k0']['mean_questions']:.2f} | 0 |")
    LU += ["", "Best budget k by assumed cost c and correction probability rho (policy + last-mentioned / sensitivity):", "", "| rho | c | best k (last) | utility | best k (sensitivity) | utility |", "|---|---|---|---|---|---|"]
    for rho in (1.0, 0.75, 0.5):
        for c in (0.01, 0.02, 0.05, 0.10):
            best = {}
            for rk in ("last", "sensitivity"):
                us = [T["none"]["recovered"][0] + rho * (T[f"policy_{rk}_k{k}"]["recovered"][0] - T["none"]["recovered"][0]) - c * T[f"policy_{rk}_k{k}"]["mean_questions"] for k in KS]; best[rk] = (int(np.argmax(us)), float(max(us)))
            U[m][f"rho{rho}_c{c}"] = best; LU.append(f"| {rho} | {c} | {best['last'][0]} | {best['last'][1]:.3f} | {best['sensitivity'][0]} | {best['sensitivity'][1]:.3f} |")
    LU.append("")
(RES / "budget_report.md").write_text("\n".join(LU) + "\n"); (RES / "budget_utility.json").write_text(json.dumps(U, indent=1))
with open(RES / "repair_table.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "condition", "recovered", "ci_lo", "ci_hi", "feasible", "mean_rel_regret_defined", "n_regret_defined", "mean_questions"])
    for m in MODELS:
        for c, t in R[m]["table"].items(): w.writerow([m, c, *[round(v, 4) for v in t["recovered"]], round(t["feasible"][0], 4), t["mean_rel_regret_defined"], t["n_regret_defined"], round(t["mean_questions"], 3)])
print((RES / "repair_report.md").read_text()[:6000])
