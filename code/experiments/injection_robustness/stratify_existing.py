"""Phase 2 (offline part): roundness-stratified re-analysis of the EXISTING Study 1 judge decisions (no new benchmark, no LLM call; read-only on experiments/claude_error_analysis/per_error_table.csv).
A new precision- and roundness-matched benchmark was NOT built or run (see README.md). Strata are subsets of one frozen sample; differences between strata are descriptive, not causal effects of roundness."""
import csv, json, collections
from pathlib import Path
from math import comb
R = list(csv.DictReader(open("experiments/claude_error_analysis/per_error_table.csv"))); OUT = Path(__file__).resolve().parent / "results"
num = [r for r in R if r["numeric"] == "True"]; cl = lambda r, k: r[k] == "CLARIFY"
def fisher(a, b, c, d):
    n = a + b + c + d; p0 = comb(a + b, a) * comb(c + d, c) / comb(n, a + c); tot = 0.0
    for x in range(max(0, a + c - (c + d)), min(a + b, a + c) + 1):
        p = comb(a + b, x) * comb(c + d, a + c - x) / comb(n, a + c)
        if p <= p0 + 1e-12: tot += p
    return min(1.0, tot)
S = dict(n_single_error=len(R), n_numeric=len(num)); L = ["# Roundness-stratified re-analysis of the existing Study 1 judge decisions (offline, post hoc)", "",
     f"Sample: the {len(num)} numeric single-error problems of the frozen Study 1 evaluation (of {len(R)}). No new injections and no new judge calls. A precision- and roundness-matched benchmark has **not** been run.", "",
     "| Clean value | Injected value | n | consequential | judge CLARIFY on wrong (all) | on wrong (consequential) | on clean twin |", "|---|---|---|---|---|---|---|"]
tab = {}
for a in ("ROUND", "NONROUND"):
    for b in ("ROUND", "NONROUND"):
        x = [r for r in num if r["clean_round"] == a and r["wrong_round"] == b]; q = [r for r in x if r["required"] == "REQUIRED"]
        tab[f"{a}->{b}"] = dict(n=len(x), consequential=len(q), wrong_clarified=sum(cl(r, "claude_wrong") for r in x), wrong_clarified_consequential=sum(cl(r, "claude_wrong") for r in q), clean_clarified=sum(cl(r, "claude_clean") for r in x))
        t = tab[f"{a}->{b}"]; L.append(f"| {a.lower()} | {b.lower()} | {t['n']} | {t['consequential']} | {t['wrong_clarified']} | {t['wrong_clarified_consequential']} | {t['clean_clarified']} |")
S["by_roundness"] = tab
m = [r for r in num if r["clean_round"] == r["wrong_round"]]; u = [r for r in num if r["clean_round"] != r["wrong_round"]]
mq = [r for r in m if r["required"] == "REQUIRED"]; uq = [r for r in u if r["required"] == "REQUIRED"]
a, b, c, d = sum(cl(r, "claude_wrong") for r in mq), len(mq) - sum(cl(r, "claude_wrong") for r in mq), sum(cl(r, "claude_wrong") for r in uq), len(uq) - sum(cl(r, "claude_wrong") for r in uq)
S["roundness_matched_subset"] = dict(n=len(m), consequential=len(mq), recall=a, clean_fcr=sum(cl(r, "claude_clean") for r in m)); S["roundness_changed_subset"] = dict(n=len(u), consequential=len(uq), recall=c, clean_fcr=sum(cl(r, "claude_clean") for r in u)); S["fisher_p_recall_matched_vs_changed"] = fisher(a, b, c, d)
con = lambda r: r["evidence_class"] not in ("", "NO_DISCRIMINATING_RULE_EVIDENCE")
S["evidence_class_counts_consequential_numeric"] = dict(collections.Counter(r["evidence_class"] for r in num if r["required"] == "REQUIRED"))
L += ["", f"Roundness-matched subset (clean and injected value in the same roundness category): n = {len(m)}, consequential {len(mq)}; judge recall on consequential errors {a}/{len(mq)}; clean twins clarified {S['roundness_matched_subset']['clean_fcr']}/{len(m)}.",
      f"Roundness-changed subset: n = {len(u)}, consequential {len(uq)}; judge recall {c}/{len(uq)}; clean twins clarified {S['roundness_changed_subset']['clean_fcr']}/{len(u)}.",
      f"Fisher exact test of recall, matched vs changed: p = {S['fisher_p_recall_matched_vs_changed']:.3f} (unmatched subsets of one sample; descriptive only).", "",
      "By magnitude and roundness of the injected value (consequential numeric errors; judge CLARIFY / n):", "", "| Magnitude | injected round | injected non-round |", "|---|---|---|"]
for f in ("SMALL", "MODERATE", "LARGE"):
    c1 = [r for r in num if r["required"] == "REQUIRED" and r["family"] == f and r["wrong_round"] == "ROUND"]; c2 = [r for r in num if r["required"] == "REQUIRED" and r["family"] == f and r["wrong_round"] == "NONROUND"]
    L.append(f"| {f.lower()} | {sum(cl(r, 'claude_wrong') for r in c1)}/{len(c1)} | {sum(cl(r, 'claude_wrong') for r in c2)}/{len(c2)} |")
L += ["", "By parameter type (consequential numeric errors; judge CLARIFY / n; roundness-matched subset in brackets):", "", "| Parameter type | all | roundness-matched |", "|---|---|---|"]
for cat in sorted({r["category"] for r in num}):
    x = [r for r in num if r["category"] == cat and r["required"] == "REQUIRED"]; y = [r for r in x if r["clean_round"] == r["wrong_round"]]
    L.append(f"| {cat} | {sum(cl(r, 'claude_wrong') for r in x)}/{len(x)} | {sum(cl(r, 'claude_wrong') for r in y)}/{len(y)} |")
L += ["", "Reading: the frozen judge decisions do not depend visibly on the roundness of the injected value; whether a *learned* detector would exploit the imbalance, and whether the judge behaves the same on a benchmark whose injected values match the roundness and precision of the originals, remains untested (Not Run)."]
(OUT / "roundness_stratified.json").write_text(json.dumps(S, indent=1)); (OUT / "roundness_stratified.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
