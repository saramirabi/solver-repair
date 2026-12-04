#!/usr/bin/env python3
"""Task I — figures from the actual result files only. Run: python3 -I -B i1_figures.py"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)


def j(n):
    return json.loads((HERE / n).read_text())


def save(fig, n):
    fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{n}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


cov, val, cmp_, covadj = j("model_reconstruction_coverage.json"), j("model_reconstruction_validation.json"), j("comparative_policy_results.json"), j("coverage_adjusted_results.json")
strict = j("strict_v12_results.json")
det = j("detectability_consequence_matrix.json")
rec, cost = j("clarification_recovery_results.json"), j("clarification_cost_sensitivity.json")
SC = "STRICT_V12"

# 1 information / reconstruction coverage
fig, ax = plt.subplots(figsize=(6.5, 3))
labels = ["returned", "complete before\nanswer", "complete with\nclean answer", "optimum = gold\n(complete)"]
for k, (tr, col) in enumerate((("R1", "#4C78A8"), ("R2", "#F58518"))):
    v = [cov[tr]["returned"], cov[tr]["complete_before_answer"], val[tr]["complete_with_clean_answer"], val[tr]["optimal_value_matches_gold_among_complete"]]
    ax.bar([i + k * 0.38 for i in range(4)], v, width=0.38, color=col, label={"R1": "R1 dialogue-only (S1)", "R2": "R2 task-informed (S2)"}[tr])
    for i, x in enumerate(v):
        ax.text(i + k * 0.38, x + 1, str(x), ha="center", fontsize=7)
ax.set_xticks([i + 0.19 for i in range(4)])
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel("conversations (of 100)")
ax.legend(fontsize=7)
ax.set_title("Model reconstruction without Gold IR")
save(fig, "fig1_information_reconstruction_coverage")

# 2 consequence distribution strict v1.2
d = strict["consequence_distribution"]
order = [k for k in ("HARMLESS", "TIE_DEPENDENT", "CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_INFEASIBLE", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED") if d.get(k)]
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.bar(range(len(order)), [d[k] for k in order], color=["#59A14F", "#BAB0AC", "#F28E2B", "#E15759", "#76B7B2", "#76B7B2"][:len(order)])
ax.set_xticks(range(len(order)))
ax.set_xticklabels([k.replace("CONSEQUENTIAL_", "CONS_\n").replace("NO_DECISION_", "NO_DEC_\n") for k in order], fontsize=7)
for i, k in enumerate(order):
    ax.text(i, d[k] + 0.5, str(d[k]), ha="center", fontsize=8)
ax.set_title("Consequence classes, strict v1.2 (n = 90)")
save(fig, "fig2_consequences_strict_v12")

# 3 detectability vs consequence
fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, tr in zip(axs, ("S1", "S2")):
    cells = det[tr]
    cats = ["REQUIRED", "NOT_REQUIRED", "UNRESOLVED"]
    for k, (dd, col) in enumerate((("DETECTABLE", "#4C78A8"), ("UNDETECTABLE", "#BAB0AC"))):
        ax.bar([i + k * 0.38 for i in range(3)], [cells.get(f"{dd}|{c}", 0) for c in cats], width=0.38, color=col, label=dd.lower())
    ax.set_xticks([i + 0.19 for i in range(3)])
    ax.set_xticklabels(["clarification\nrequired", "harmless", "tie"], fontsize=7)
    ax.set_title(f"{tr}: {'dialogue-only' if tr == 'S1' else 'task-informed (counterfactual)'}", fontsize=9)
axs[0].set_ylabel("injected answers (of 100)")
axs[0].legend(fontsize=7)
save(fig, "fig3_detectability_vs_consequence")

# 4 precision-recall (strict, target B)
P = ["B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2", "B4_S1", "B4_S1+B2", "B4_S2", "B4_S2+B2", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE"]
fig, ax = plt.subplots(figsize=(6, 4.3))
for p in P:
    m = cmp_[SC]["B"][p]
    if m["recall"] is not None and m["precision"] is not None:
        ax.scatter(m["recall"], m["precision"], s=20 + 80 * m["coverage"])
        ax.annotate(f"{p} ({m['coverage']:.0%})", (m["recall"], m["precision"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("recall, target B")
ax.set_ylabel("precision (injected + clean)")
ax.set_xlim(-0.05, 1.15)
ax.set_ylim(-0.05, 1.1)
ax.set_title("Precision-recall, strict v1.2 (marker size = coverage)")
save(fig, "fig4_precision_recall_strict")

# 5 coverage vs recall
fig, ax = plt.subplots(figsize=(6, 4))
for p in P:
    m = cmp_[SC]["B"][p]
    ax.scatter(m["coverage"], m["recall"] or 0, s=40)
    ax.annotate(p, (m["coverage"], m["recall"] or 0), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("coverage (share of conditions decided)")
ax.set_ylabel("recall on decided conditions (target B)")
ax.set_title("Coverage vs consequential-error recall (strict v1.2)")
save(fig, "fig5_coverage_vs_recall")

# 6 expected loss vs cost
fig, ax = plt.subplots(figsize=(6, 4))
for p, v in cost[SC].items():
    if p.startswith("_"):
        continue
    xs = [float(k.split("=")[1]) for k in v]
    ax.plot(xs, list(v.values()), marker="o", ms=3, label=p)
ax.set_xlabel("clarification cost c (normalised loss units)")
ax.set_ylabel("mean loss + clarification cost per condition")
ax.set_title("Expected loss vs clarification cost (perfect recovery, strict)")
ax.legend(fontsize=6)
save(fig, "fig6_loss_vs_cost")

# 7 imperfect recovery
fig, ax = plt.subplots(figsize=(6, 4))
for p, v in rec[SC].items():
    rs = [k for k in v if k.startswith("r=")]
    ax.plot([float(k[2:]) for k in rs], [v[k]["mean_total"] for k in rs], marker="o", ms=3, label=p)
ax.set_xlabel("recovery probability r (assumed)")
ax.set_ylabel("mean loss + cost (c = 0.05)")
ax.set_title("Imperfect clarification recovery (strict v1.2; analytical)")
ax.legend(fontsize=6)
save(fig, "fig7_recovery_sensitivity")
print("figures", len(list(FIG.glob("*.png"))))
