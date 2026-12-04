#!/usr/bin/env python3
"""Figures for the independent evaluation (PNG + PDF) from final_evaluation_results_300.json only.
Run: python3 -I -B z_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GRAY, INK = "#9a9a94", "#2b2b28"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
R = json.loads((HERE / "final_evaluation_results_300.json").read_text())
POLS = [p for p in ["B0", "B1", "B2", "CLAUDE", "B4-S1", "B4-S1+B2", "B5-H", "B6-E", "B6-EC", "B6-H", "B6-E-v2", "B6-EC-v2", "B6-H-v2"] if p in R["per_policy"]]


def save(fig, n):
    fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{n}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# 1 primary + Holm family: forest plot of paired net-discrimination differences
rows = [("B6-E-v2 vs B2 (PRIMARY)", R["primary"])] + [(k, v) for k, v in R["holm_family"].items()]
fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(rows) + 1))
for i, (k, v) in enumerate(rows):
    col = C[0] if i == 0 else GRAY
    ax.plot(v["ci95"], [i, i], color=col, lw=2)
    ax.plot(v["mean_difference"], i, "o", color=col, ms=5)
    lab = f"p={v['exact_two_sided_p']:.3f}" + (f", Holm {v['holm_adjusted_p']:.3f}" if "holm_adjusted_p" in v else "")
    ax.text(max(v["ci95"][1], v["mean_difference"]) + 0.02, i, lab, va="center", fontsize=6.5, color=INK)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlabel("difference in paired net discrimination D (95% problem-cluster bootstrap CI)")
ax.set_title("Primary and Holm-family comparisons (strict v1.2)", loc="left")
save(fig, "fig1_primary_forest")

# 2 recall vs clean FCR with CIs
fig, ax = plt.subplots(figsize=(6, 4.2))
for p in POLS:
    m, ci = R["per_policy"][p], R["bootstrap_ci_strict"][p]
    if m["recall"] is None:
        continue
    col = C[0] if p.endswith("v2") else (C[1] if p == "CLAUDE" else GRAY)
    ax.errorbar(m["clean_fcr"], m["recall"], xerr=[[m["clean_fcr"] - ci["clean_fcr"][0]], [ci["clean_fcr"][1] - m["clean_fcr"]]] if ci["clean_fcr"] else None,
                yerr=[[m["recall"] - ci["recall"][0]], [ci["recall"][1] - m["recall"]]] if ci["recall"] else None, fmt="o", color=col, ms=4, elinewidth=0.8, capsize=0)
    ax.annotate(p, (m["clean_fcr"], m["recall"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
ax.set_xlabel("clean false-clarification rate")
ax.set_ylabel("recall of clarification-required errors")
ax.set_xlim(-0.03, 1.05)
ax.set_ylim(-0.03, 1.05)
ax.set_title("Recall vs false clarification, independent sample (strict v1.2)", loc="left")
save(fig, "fig2_recall_vs_fcr")

# 3 decision curve
fig, ax = plt.subplots(figsize=(6, 3.8))
for i, p in enumerate([q for q in ["B0", "B1", "B2", "CLAUDE", "B5-H", "B6-H", "B6-E-v2"] if q in POLS]):
    v = R["decision_curve"][p]
    xs = [float(k.split("=")[1]) for k in v]
    ax.plot(xs, list(v.values()), marker="o", ms=3, lw=1.8, label=p, color=[GRAY, INK, "#7d7d78", C[1], C[3], C[2], C[0]][i])
ax.set_xscale("log")
ax.set_xlabel("λ = cost of a needless clarification relative to catching a consequential error")
ax.set_ylabel("net benefit per problem (TP − λ·FP)/n")
ax.axhline(0, color=GRAY, lw=0.6)
ax.legend(frameon=False, fontsize=7)
ax.set_title("Decision curve (strict v1.2)", loc="left")
save(fig, "fig3_decision_curve")

# 4 utility vs cost at r = 0.75
g = R["utility_grid_strict"]
fig, ax = plt.subplots(figsize=(6, 3.8))
for i, p in enumerate([q for q in ["B0", "B1", "B2", "CLAUDE", "B5-H", "B6-H", "B6-E-v2"] if q in POLS]):
    ks = [k for k in g[p] if k.startswith("r=0.75,")]
    ax.plot([float(k.split("c=")[1]) for k in ks], [g[p][k] for k in ks], marker="o", ms=3, lw=1.8, label=p, color=[GRAY, INK, "#7d7d78", C[1], C[3], C[2], C[0]][i])
ax.set_xlabel("cost per question c")
ax.set_ylabel("mean loss + question cost (r = 0.75)")
ax.legend(frameon=False, fontsize=7)
ax.set_title("Model-based utility vs question cost (assumed recovery r = 0.75)", loc="left")
save(fig, "fig4_utility_vs_cost")

# 5 recall by category
cats = list(R["by_category_strict"])
show = [p for p in ["B2", "CLAUDE", "B5-H", "B6-H", "B6-E-v2"] if p in POLS]
fig, ax = plt.subplots(figsize=(7, 3))
w = 0.8 / len(show)
for j, p in enumerate(show):
    ax.bar([i + j * w for i in range(len(cats))], [R["by_category_strict"][c][p]["recall"] or 0 for c in cats], width=w, color=([GRAY, C[1], C[3], C[2], C[0]])[j], label=p, edgecolor="white")
ax.set_xticks([i + 0.4 - w / 2 for i in range(len(cats))], [c.replace("_", "\n").lower() + f"\n(n={R['by_category_strict'][c]['B2']['n_required']})" for c in cats], fontsize=6.5)
ax.set_ylabel("recall")
ax.legend(frameon=False, ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig5_recall_by_category")

# 6 paired agreement
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.bar(range(len(POLS)), [R["per_policy"][p]["paired"]["same_action_rate"] for p in POLS], color=[C[0] if p.endswith("v2") else GRAY for p in POLS])
ax.set_xticks(range(len(POLS)), POLS, rotation=35, fontsize=7)
ax.set_ylabel("share of problems with identical action\non clean and injected answers")
ax.set_ylim(0, 1.05)
save(fig, "fig6_paired_agreement")
print("figures", len(list(FIG.glob("*.png"))))
