#!/usr/bin/env python3
"""Section 17 — publication figures (PDF + PNG) from task6_results.json only. Run: python3 -I -B t6_figures.py"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
R = json.loads((HERE / "task6_results.json").read_text())
POLS = ["B0", "B1", "B2", "CLAUDE", "B4-S1", "B4-S1+B2", "B5-H", "B6-E", "B6-EC", "B6-H", "B6-E-v2", "B6-EC-v2", "B6-H-v2"]
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GRAY, INK = "#9a9a94", "#2b2b28"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})


def col(p):
    return C[0] if p.endswith("v2") else (C[1] if p == "CLAUDE" else (C[2] if p.startswith("B6") else GRAY))


def save(fig, n):
    fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{n}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


m, ci = R["metrics_strict"], R["ci_strict"]
OFF = {"B6-EC-v2": (5, -9), "B6-H-v2": (-5, 6), "B4-S1": (5, -9), "B0": (5, 4), "B6-EC": (5, -9)}


def scatter(xk, yk, n, xl, yl, title):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    pts = []
    for p in POLS:
        x, y = m[p][xk], m[p][yk]
        if x is None or y is None:
            continue
        cx, cy = ci[p].get(xk), ci[p].get(yk)
        ax.errorbar(x, y, xerr=[[x - cx[0]], [cx[1] - x]] if cx else None, yerr=[[y - cy[0]], [cy[1] - y]] if cy else None,
                    fmt="o", color=col(p), ms=4.5, elinewidth=0.7, capsize=0, zorder=3)
        pts.append((p, x, y))
    groups = []
    for p, x, y in pts:                       # merge labels of points closer than 0.05 in both axes
        g = next((g for g in groups if abs(g["x"] - x) < 0.05 and abs(g["y"] - y) < 0.05), None)
        if g:
            g["names"].append(p)
        else:
            groups.append({"x": x, "y": y, "names": [p]})
    for i, g in enumerate(groups):
        right = g["x"] < 0.8
        off = (14, -22) if "B6-E-v2" in g["names"] else (8 if right else -8, 10 if len(g["names"]) > 1 else 4)
        ax.annotate(", ".join(g["names"]), (g["x"], g["y"]), xytext=off, textcoords="offset points",
                    fontsize=6.3, ha="left" if right else "right",
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.5) if len(g["names"]) > 1 else None)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(title, loc="left")
    ax.legend([Patch(color=c) for c in (GRAY, C[1], C[2], C[0])], ["baselines / B4 / B5", "CLAUDE", "B6 (original)", "B6 v2 (revised)"], frameon=False, fontsize=6.5, loc="lower right")
    save(fig, n)


def fp(v):
    return "<0.001" if v < 0.001 else f"{v:.3g}"


scatter("clean_fcr", "recall", "fig1_recall_vs_clean_fcr", "clean false-clarification rate (95% CI)", "consequential-error recall (95% CI)",
        "Recall vs clean false clarification — 235 strict problems")
scatter("recall", "precision", "fig2_precision_vs_recall", "consequential-error recall", "clarification precision", "Precision vs recall — strict v1.2")

# 3 action distribution
acts = [("ACCEPT_PROVISIONAL", C[2]), ("CLARIFY_ANSWER", C[0]), ("ASK_MISSING_INFORMATION", C[3]), ("DEFER", C[4]), ("ABSTAIN", GRAY)]
fig, ax = plt.subplots(figsize=(7, 4))
for i, p in enumerate(POLS):
    left = 0
    for a, c in acts:
        v = m[p]["actions"].get(a, 0)
        if v:
            ax.barh(i, v, left=left, color=c, edgecolor="white", linewidth=1)
            if v >= 30:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=6, color="white")
            left += v
ax.set_yticks(range(len(POLS)), POLS)
ax.invert_yaxis()
ax.set_xlabel("conditions (strict v1.2: 235 injected + 235 clean)")
ax.legend([Patch(color=c) for _, c in acts], [a for a, _ in acts], frameon=False, ncol=3, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig3_action_distribution")

# 4 paired decisions
pa = R["paired"]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for i, p in enumerate(POLS):
    ax.bar(i, pa[p].get("clarifies_injected_only", 0), color=C[0], edgecolor="white")
    ax.bar(i, -pa[p].get("clarifies_clean_only", 0), color=C[1], edgecolor="white")
    ax.text(i, pa[p].get("clarifies_injected_only", 0) + 1, f"{pa[p]['same_action_rate']:.0%}", ha="center", fontsize=5.8)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(range(len(POLS)), POLS, rotation=35, fontsize=7)
ax.set_ylabel("problems (of 235)")
ax.legend([Patch(color=C[0]), Patch(color=C[1])], ["clarifies injected only", "clarifies clean only"], frameon=False, fontsize=7)
ax.set_title("Paired clean/injected decisions (label: identical action rate)", loc="left")
save(fig, "fig4_paired_decisions")

# 5 recall by category
import csv  # noqa: E402
rows = list(csv.DictReader(open(HERE / "error_category_results.csv")))
cats = sorted({r["category"] for r in rows if r["category"] != "MULTI_PARAMETER"})
show = ["B2", "CLAUDE", "B5-H", "B6-E", "B6-H", "B6-E-v2"]
fig, ax = plt.subplots(figsize=(7.4, 3.2))
w = 0.8 / len(show)
for j, p in enumerate(show):
    vals = [float(next(r for r in rows if r["category"] == c and r["policy"] == p)["recall"] or 0) for c in cats]
    ax.bar([i + j * w for i in range(len(cats))], vals, width=w, color=col(p) if p not in ("B6-E", "B6-H") else ([C[2], C[5]][p == "B6-H"]), edgecolor="white", label=p)
ns = {c: next(r for r in rows if r["category"] == c and r["policy"] == "B2")["n_required"] for c in cats}
ax.set_xticks([i + 0.4 - w / 2 for i in range(len(cats))], [c.replace("_", "\n").lower() + f"\n(n req={ns[c]})" for c in cats], fontsize=6.5)
ax.set_ylabel("recall")
ax.legend(frameon=False, ncol=6, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig5_recall_by_category")

# 6 model-based loss vs cost (r = 0.75)
g = R["sensitivity"]["utility_grid_r_x_c"]
fig, ax = plt.subplots(figsize=(6.4, 4))
for p, ls in (("B0", ":"), ("B1", "--"), ("B2", "-"), ("CLAUDE", "-"), ("B5-H", "-"), ("B6-H", "-"), ("B6-E-v2", "-")):
    ks = [k for k in g[p] if k.startswith("r=0.75,")]
    ax.plot([float(k.split("c=")[1]) for k in ks], [g[p][k] for k in ks], ls=ls, marker="o", ms=3, lw=1.6, color=col(p) if p not in ("B0", "B1") else INK, label=p)
ax.set_xlabel("cost per question c")
ax.set_ylabel("MODEL_BASED_EXPECTED_UTILITY loss (r = 0.75)")
ax.legend(frameon=False, fontsize=7)
ax.set_title("Model-based loss vs question cost (assumed recovery)", loc="left")
save(fig, "fig6_model_based_loss_vs_cost")

# 7 v1 vs v2
vv = R["v1_v2"]
keys = [("TP_clarified_required", "required clarified"), ("clean_clarified", "clean clarified"), ("harmless_clarified", "harmless clarified")]
fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), sharey=True)
for ax, (pair, d) in zip(axs, vv.items()):
    for j, (k, lab) in enumerate(keys):
        ax.bar(j - 0.18, d[k]["v1"], width=0.36, color=C[2])
        ax.bar(j + 0.18, d[k]["v2"], width=0.36, color=C[0])
    ax.set_xticks(range(3), [l for _, l in keys], fontsize=6.5, rotation=20)
    ax.set_title(pair, fontsize=8)
axs[0].set_ylabel("conditions (strict)")
axs[0].legend([Patch(color=C[2]), Patch(color=C[0])], ["original", "v2"], frameon=False, fontsize=7)
save(fig, "fig7_b6_v1_vs_v2")

# 8 identifiability
idn = R["identifiability"]["by_category"]
cl = ["DETECTABLE_BY_V2_CONTRADICTION", "DETECTABLE_BY_V1_EVIDENCE_ONLY", "NO_DISCRIMINATING_RULE_EVIDENCE"]
fig, ax = plt.subplots(figsize=(6.8, 2.8))
cats8 = sorted(idn)
for i, c in enumerate(cats8):
    left = 0
    for k, colr in zip(cl, (C[0], C[3], GRAY)):
        v = idn[c].get(k, 0)
        if v:
            ax.barh(i, v, left=left, color=colr, edgecolor="white")
            ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=6.5, color="white")
            left += v
ax.set_yticks(range(len(cats8)), [c.lower().replace("_", " ") for c in cats8])
ax.invert_yaxis()
ax.set_xlabel("clarification-required injected errors (strict)")
ax.legend([Patch(color=c) for c in (C[0], C[3], GRAY)], ["discriminating v2 contradiction", "discriminating v1 evidence only", "no discriminating rule evidence"],
          frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0))
save(fig, "fig8_identifiability")

# 9 primary + Holm CIs
rows9 = [("PRIMARY: B6-E-v2 vs B2", R["primary"])] + list(R["holm_family"].items())
fig, ax = plt.subplots(figsize=(6.8, 0.33 * len(rows9) + 1))
for i, (k, v) in enumerate(rows9):
    c = C[0] if i == 0 else GRAY
    ax.plot(v["ci95"], [i, i], color=c, lw=2)
    ax.plot(v["mean_difference"], i, "o", color=c, ms=5)
    ax.text(max(v["ci95"][1], v["mean_difference"]) + 0.02, i, f"p={fp(v['exact_two_sided_p'])}" + (f"; Holm {fp(v['holm_adjusted_p'])}" if "holm_adjusted_p" in v else ""),
            va="center", fontsize=6.3)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(rows9)), [r[0] for r in rows9])
ax.invert_yaxis()
ax.set_xlabel("difference in paired net discrimination (95% problem-cluster bootstrap CI)")
save(fig, "fig9_primary_and_holm_ci")
print("figures", len(list(FIG.glob("*.png"))))
