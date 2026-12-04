#!/usr/bin/env python3
"""Phase I — figures (PNG + PDF) from the actual Task 3 result files only. Static publication figures.
Run: python3 -I -B i_figures.py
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
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})


def j(n):
    return json.loads((HERE / n).read_text())


def save(fig, n):
    fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{n}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


ev = j("b5_evaluation_results.json")["STRICT_V12"]["B"]
B5 = ["B5-E", "B5-P", "B5-R", "B5-V", "B5-H"]

# 1 coverage: share of strict conditions with a mathematically/evidentially supported ACCEPT/CLARIFY at the target turn
fig, ax = plt.subplots(figsize=(5.5, 2.6))
names = ["B4-S1"] + B5
vals = [ev["base:B4_S1"]["coverage"]] + [ev[f"imm:{p}"]["coverage"] for p in B5]
ax.bar(range(len(names)), vals, color=[GRAY] + [C[0]] * 5, width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, f"{v:.0%}", ha="center", color=INK)
ax.set_xticks(range(len(names)), names)
ax.set_ylim(0, 1.12)
ax.set_ylabel("decided at target turn (share)")
ax.set_title("Coverage at the target turn, strict v1.2 (B5-E decides by evidence alone)", loc="left")
save(fig, "fig1_coverage_b4_vs_b5")

# 2 recall vs false clarification
fig, ax = plt.subplots(figsize=(5.8, 4.2))
pts = [("base:B2_RULES", "B2", GRAY, "o"), ("base:B4_S1+B2", "B4-S1+B2", GRAY, "s"), ("base:CLAUDE_SUBAGENT", "Claude", GRAY, "D"),
       ("base:B1_ALWAYS", "B1 always", GRAY, "^"), ("imm:B5-E", "B5-E", C[1], "o"), ("imm:B5-H", "B5-H immediate (= DEFER→accept end-to-end)", C[0], "o"),
       ("e1:B5-H", "B5-H eventual E1", C[0], "s"), ("e2:B5-H", "B5-H eventual E2 (cf.)", C[0], "D"), ("e2:B5-V", "B5-V eventual E2 (cf.)", C[2], "D")]
evb = {**ev, **{k: v for k, v in j("b5_evaluation_results.json")["STRICT_V12"]["B"].items()}}
for k, lab, col, mk in pts:
    m = evb[k] if k in evb else None
    if m is None:
        continue
    ax.scatter(m["fcr_clean_all"], m["recall_all"], color=col, marker=mk, s=40, zorder=3, edgecolor="white", linewidth=1)
    off = {"e2:B5-V": (6, 4), "e2:B5-H": (6, -10)}.get(k, (4, 3))
    ax.annotate(lab, (m["fcr_clean_all"], m["recall_all"]), xytext=off, textcoords="offset points", fontsize=7, color=INK)
ax.set_xlabel("false-clarification rate on clean answers (questions incl. forced verification)")
ax.set_ylabel("recall of clarification-required errors (DEFER = not asked)")
ax.set_xlim(-0.03, 1.1)
ax.set_ylim(0, 1.08)
ax.set_title("Recall vs false clarification, strict v1.2, target B", loc="left")
save(fig, "fig2_recall_vs_fcr")

# 3 ACCEPT / CLARIFY / DEFER distributions
fig, ax = plt.subplots(figsize=(6.2, 3))
rows = [f"imm:{p}" for p in B5] + ["e2:B5-H"]
acts = [("ACCEPT", C[2]), ("CLARIFY", C[0]), ("DEFER", C[3]), ("FORCED_VERIFY", C[1])]
for i, k in enumerate(rows):
    left = 0
    for a, col in acts:
        v = ev[k]["counts"].get(a, 0)
        if v:
            ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=1.5, label=a if i == 0 or (a == "FORCED_VERIFY" and k == "e2:B5-H") else None)
            if v >= 12:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=7)
            left += v
ax.set_yticks(range(len(rows)), [r.replace("imm:", "").replace("e2:", "E2 eventual ") for r in rows])
ax.invert_yaxis()
ax.set_xlabel("conditions (strict v1.2: 90 injected + 90 clean)")
from matplotlib.patches import Patch  # noqa: E402
ax.legend([Patch(color=col) for _, col in acts], [a for a, _ in acts], ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig3_action_distributions")

# 4 estimation coverage by category
fam = j("b5_estimation_coverage_by_family.json")
cats = [k for k in fam if k != "about"]
fig, ax = plt.subplots(figsize=(6.5, 3))
keys = [("FULL", "complete model (S, R, P)"), ("SUBSYSTEM", "feasibility subsystem"), ("evidence", "observable evidence")]
for k, (key, lab) in enumerate(keys):
    ax.bar([i + k * 0.27 for i in range(len(cats))], [fam[c][key] / fam[c]["n"] for c in cats], width=0.27, color=C[k], label=lab, edgecolor="white")
ax.set_xticks([i + 0.27 for i in range(len(cats))], [c.replace("_", "\n").lower() for c in cats], fontsize=7)
ax.set_ylabel("share of conditions")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig4_estimation_coverage_by_family")

# 5 expected loss vs cost
el = j("b5_expected_loss.json")["STRICT_V12"]["cost_r1.0"]
fig, ax = plt.subplots(figsize=(5.8, 3.8))
lines = [("base:B0_NEVER", "B0 never", GRAY, ":"), ("base:B1_ALWAYS", "B1 always", GRAY, "--"), ("base:B2_RULES", "B2", GRAY, "-"),
         ("base:CLAUDE_SUBAGENT", "Claude", INK, "-"), ("e1:B5-H-no_defer", "B5-H, DEFER->accept", C[3], "-"),
         ("e1:B5-H", "B5-H eventual E1", C[0], "-"), ("e2:B5-H", "B5-H eventual E2 (cf.)", C[0], "--")]
for k, lab, col, ls in lines:
    v = el[k]
    ax.plot([float(x.split("=")[1]) for x in v], list(v.values()), color=col, ls=ls, lw=2, marker="o", ms=4, label=lab)
ax.set_xlabel("clarification cost c (loss units)")
ax.set_ylabel("mean loss + question cost per condition")
ax.set_title("Expected loss vs cost, perfect recovery (analytical)", loc="left")
ax.legend(frameon=False, fontsize=7)
save(fig, "fig5_expected_loss_vs_cost")

# 6 ablations
ab = j("b5_ablation_results.json")["STRICT_V12"]
names = ["B5-H", "B5-H-no_sensitivity", "B5-H-no_evidence", "B5-H-no_robust", "B5-H-no_value", "B5-H-no_defer", "B5-H-no_mapping"]
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
for ax, st, ttl in zip(axs, ("imm", "e2"), ("immediate (target turn)", "eventual E2 (counterfactual release)")):
    r = [ab[f"{st}:{n}"]["recall_all"] or 0 for n in names]
    f = [ab[f"{st}:{n}"]["fcr_clean_all"] or 0 for n in names]
    y = range(len(names))
    ax.barh([i - 0.18 for i in y], r, height=0.36, color=C[0], label="recall", edgecolor="white")
    ax.barh([i + 0.18 for i in y], f, height=0.36, color=C[1], label="clean false-clarification", edgecolor="white")
    ax.set_title(ttl, loc="left")
    ax.set_xlim(0, 1.05)
axs[0].set_yticks(range(len(names)), [n.replace("B5-H-", "− ").replace("no_", "") for n in names])
axs[0].invert_yaxis()
axs[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.0, 1.08), ncol=2)
save(fig, "fig6_ablations")

# 7 deferral outcomes under E2
import collections  # noqa: E402
preds = [json.loads(l) for l in (HERE / "b5_e1_predictions.jsonl").read_text().splitlines()]
t1 = {json.loads(l)["condition_id"]: json.loads(l) for l in (HERE.parent / "step5c_task1_controlled_injection_100/policy_predictions.jsonl").read_text().splitlines()}
lab = {json.loads(l)["conversation_id"]: json.loads(l) for l in (HERE.parent / "step5c_task1_controlled_injection_100/consequence_labels.jsonl").read_text().splitlines()}
cnt = collections.Counter()
for p in preds:
    if t1[p["condition_id"]]["category"] == "MULTI_PARAMETER" or p["final"]["B5-H"]["immediate"] != "DEFER":
        continue
    cls = lab[p["conversation_id"]]["consequence_class"] if t1[p["condition_id"]]["condition"] == "INJECTED" else "CLEAN"
    grp = "required" if cls.startswith(("CONSEQUENTIAL", "NO_DECISION")) else ("clean" if cls == "CLEAN" else "harmless / tie")
    cnt[(grp, p["final"]["B5-H"]["eventual_E2"])] += 1
grps = ["required", "harmless / tie", "clean"]
fig, ax = plt.subplots(figsize=(5.8, 2.6))
for i, g in enumerate(grps):
    left = 0
    for a, col in (("ACCEPT", C[2]), ("CLARIFY", C[0]), ("FORCED_VERIFY", C[1])):
        v = cnt.get((g, a), 0)
        if v:
            ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=1.5, label=a if i == 0 else None)
            ax.text(left + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=7)
            left += v
ax.set_yticks(range(3), grps)
ax.invert_yaxis()
ax.set_xlabel("B5-H deferred conditions (strict v1.2)")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig7_deferral_outcomes_e2")
print("figures", len(list(FIG.glob("*.png"))), dict(cnt))
