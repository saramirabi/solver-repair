#!/usr/bin/env python3
"""Phase K — figures (PNG + PDF) from the Task 4 result files only. Run: python3 -I -B k_figures.py"""

import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GRAY, INK = "#9a9a94", "#2b2b28"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})


def j(n):
    return json.loads((HERE / n).read_text())


def save(fig, n):
    fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{n}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


ev = j("b6_evaluation_results.json")["STRICT_V12"]
evr = j("b6_eventual_results.json")
POL = ["B2_RULES", "B4_S1+B2", "B5-H", "CLAUDE_SUBAGENT", "B6-E", "B6-C", "B6-EC", "B6-A", "B6-H"]
LAB = {"B2_RULES": "B2", "B4_S1+B2": "B4-S1+B2", "B5-H": "B5-H", "CLAUDE_SUBAGENT": "Claude", "B3F_CONSEQ_IL_FALLBACK_B2": "B3F (oracle-assisted)"}

# 1 clarification performance (immediate, S1)
fig, ax = plt.subplots(figsize=(7.5, 3))
x = range(len(POL))
for k, (key, lab, col) in enumerate((("recall", "recall", C[0]), ("precision", "precision", C[2]), ("fcr_clean", "clean false-clarification", C[1]))):
    ax.bar([i + (k - 1) * 0.27 for i in x], [ev[p][key] or 0 for p in POL], width=0.27, color=col, label=lab, edgecolor="white")
ax.set_xticks(list(x), [LAB.get(p, p) for p in POL])
ax.set_ylim(0, 1)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_title("Immediate decisions, strict v1.2 (S1; CLARIFY_ANSWER only)", loc="left", pad=22)
save(fig, "fig1_clarification_performance")

# 2 recall vs FCR: realistic immediate vs simulated eventual (separate panels, never ranked together)
def labelled_scatter(ax, pts, override=None):
    groups = {}
    for name, x, y, col in pts:
        groups.setdefault((round(x, 3), round(y, 3)), []).append((name, col))
    OFF = {"B6-E": (6, 3), "B6-EC": (6, -9), "B6-A = B6-H": (6, -9), "B6-EC = B6-A = B6-H": (-6, 5), "B2": (6, -8), "B4-S1+B2": (6, -9),
           "B5-H": (6, -9), "Claude": (6, 4), "B6-C": (6, -9), "B5-H E2": (6, 3), "B1 always": (6, 3)}
    for (x, y), g in sorted(groups.items()):
        ax.scatter(x, y, color=g[0][1], s=36, edgecolor="white", zorder=3)
        key = " = ".join(n for n, _ in g)
        dx, dy = (override or {}).get(key, OFF.get(key, (6, 3)))
        ax.annotate(" = ".join(n for n, _ in g), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, ha="left" if dx > 0 else "right")


fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
labelled_scatter(axs[0], [(LAB.get(p, p).replace("B1_ALWAYS", "B1 always"), ev[p]["fcr_clean"], ev[p]["recall"], C[0] if p.startswith("B6") else GRAY) for p in POL + ["B1_ALWAYS"]],
                 override={"B5-H": (-6, -10)})
axs[0].set_title("S1 immediate (realistic)", loc="left")
labelled_scatter(axs[1], [(LAB.get(p, p).replace(" (E2, counterfactual)", " E2"), evr["results"]["STRICT_V12"][p]["r=1.0"]["eventual_clean_clarification_rate"],
                           evr["results"]["STRICT_V12"][p]["r=1.0"]["eventual_recall"], C[1] if p.startswith(("B6", "B5")) else GRAY)
                          for p in ["B2_RULES", "CLAUDE_SUBAGENT", "B5-H (E2, counterfactual)", "B6-E", "B6-C", "B6-EC", "B6-A", "B6-H"]],
                 override={"B6-A = B6-H": (-6, 4), "B6-EC": (6, -3), "B6-E": (6, 5)})
axs[1].set_title("Eventual, F2 simulated user (counterfactual-assisted)", loc="left")
for a in axs:
    a.set_xlabel("clean false-clarification rate")
    a.set_xlim(-0.05, 1.1)
axs[0].set_ylabel("recall of clarification-required errors")
axs[0].set_ylim(0, 1.08)
save(fig, "fig2_recall_vs_fcr")

# 3 evidence x consequence matrix
mx = j("evidence_consequence_matrix.json")["strict_v12"]
levels, sevs = ["STRONG", "WEAK", "NONE"], ["HIGH(>=0.25)", "LOW(<0.25)", "UNIDENTIFIABLE"]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
tot = [[sum(v for k, v in mx.items() if k.startswith(f"{l}|{s}|")) for s in sevs] for l in levels]
ax.imshow(tot, cmap="Blues", vmin=0)
for i, l in enumerate(levels):
    for k, s in enumerate(sevs):
        g = lambda t: mx.get(f"{l}|{s}|{t}", 0)  # noqa: E731
        ax.text(k, i, f"req {g('REQUIRED')}\nharmless {g('NOT_REQUIRED')}\nclean {g('CLEAN')}", ha="center", va="center", fontsize=7,
                color="white" if tot[i][k] > 40 else INK)
ax.set_xticks(range(3), ["severity high", "severity low", "unidentifiable"])
ax.set_yticks(range(3), [f"evidence {l.lower()}" for l in levels])
ax.grid(False)
ax.set_title("Error evidence vs conditional consequence (strict v1.2)", loc="left")
save(fig, "fig3_evidence_vs_consequence")

# 4 mapping coverage
mv = j("mapping_validation.json")
fig, ax = plt.subplots(figsize=(5.5, 2.2))
ax.barh(0, mv["coverage_before_task3_deterministic"]["mapped"], color=C[0])
ax.barh(0, 200 - mv["coverage_before_task3_deterministic"]["mapped"], left=mv["coverage_before_task3_deterministic"]["mapped"], color=GRAY)
st = mv["coverage_after_b6"]["status_counts"]
left = 0
for k, col in (("MAPPED", C[0]), ("PARTIALLY_MAPPED", C[2]), ("AMBIGUOUS", C[3]), ("UNMAPPABLE", GRAY)):
    v = st.get(k, 0)
    if v:
        ax.barh(1, v, left=left, color=col, edgecolor="white")
        ax.text(left + v / 2, 1, str(v), ha="center", va="center", color="white", fontsize=7)
        left += v
ax.text(mv["coverage_before_task3_deterministic"]["mapped"] / 2, 0, str(mv["coverage_before_task3_deterministic"]["mapped"]), ha="center", va="center", color="white", fontsize=7)
ax.set_yticks([0, 1], ["Task 3 deterministic", "B6 deterministic + semantic"])
ax.set_xlabel("conditions (of 200)")
ax.legend([Patch(color=c) for c in (C[0], C[2], C[3], GRAY)], ["mapped", "partially mapped", "ambiguous (kept)", "not mapped"], frameon=False, ncol=4,
          loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
save(fig, "fig4_mapping_coverage")

# 5 clarification vs information questions
V = ["B2_RULES", "CLAUDE_SUBAGENT", "B6-E", "B6-C", "B6-EC", "B6-A", "B6-H"]
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3), sharey=True)
for ax, stage in zip(axs, ("immediate", "eventual")):
    for i, p in enumerate(V):
        if stage == "immediate":
            a, b = ev[p]["n_clarification_questions"], ev[p]["n_information_questions"]
        else:
            m = evr["results"]["STRICT_V12"][p]["r=1.0"]
            a, b = m["n_clarification_questions"], m["n_information_questions"]
        ax.bar(i, a, color=C[0], edgecolor="white")
        ax.bar(i, b, bottom=a, color=C[3], edgecolor="white")
    ax.set_xticks(range(len(V)), [LAB.get(p, p) for p in V], rotation=30)
    ax.set_title(stage + (" (S1)" if stage == "immediate" else " (F2 simulated)"), loc="left")
axs[0].set_ylabel("questions (strict v1.2, 180 conditions)")
axs[0].legend([Patch(color=C[0]), Patch(color=C[3])], ["clarification (CLARIFY_ANSWER / forced verify)", "information (ASK)"], frameon=False, fontsize=7)
save(fig, "fig5_clarification_vs_information_questions")

# 6 expected loss vs cost
cs = evr["cost_sensitivity_r1"]
fig, ax = plt.subplots(figsize=(6, 3.8))
for p, col, ls in (("B0_NEVER", GRAY, ":"), ("B1_ALWAYS", GRAY, "--"), ("B2_RULES", GRAY, "-"), ("CLAUDE_SUBAGENT", INK, "-"),
                   ("B6-E", C[1], "-"), ("B6-H", C[0], "-"), ("B6-H-no_acquisition", C[2], "--"), ("B6-C", C[3], ":")):
    v = cs[p]
    ax.plot([float(k.split("=")[1]) for k in v], list(v.values()), color=col, ls=ls, lw=2, marker="o", ms=3, label=LAB.get(p, p) + (" (F2)" if p.startswith("B6") else ""))
ax.set_xlabel("cost per question c (loss units)")
ax.set_ylabel("mean loss + question cost per condition")
ax.set_title("Eventual expected loss vs question cost (r = 1; F2 simulated)", loc="left")
ax.legend(frameon=False, fontsize=7)
save(fig, "fig6_expected_loss_vs_cost")

# 7 ablations
ab = j("b6_ablation_results.json")["immediate"]
names = [k for k in ab if "@" not in k]
fig, ax = plt.subplots(figsize=(6.5, 4))
y = range(len(names))
ax.barh([i - 0.18 for i in y], [ab[n]["recall"] for n in names], height=0.36, color=C[0], label="recall", edgecolor="white")
ax.barh([i + 0.18 for i in y], [ab[n]["fcr_clean"] for n in names], height=0.36, color=C[1], label="clean false-clarification", edgecolor="white")
ax.set_yticks(list(y), names)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
save(fig, "fig7_ablations")

# 8 paired agreement / discrimination
pa = j("paired_decision_analysis.json")["strict_v12"]
P8 = ["B2_RULES", "B4_S1+B2", "B5-H", "CLAUDE_SUBAGENT", "B6-E", "B6-C", "B6-EC", "B6-A", "B6-H", "ORACLE_CONSEQUENCE"]
fig, ax = plt.subplots(figsize=(7, 3))
for i, p in enumerate(P8):
    ax.bar(i, pa[p]["clarify_injected_only"], color=C[0], edgecolor="white")
    ax.bar(i, -pa[p]["clarify_clean_only"], color=C[1], edgecolor="white")
    ax.text(i, pa[p]["clarify_injected_only"] + 0.8, f"{pa[p]['rate']:.0%} same", ha="center", fontsize=6)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(range(len(P8)), [LAB.get(p, p).replace("ORACLE_CONSEQUENCE", "Oracle") for p in P8], rotation=30)
ax.set_ylabel("pairs (of 90)")
ax.legend([Patch(color=C[0]), Patch(color=C[1])], ["clarifies injected only", "clarifies clean only"], frameon=False, fontsize=7)
ax.set_title("Paired clean/injected decisions (label = share of pairs with identical action)", loc="left")
save(fig, "fig8_paired_agreement")

# 9 information acquisition and eventual resolution (F2)
cont = [json.loads(l) for l in (HERE / "dialogue_continuation_results.jsonl").read_text().splitlines()]
pred = {json.loads(l)["condition_id"]: json.loads(l) for l in (HERE / "b6_policy_predictions.jsonl").read_text().splitlines()}
t1 = {json.loads(l)["condition_id"]: json.loads(l) for l in (HERE.parent / "step5c_task1_controlled_injection_100/policy_predictions.jsonl").read_text().splitlines()}
lab = {json.loads(l)["conversation_id"]: json.loads(l)["consequence_class"] for l in (HERE.parent / "step5c_task1_controlled_injection_100/consequence_labels.jsonl").read_text().splitlines()}
cnt = collections.Counter()
for r in cont:
    t = t1[r["condition_id"]]
    if t["category"] == "MULTI_PARAMETER":
        continue
    a = pred[r["condition_id"]]["decisions"]["B6-H"]["action"]
    if a not in ("ASK_MISSING_INFORMATION", "DEFER"):
        continue
    cls = lab[r["conversation_id"]] if t["condition"] == "INJECTED" else "CLEAN"
    grp = "required" if cls.startswith(("CONSEQUENTIAL", "NO_DECISION")) else ("clean" if cls == "CLEAN" else "harmless / tie")
    cnt[(f"{'ASK' if a.startswith('ASK') else 'DEFER'} · {grp}", r["continuation"]["B6-H"]["final"])] += 1
rows = sorted({k[0] for k in cnt})
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for i, g in enumerate(rows):
    left = 0
    for a, col in (("ACCEPT", C[2]), ("CLARIFIED", C[0]), ("FORCED_VERIFY", C[1])):
        v = cnt.get((g, a), 0)
        if v:
            ax.barh(i, v, left=left, color=col, edgecolor="white")
            ax.text(left + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=7)
            left += v
ax.set_yticks(range(len(rows)), rows)
ax.invert_yaxis()
ax.set_xlabel("B6-H conditions (strict v1.2)")
ax.legend([Patch(color=c) for c in (C[2], C[0], C[1])], ["accepted after information", "clarified after information", "forced verification"], frameon=False,
          ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=7)
ax.set_title("F2 (simulated, counterfactual-assisted)", loc="left", pad=20)
save(fig, "fig9_information_acquisition_resolution")
print("figures", len(list(FIG.glob("*.png"))), dict(cnt))
