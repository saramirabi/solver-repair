"""Phase 4: false clarification and question cost. Offline. Net-benefit analyses are CONDITIONAL on explicitly stated question costs; no universal utility is claimed."""
import json, re, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42}); R = C.RES
D = {m: C.load_model(m) for m in C.MODELS}; names = list(C.MODELS); COL = {"GPT": "#1f4e79", "Gemini": "#c55a11", "Claude": "#2e7d32"}
CATS = [("goal direction", r"maxim|minim|goal|objective|direction"), ("negative / sign", r"negative|sign|loss|below zero"), ("scale / proportion / magnitude", r"scale|unit|proportion|magnitude|order of|times|too (large|small|high|low)|factor"),
        ("pairing / ordering", r"pair|swap|interchang|order|attached|wrong item|assign"), ("consistency / contradiction", r"contradict|inconsist|earlier|total|add up|conflict"), ("plausibility", r"plaus|unusual|unrealistic|implaus|typical|expected")]
def cat_of(t):
    t = (t or "").lower(); hit = [n for n, p in CATS if re.search(p, t)]; return hit[0] if hit else "other / unspecific"
def proxy_q(model, which, cid):
    f = C.CG / "private" / C.MODELS[model][which] / f"{cid}.json"; return sum(bool(C.LENIENT.search(m["Agent"])) and "?" in m["Agent"] for m in json.load(open(f))["dialogue"] if "Agent" in m)
L = ["# Question-cost and false-clarification report", "", "Offline analysis of stored policy logs. Net-benefit analyses are conditional on stated costs and a stated correction probability rho; they are not a utility claim. 'Judge decisions' come from `policy_log` (decision, confidence, rationale only; the triggered check flags were not stored, so rationale text is classified with transparent keyword rules, which is approximate).", ""]
out = {}
# 1) harmless clarification by family
L += ["## 1. Which families generate unnecessary questions? (harmless injected errors asked about, paired sets)", "", "| Family | " + " | ".join(f"{m} baseline->policy (n)" for m in names) + " |", "|---|" + "---|" * len(names)]
for f in C.FAM:
    cells = []
    for m in names:
        ph = [r for r in C.paired(D[m], "harm") if r["family"] == f]; cells.append(f"{sum(r['base']['lenient'] for r in ph)} -> {sum(r['pol']['pb'] for r in ph)} ({len(ph)})")
    L.append(f"| {f} | " + " | ".join(cells) + " |")
L.append("")
# 2) clean-turn false alarms (decisions before the error is stated) and rationale categories
L += ["## 2. Judge decisions: clarification on answers that contain no error", "", "In every dialogue the injected error is stated at one client turn. A CLARIFY issued on an answer BEFORE that turn is a false alarm on a clean answer (no error exists yet). This partly substitutes for the missing error-free control, but only for answers preceding the error.", "", "| Model | Decisions before the error turn | CLARIFY among them | False-alarm rate on clean (pre-error) answers | Decisions at/after the error turn | CLARIFY among them |", "|---|---|---|---|---|---|"]
catc = {m: collections.Counter() for m in names}; harm_cat = {m: collections.Counter() for m in names}
for m in names:
    pre = pre_c = post = post_c = 0
    for r in D[m].values():
        p = r["pol"]
        if not p or not p["verified"] or not p["first_turn"]: continue
        for x in p["log"]:
            before = x["after_agent_turn"] < p["first_turn"]; cl = x["decision"] == "CLARIFY"
            if before: pre += 1; pre_c += cl
            else: post += 1; post_c += cl
            if cl and before: catc[m][cat_of(x.get("rationale"))] += 1
            if cl and not before and r["cat"] == "harm": harm_cat[m][cat_of(x.get("rationale"))] += 1
    out[m] = dict(pre=pre, pre_clarify=pre_c, post=post, post_clarify=post_c)
    L.append(f"| {m} | {pre} | {pre_c} | {100*pre_c/pre:.1f}% | {post} | {post_c} |")
L += ["", "Rationale categories of false alarms on pre-error answers (CLARIFY decisions):", "", "| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
allc = [c for c, _ in CATS] + ["other / unspecific"]
for c in allc: L.append(f"| {c} | " + " | ".join(str(catc[m][c]) for m in names) + " |")
L += ["", "Rationale categories of CLARIFY decisions at/after the error turn in HARMLESS-error dialogues:", "", "| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
for c in allc: L.append(f"| {c} | " + " | ".join(str(harm_cat[m][c]) for m in names) + " |")
L.append("")
# 3) repeated clarification
L += ["## 3. Is repeated clarification suppressed?", "", "| Model | Suppressed repeats | Conversations with 0 / 1 / 2 / 3+ clarifications asked | Mean asked per conversation |", "|---|---|---|---|"]
for m in names:
    ps = [r["pol"] for r in D[m].values() if r["pol"]]; cnt = collections.Counter(min(p["asked_n"], 3) for p in ps)
    L.append(f"| {m} | {sum(p['suppressed'] for p in ps)} | {cnt[0]} / {cnt[1]} / {cnt[2]} / {cnt[3]} | {np.mean([p['asked_n'] for p in ps]):.2f} |"); out[m]["asked_dist"] = dict(cnt)
L += ["", "Suppression works at the level of a repeated issue; conversations with 2 or more asked clarifications correspond to distinct issues (or to a first issue followed by a new one)."]
# 4) questions per consequential error asked about
L += ["", "## 4. Does higher recall come from more questioning?", "", "| Model | Policy recall (paired, native) | Clarifications per conversation | Clarifications per consequential error asked about | Clarifications in harmless-error dialogues (mean) |", "|---|---|---|---|---|"]
for m in names:
    cs = C.paired(D[m]); asked = [r for r in cs if r["pol"]["pb"]]; hm = C.paired(D[m], "harm")
    tot = sum(r["pol"]["asked_n"] for r in cs); L.append(f"| {m} | {100*len(asked)/len(cs):.0f}% | {np.mean([r['pol']['asked_n'] for r in D[m].values() if r['pol']]):.2f} | {tot/max(1,len(asked)):.2f} | {np.mean([r['pol']['asked_n'] for r in hm]):.2f} |")
L += ["", "Across the three models, recall and clarifications per conversation are not monotonically related (3 points; descriptive): Gemini asks the most (higher recall AND the largest harmless-error cost); GPT and Claude ask a similar number per conversation with different recall. Within a model, a higher recall is associated with more clarifications on harmless errors (section 1), i.e. the gain is partly bought with extra questions.", ""]
# 5) net benefit (conditional)
L += ["## 5. Conditional net benefit under stated question costs", "", "Benefit 1 per consequential error asked about, times the correction probability rho. Cost c per confirmation-style question, counted with the SAME keyword proxy on both arms (like-for-like; the proxy includes routine confirmations). Paired problems (consequential + harmless). Net = rho * (consequential asked - 0) - c * questions, averaged per problem; shown as policy minus baseline. Break-even c* = rho * (extra consequential asked per problem) / (extra questions per problem): the policy is better when the cost per question is below c*.", "", "| Model | rho | extra consequential asked per problem | extra questions per problem (proxy) | break-even c* | net gain at c=0.02 | at c=0.05 | at c=0.10 |", "|---|---|---|---|---|---|---|---|"]
net = {}
for m in names:
    rows = C.paired(D[m]) + C.paired(D[m], "harm"); bq = np.array([proxy_q(m, "base", r["cid"]) for r in rows], float); pq = np.array([proxy_q(m, "pol", r["cid"]) for r in rows], float)
    ba = np.array([(r["base"]["lenient"] if r["cat"] == "cons" else 0) for r in rows], float); pa = np.array([(r["pol"]["lenient"] if r["cat"] == "cons" else 0) for r in rows], float)
    pn = np.array([(r["pol"]["pb"] if r["cat"] == "cons" else 0) for r in rows], float)
    net[m] = dict(bq=bq, pq=pq, ba=ba, pa=pa, pn=pn)
    for rho in (1.0, 0.7, 0.5):
        da = float((pn - ba).mean()); dq = float((pq - bq).mean()); cs = rho * da / dq if dq > 0 else float("inf")
        L.append(f"| {m} | {rho} | {da:+.3f} | {dq:+.2f} | {cs:.3f} | " + " | ".join(f"{rho*da - c*dq:+.3f}" for c in (0.02, 0.05, 0.10)) + " |")
L += ["", "A negative extra-question figure would mean the policy asks fewer routine confirmations than the baseline (the baseline agent asks many routine confirmations); in that case the policy dominates at every cost. The proxy is a heuristic count and the result is sensitive to it; treat the break-even values as conditional illustrations.", ""]
(R / "cost_report.md").write_text("\n".join(L) + "\n")
# figures
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for m in names:
    ph_b = np.mean([r["base"]["lenient"] for r in C.paired(D[m], "harm")]); ph_p = np.mean([r["pol"]["pb"] for r in C.paired(D[m], "harm")])
    rc_b = np.mean([r["base"]["lenient"] for r in C.paired(D[m])]); rc_p = np.mean([r["pol"]["pb"] for r in C.paired(D[m])])
    ax.annotate("", xy=(100 * ph_p, 100 * rc_p), xytext=(100 * ph_b, 100 * rc_b), arrowprops=dict(arrowstyle="->", color=COL[m], lw=1.2)); ax.scatter([100 * ph_b], [100 * rc_b], color=COL[m], marker="s", s=14); ax.scatter([100 * ph_p], [100 * rc_p], color=COL[m], s=20, label=m)
ax.set_xlabel("harmless errors asked about (%)", fontsize=7); ax.set_ylabel("consequential errors asked about (%)", fontsize=7); ax.set_xlim(0, 70); ax.set_ylim(40, 100); ax.legend(fontsize=6, frameon=False, loc="lower right"); ax.tick_params(labelsize=6.5); ax.grid(alpha=.25)
ax.set_title("baseline (square) to policy (circle)", fontsize=7); fig.tight_layout(); fig.savefig(R / "cost_tradeoff.pdf"); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.4, 2.5)); cs = np.linspace(0, 0.3, 61)
for m in names:
    d = net[m]; da = float((d["pn"] - d["ba"]).mean()); dq = float((d["pq"] - d["bq"]).mean())
    for rho, ls in ((1.0, "-"), (0.7, "--")): ax.plot(cs, rho * da - cs * dq, color=COL[m], ls=ls, label=f"{m}, rho={rho}" if rho == 1.0 else None)
ax.axhline(0, color="grey", lw=0.8); ax.set_xlabel("cost c per question (in units of one corrected consequential error)", fontsize=6.5); ax.set_ylabel("net gain per problem, policy - baseline", fontsize=6.5); ax.legend(fontsize=6, frameon=False); ax.tick_params(labelsize=6.5); ax.grid(alpha=.25)
ax.set_title("solid rho=1, dashed rho=0.7", fontsize=7); fig.tight_layout(); fig.savefig(R / "net_benefit.pdf"); plt.close(fig)
json.dump(out, open(R / "cost_stats.json", "w"), indent=1); print("cost report done")
