"""Phase 5: offline comparison of verification strategies on stored extractions (no LLM calls).
Population per model: policy-run dialogues with a verified CONSEQUENTIAL non-direction error and a parsed extraction (direction errors have no value to confirm).
Strategies (identical problems and budgets): random (exact hypergeometric probability + seeded simulation), first-mentioned, last-mentioned, sensitivity top-k (recomputed, cross-checked against the stored rank), verify-all (reference).
UNAVAILABLE: LLM-ranked and merged rankings for Study 2 (never produced). 'Coverage' = the confirmed set contains the corrupted value; it is NOT repair."""
import json, re, sys, csv
from math import comb
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
sys.path.insert(0, str(C.CG / "src")); import eval_extraction as EE  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42}); R = C.RES; names = list(C.MODELS); KS = (1, 2, 3, 5)
NUM = re.compile(r"(?<![\w.])\$?(\d[\d,]*\.?\d*)\s?%?")
def mention_values(client_msgs):
    out = []                                                    # (message index, value) for every number in the client's words
    for i, t in enumerate(client_msgs):
        for m in NUM.finditer(t):
            try: v = float(m.group(1).replace(",", ""))
            except ValueError: continue
            out.append((i, v)); 
            if "%" in m.group(0): out.append((i, v / 100))
    return out
def positions(P, ment):
    pos = {}
    for p in EE.param_list(P):
        v = abs(EE.value(P, p)); idx = [i for i, x in ment if abs(x - v) < 1e-9 or abs(x * 100 - v) < 1e-9 or abs(x / 100 - v) < 1e-9]
        if idx: pos[p] = (min(idx), max(idx))
    return pos
def hit(P, chosen, inj): return any(any(v is not None and abs(abs(EE.value(P, p)) - abs(v)) < 1e-9 for v in inj) for p in chosen)
rng = np.random.default_rng(C.SEED); out = {}; L = ["# Verification-strategy comparison (offline)", "", "No LLM call was made: strategies are evaluated on the stored extraction of each policy-run dialogue. Population = verified consequential non-direction errors with a parsed extraction. All strategies see the same problems and the same budget k. Coverage means the confirmed set contains the corrupted value (selection), not that the error is corrected; a simulated repair rate would be rho x coverage.", ""]
for m in names:
    D = C.load_model(m); ext = C.read_ext(m); rows = []
    for cid, r in D.items():
        if r["cat"] != "cons" or r["family"] == "DIRECTION" or not r["pol"] or not r["pol"]["verified"]: continue
        f = C.CG / "private" / C.MODELS[m]["extdir"] / f"{cid}.json"
        if not f.exists(): continue
        parsed = json.load(open(f))["parsed"]
        if not parsed: continue
        try: P = EE.from_json(parsed)
        except Exception: continue
        dl = json.load(open(C.CG / "private" / C.MODELS[m]["pol"] / f"{cid}.json"))["dialogue"]; ment = mention_values([x["Client"] for x in dl if "Client" in x])
        inj = EE.injected_values(C.KEY[cid]); params = EE.param_list(P); N = len(params)
        rk = EE.rank_params(P); sens = rk[0] if rk else params
        match = [p for p in params if any(v is not None and abs(abs(EE.value(P, p)) - abs(v)) < 1e-9 for v in inj)]
        pos = positions(P, ment); firsts = sorted(pos, key=lambda p: (pos[p][0], params.index(p))) + [p for p in params if p not in pos]; lasts = sorted(pos, key=lambda p: (-pos[p][1], params.index(p))) + [p for p in params if p not in pos]
        rows.append(dict(cid=cid, fam=r["family"], N=N, m=len(match), sens=sens, first=firsts, last=lasts, P=P, inj=inj, csv_rank=ext[cid]["rank"]))
    n = len(rows); res = {"n": n, "mean_N": float(np.mean([r["N"] for r in rows])), "verify_all": sum(r["m"] > 0 for r in rows)}
    chk = [r for r in rows if r["csv_rank"] not in ("", None)]
    res["rank_crosscheck"] = dict(compared=len(chk), agree=sum(float(r["csv_rank"]) <= 3 == hit(r["P"], r["sens"][:3], r["inj"]) if False else (float(r["csv_rank"]) <= 3) == hit(r["P"], r["sens"][:3], r["inj"]) for r in chk))
    for k in KS:
        res[k] = dict(sensitivity=sum(hit(r["P"], r["sens"][:k], r["inj"]) for r in rows), first=sum(hit(r["P"], r["first"][:k], r["inj"]) for r in rows), last=sum(hit(r["P"], r["last"][:k], r["inj"]) for r in rows),
                      random_exact=float(sum((1 - comb(r["N"] - r["m"], min(k, r["N"])) / comb(r["N"], min(k, r["N"]))) if r["m"] else 0.0 for r in rows)),
                      random_sim=float(np.mean([sum(hit(r["P"], [r["P_params"][i] for i in rng.choice(r["N"], min(k, r["N"]), replace=False)], r["inj"]) for r in rows) for _ in range(0)] or [0])) if False else None)
    # seeded simulation (1000 repetitions) for random
    sims = {k: [] for k in KS}
    for _ in range(1000):
        for k in KS:
            s = 0
            for r in rows:
                params = EE.param_list(r["P"]); idx = rng.choice(r["N"], min(k, r["N"]), replace=False); s += hit(r["P"], [params[i] for i in idx], r["inj"])
            sims[k].append(s)
    for k in KS: res[k]["random_sim_mean"] = float(np.mean(sims[k])); res[k]["random_sim_sd"] = float(np.std(sims[k]))
    res["by_family_k3"] = {f: {s: sum(hit(r["P"], r[s_key][:3], r["inj"]) for r in rows if r["fam"] == f) for s, s_key in (("sensitivity", "sens"), ("first", "first"), ("last", "last"))} | {"n": sum(r["fam"] == f for r in rows)} for f in ("SIGN", "UNIT_SCALE", "SWAP", "NUMERIC")}
    out[m] = res
L += ["## Coverage of the corrupted value at budget k (count of problems; n per model shown)", "", "| Model (n, mean #params) | Strategy | k=1 | k=2 | k=3 | k=5 |", "|---|---|---|---|---|---|"]
for m in names:
    r = out[m]
    for s, lab in (("sensitivity", "sensitivity top-k"), ("first", "first-mentioned"), ("last", "last-mentioned"), ("random_exact", "random (exact expectation)")):
        L.append(f"| {m} (n={r['n']}, N={r['mean_N']:.1f}) | {lab} | " + " | ".join((f"{r[k][s]:.1f}" if s == "random_exact" else str(r[k][s])) + f" ({100*r[k][s]/r['n']:.0f}%)" for k in KS) + " |")
    L.append(f"| {m} | random (simulated mean +- sd, 1000 draws) | " + " | ".join(f"{r[k]['random_sim_mean']:.1f} +- {r[k]['random_sim_sd']:.1f}" for k in KS) + " |")
    L.append(f"| {m} | verify-all reference (asks about every parameter, about {r['mean_N']:.1f} questions) | " + f"{r['verify_all']} ({100*r['verify_all']/r['n']:.0f}%)" + " | | | |")
L += ["", "Cross-check: the recomputed sensitivity ranking agrees with the stored rank at k=3 for " + ", ".join(f"{m} {out[m]['rank_crosscheck']['agree']}/{out[m]['rank_crosscheck']['compared']}" for m in names) + " problems.", "", "## By family at k=3 (counts)", "", "| Model | Family | n | sensitivity | first | last |", "|---|---|---|---|---|---|"]
for m in names:
    for f, d in out[m]["by_family_k3"].items(): L.append(f"| {m} | {f} | {d['n']} | {d['sensitivity']} | {d['first']} | {d['last']} |")
L += ["", "## Relation to the earlier 20-problem pilot", "", "The pilot (20 outcome-selected consequential numeric errors, k=3) reported targeting of the wrong parameter by sensitivity in 5/20, repairs: sensitivity 4, first-mentioned 4, last-mentioned 7, LLM-ranked 8, merged 9, confirm-all 13 (oracle user). Those figures are quoted from the pilot, not recomputed; the pilot's selection (errors the LLM judge accepted) and oracle correction differ from Study 2. In Study 2 the numeric family at k=3 gives the 'NUMERIC' rows above. LLM-ranked and merged strategies could not be evaluated on Study 2 (no saved rankings).", "", "## What is unavailable", "", "- LLM-ranked and merged rankings (never run on the 214 dialogues).", "- Repair outcomes: the simulated client cannot correct; only selection coverage is measured.", "- Strategies on baseline dialogues (no extractions exist for them)."]
(R / "verification_report.md").write_text("\n".join(L) + "\n")
fig, axs = plt.subplots(1, 3, figsize=(6.8, 1.9), sharey=True)
for ax, m in zip(axs, names):
    r = out[m]
    for s, lab, c in (("sensitivity", "sensitivity", "#1f4e79"), ("first", "first-mentioned", "#c55a11"), ("last", "last-mentioned", "#7f7f7f"), ("random_exact", "random", "#2e7d32")): ax.plot(KS, [100 * r[k][s] / r["n"] for k in KS], "o-", color=c, ms=3, lw=1, label=lab)
    ax.axhline(100 * r["verify_all"] / r["n"], color="k", ls=":", lw=0.8); ax.set_title(f"{m} (n={r['n']})", fontsize=7); ax.set_xticks(KS); ax.tick_params(labelsize=6.5); ax.grid(alpha=.25); ax.set_xlabel("k", fontsize=7)
axs[0].set_ylabel("corrupted value in confirmed set (%)", fontsize=6.5); axs[0].legend(fontsize=5.5, frameon=False); fig.tight_layout(); fig.savefig(R / "verification_strategies.pdf"); plt.close(fig)
json.dump(out, open(R / "verification_stats.json", "w"), indent=1, default=float); print("verification done")
