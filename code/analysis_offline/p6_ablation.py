"""Phase 6: offline ablation of A (clarification judge), B (solver check), C (top-k verification) and of the ranking inside C.
FAITHFULNESS: B and C are post-hoc modules applied to dialogues that were GENERATED WITH A present. 'B only' / 'C only' therefore mean 'that module evaluated on the policy-run dialogues', not 'a system without A'
(removing A changes the dialogue and would need a re-run, which is unavailable offline). A is the judge's CLARIFY on or after the error turn. Population: policy-run verified consequential errors with a parsed extraction (direction errors included; C cannot cover them)."""
import json, re, sys, itertools
from math import comb
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
sys.path.insert(0, str(C.CG / "src")); import eval_extraction as EE  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42}); R = C.RES; names = list(C.MODELS); KS = (1, 2, 3, 5)
NUM = re.compile(r"(?<![\w.])\$?(\d[\d,]*\.?\d*)\s?%?")
def mention_values(msgs):
    out = []
    for i, t in enumerate(msgs):
        for m in NUM.finditer(t):
            try: v = float(m.group(1).replace(",", ""))
            except ValueError: continue
            out.append((i, v))
            if "%" in m.group(0): out.append((i, v / 100))
    return out
def hit(P, chosen, inj): return any(any(v is not None and abs(abs(EE.value(P, p)) - abs(v)) < 1e-9 for v in inj) for p in chosen)
data = {}
for m in names:
    D = C.load_model(m); ext = C.read_ext(m); rows = []
    for cid, r in D.items():
        if r["cat"] != "cons" or not r["pol"] or not r["pol"]["verified"]: continue
        e = ext.get(cid)
        if not e or e["extracted"] != "True": continue
        A = e["pb_asked"] == "True"; B = e["solver"] in ("INFEASIBLE", "UNBOUNDED"); row = dict(cid=cid, fam=r["family"], A=A, B=B, asked_n=r["pol"]["asked_n"])
        if r["family"] == "DIRECTION": row.update({f"C_{s}_{k}": False for s in ("sens", "first", "last") for k in KS}); row.update({f"C_rand_{k}": 0.0 for k in KS})
        else:
            parsed = json.load(open(C.CG / "private" / C.MODELS[m]["extdir"] / f"{cid}.json"))["parsed"]; P = EE.from_json(parsed); params = EE.param_list(P); N = len(params); inj = EE.injected_values(C.KEY[cid])
            dl = json.load(open(C.CG / "private" / C.MODELS[m]["pol"] / f"{cid}.json"))["dialogue"]; ment = mention_values([x["Client"] for x in dl if "Client" in x])
            pos = {}
            for p in params:
                v = abs(EE.value(P, p)); idx = [i for i, x in ment if abs(x - v) < 1e-9 or abs(x * 100 - v) < 1e-9 or abs(x / 100 - v) < 1e-9]
                if idx: pos[p] = (min(idx), max(idx))
            firsts = sorted(pos, key=lambda p: (pos[p][0], params.index(p))) + [p for p in params if p not in pos]; lasts = sorted(pos, key=lambda p: (-pos[p][1], params.index(p))) + [p for p in params if p not in pos]
            rk = EE.rank_params(P); sens = rk[0] if rk else params; mt = sum(any(v is not None and abs(abs(EE.value(P, p)) - abs(v)) < 1e-9 for v in inj) for p in params)
            for k in KS:
                row[f"C_sens_{k}"] = hit(P, sens[:k], inj); row[f"C_first_{k}"] = hit(P, firsts[:k], inj); row[f"C_last_{k}"] = hit(P, lasts[:k], inj)
                row[f"C_rand_{k}"] = (1 - comb(N - mt, min(k, N)) / comb(N, min(k, N))) if mt else 0.0
        rows.append(row)
    data[m] = rows
L = ["# Ablation report (offline)", "", "See the faithfulness note in `p6_ablation.py`: B and C are evaluated on dialogues generated WITH the judge A; removing A would change the dialogue and cannot be simulated offline. Coverage = the component would ask about the injected value (not repair).", ""]
out = {}
for m in names:
    rows = data[m]; n = len(rows); o = {"n": n}
    L += [f"## {m} (n = {n} verified consequential errors with an extraction)", ""]
    for k in (3,):
        a = lambda r: r["A"]; b = lambda r: r["B"]; c = lambda r, s="sens": r[f"C_{s}_{k}"]
        combos = {"A only": lambda r: a(r), "B only": lambda r: b(r), "C only (sens, k=3)": lambda r: c(r), "A + B": lambda r: a(r) or b(r), "A + C": lambda r: a(r) or c(r), "B + C": lambda r: b(r) or c(r), "A + B + C": lambda r: a(r) or b(r) or c(r)}
        L += ["| Combination | Coverage | % |", "|---|---|---|"] + [f"| {nm} | {sum(bool(f(r)) for r in rows)} | {100*sum(bool(f(r)) for r in rows)/n:.0f}% |" for nm, f in combos.items()]
        exc = {}; 
        for A_, B_, C_ in itertools.product((0, 1), repeat=3):
            exc[(A_, B_, C_)] = sum((bool(a(r)), bool(b(r)), bool(c(r))) == (bool(A_), bool(B_), bool(C_)) for r in rows)
        o["exclusive"] = {"".join(map(str, key)): v for key, v in exc.items()}
        uniq = {"A": exc[(1, 0, 0)], "B": exc[(0, 1, 0)], "C": exc[(0, 0, 1)]}; none = exc[(0, 0, 0)]
        L += ["", f"Regions at k=3 (A,B,C membership): only A {uniq['A']}, only B {uniq['B']}, only C {uniq['C']}, A&B only {exc[(1,1,0)]}, A&C only {exc[(1,0,1)]}, B&C only {exc[(0,1,1)]}, all three {exc[(1,1,1)]}, none {none}. Unique recoveries (by component alone): A {uniq['A']}, B {uniq['B']}, C {uniq['C']}.", ""]
        L += ["Incremental benefit: A = %d, +B = %d, +C(k=3) = %d of %d." % (sum(a(r) for r in rows), sum(a(r) or b(r) for r in rows), sum(a(r) or b(r) or c(r) for r in rows), n), ""]
    L += ["### Does the gain depend on the ranking inside C? (A + B + C with different rankings, same budget)", "", "| k | A+B only | + sensitivity | + first-mentioned | + last-mentioned | + random (exact expectation) | extra questions |", "|---|---|---|---|---|---|---|"]
    base = sum(r["A"] or r["B"] for r in rows)
    for k in KS:
        sv = sum(r["A"] or r["B"] or r[f"C_sens_{k}"] for r in rows); fi = sum(r["A"] or r["B"] or r[f"C_first_{k}"] for r in rows); la = sum(r["A"] or r["B"] or r[f"C_last_{k}"] for r in rows)
        rd = sum(1.0 if (r["A"] or r["B"]) else r[f"C_rand_{k}"] for r in rows)
        L.append(f"| {k} | {base} ({100*base/n:.0f}%) | {sv} ({100*sv/n:.0f}%) | {fi} ({100*fi/n:.0f}%) | {la} ({100*la/n:.0f}%) | {rd:.1f} ({100*rd/n:.0f}%) | {k} |")
        o[f"union_{k}"] = dict(base=base, sens=sv, first=fi, last=la, random=rd)
    L += ["", "Mean clarifications asked by A per conversation in this population: %.2f; B adds 0-1 question when the extracted model is infeasible/unbounded; C adds k questions per conversation." % np.mean([r["asked_n"] for r in rows]), ""]
    out[m] = o
L += ["## Interpretation", "", "- The judge A contributes most of the coverage; B adds a small unique set (the infeasible/unbounded models); C adds the remaining gain, but the table above shows how much of C's gain survives when the sensitivity ranking is replaced by a trivial ranking with the same budget. If a trivial ranking matches sensitivity, the benefit comes from spending the budget, not from the sensitivity score.", "- These are post-hoc modules on policy-run dialogues; a full removal of A is unavailable offline."]
(R / "ablation_report.md").write_text("\n".join(L) + "\n")
fig, axs = plt.subplots(1, 3, figsize=(6.8, 1.9), sharey=True)
labs = ["none", "C", "B", "B+C", "A", "A+C", "A+B", "A+B+C"]; order = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
for ax, m in zip(axs, names):
    ex = out[m]["exclusive"]; ax.bar(range(8), [ex["".join(map(str, o))] for o in order], color="#1f4e79"); ax.set_xticks(range(8)); ax.set_xticklabels(labs, rotation=60, fontsize=6); ax.set_title(f"{m} (n={out[m]['n']})", fontsize=7); ax.tick_params(labelsize=6.5)
axs[0].set_ylabel("errors in exactly this region", fontsize=6.5); fig.tight_layout(); fig.savefig(R / "ablation_overlap.pdf"); plt.close(fig)
json.dump(out, open(R / "ablation_stats.json", "w"), indent=1, default=float); print("ablation done")
