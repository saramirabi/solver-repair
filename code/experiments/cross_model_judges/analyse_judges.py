"""Phase 4 analysis: 3 x 3 matrix (dialogue source x judge model) of Prompt B decisions on frozen erroneous / clean target answers. Offline; reads outputs/judge_<provider>.jsonl.
Samples: strict (VALID_PAIR) and wording-relaxed (also REVIEW pairs whose only failed check is the 'problem statement' wording), as in experiments/matched_control_revision.
Paired comparisons use the pairs judged by BOTH judges being compared. Exploratory, post hoc; one judge call per input (no repeat-sampling variance)."""
import json, sys, collections, itertools
from math import comb
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; RES = HERE / "results"; RES.mkdir(exist_ok=True); SEED = 20271113; WORD = "client does not refer to 'the problem statement'"
J = [j for j in ("openai", "gemini", "anthropic") if (OUT / f"judge_{j}.jsonl").exists()]; SRC = ("gpt", "gemini", "claude"); OWN = {"gpt": "openai", "gemini": "gemini", "claude": "anthropic"}
if not J: sys.exit("no judge outputs yet (Not Run)")
def boot(x):
    x = np.asarray(x, float); rng = np.random.default_rng(SEED); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
D = {}; meta = {}
for j in J:
    for r in map(json.loads, open(OUT / f"judge_{j}.jsonl")):
        D[(j, r["source"], r["conv_id"], r["side"])] = r["decision"]; meta[(r["source"], r["conv_id"])] = r
def ok(m, relaxed): return m["validation_status"] == "VALID_PAIR" or (relaxed and m["validation_status"] == "REVIEW" and m["failed_checks"] and all(c.startswith(WORD) for c in m["failed_checks"]))
R = {}; L = ["# Cross-model generalisation of the Prompt B judge (frozen dialogues, frozen target answers)", "", f"Judges available: {J}. One call per input. PARSE_ERROR counts as not CLARIFY and is reported.", ""]
for relaxed in (False, True):
    lab = "wording_relaxed" if relaxed else "strict"; R[lab] = {}; L += [f"## {lab}", "", "| Dialogue source | Judge | n | CLARIFY on erroneous | on clean | Net D [95% CI] | McNemar p | parse errors | consequential: recall / clean |", "|---|---|---|---|---|---|---|---|---|"]
    for s in SRC:
        ids = [c for (src, c), m in meta.items() if src == s and ok(m, relaxed)]
        for j in J:
            pr = [c for c in ids if (j, s, c, "erroneous") in D and (j, s, c, "clean") in D]
            if not pr: continue
            e = [int(D[(j, s, c, "erroneous")] == "CLARIFY") for c in pr]; cl = [int(D[(j, s, c, "clean")] == "CLARIFY") for c in pr]; d = [a - b for a, b in zip(e, cl)]; ci = boot(d)
            pe = sum(D[(j, s, c, sd)] == "PARSE_ERROR" for c in pr for sd in ("erroneous", "clean")); q = [i for i, c in enumerate(pr) if meta[(s, c)]["label"] == "REQUIRED"]
            fam = {f: [sum(e[i] for i, c in enumerate(pr) if meta[(s, c)]["family"] == f), sum(cl[i] for i, c in enumerate(pr) if meta[(s, c)]["family"] == f), sum(meta[(s, c)]["family"] == f for c in pr)] for f in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC")}
            R[lab][f"{s}|{j}"] = dict(n=len(pr), e=sum(e), c=sum(cl), net=ci, p=mcn(sum(v == 1 for v in d), sum(v == -1 for v in d)), parse_errors=pe, within_model=OWN[s] == j, family=fam, cons_n=len(q), cons_e=sum(e[i] for i in q), cons_c=sum(cl[i] for i in q))
            L.append(f"| {s} | {j}{' (same family)' if OWN[s] == j else ''} | {len(pr)} | {sum(e)} ({100*np.mean(e):.1f}%) | {sum(cl)} ({100*np.mean(cl):.1f}%) | {100*ci[0]:+.1f} [{100*ci[1]:+.1f}, {100*ci[2]:+.1f}] | {R[lab][f'{s}|{j}']['p']:.2g} | {pe} | {sum(e[i] for i in q)}/{len(q)} / {sum(cl[i] for i in q)}/{len(q)} |")
    L += ["", "Paired judge comparisons on identical pairs (difference in per-pair discrimination, erroneous minus clean; exact sign test) and agreement (Cohen's kappa on all decisions):", "", "| Dialogue source | Judge A | Judge B | n | D(A) minus D(B) [95% CI] | sign p | kappa |", "|---|---|---|---|---|---|---|"]
    for s in SRC:
        ids = [c for (src, c), m in meta.items() if src == s and ok(m, relaxed)]
        for a, b in itertools.combinations(J, 2):
            pr = [c for c in ids if all((x, s, c, sd) in D for x in (a, b) for sd in ("erroneous", "clean"))]
            if not pr: continue
            f = lambda j, c: int(D[(j, s, c, "erroneous")] == "CLARIFY") - int(D[(j, s, c, "clean")] == "CLARIFY"); d = [f(a, c) - f(b, c) for c in pr]; ci = boot(d)
            xa = [int(D[(a, s, c, sd)] == "CLARIFY") for c in pr for sd in ("erroneous", "clean")]; xb = [int(D[(b, s, c, sd)] == "CLARIFY") for c in pr for sd in ("erroneous", "clean")]; po = np.mean([u == v for u, v in zip(xa, xb)]); pe_ = np.mean(xa) * np.mean(xb) + (1 - np.mean(xa)) * (1 - np.mean(xb)); k = (po - pe_) / (1 - pe_) if pe_ < 1 else float("nan")
            R[lab][f"cmp|{s}|{a}|{b}"] = dict(n=len(pr), diff=ci, p=mcn(sum(v > 0 for v in d), sum(v < 0 for v in d)), kappa=float(k)); L.append(f"| {s} | {a} | {b} | {len(pr)} | {100*ci[0]:+.1f} [{100*ci[1]:+.1f}, {100*ci[2]:+.1f}] | {R[lab][f'cmp|{s}|{a}|{b}']['p']:.3g} | {k:.2f} |")
    L.append("")
(RES / "cross_judge_stats.json").write_text(json.dumps(R, indent=1)); (RES / "cross_judge_report.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
