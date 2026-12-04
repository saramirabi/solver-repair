"""Phase 7: dialogue-quality sensitivity analysis (all models; Claude is the focus). Strata are defined on the dialogue of each run:
1 all, 2 normal ending, 3 no statement leakage, 4 both. The full-sample results remain the primary descriptive analysis; strata are sensitivity analyses (conditioning on dialogue quality can induce selection bias)."""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
R = C.RES; names = list(C.MODELS); D = {m: C.load_model(m) for m in names}
STR = {"1 all dialogues": lambda x: True, "2 ended normally": lambda x: x["normal"], "3 no statement leakage": lambda x: not x["mention"], "4 both (clean)": lambda x: x["normal"] and not x["mention"]}
L = ["# Dialogue-quality report", "", "Quality criteria: (i) the agent ended the first phase with its farewell (not the 10-turn cap); (ii) no client message mentions the problem statement (`the problem statement`, `the problem says`, `the information I have`). Strata are sensitivity analyses; the full sample is the primary descriptive result. Conditioning on quality can bias the comparison (selection on a post-treatment variable); see the last section.", "",
     "## Quality characteristics across models", "", "| Model | Run | Dialogues | Ended normally | No leakage | Both | Mean agent turns |", "|---|---|---|---|---|---|---|"]
for m in names:
    for run in ("base", "pol"):
        xs = [r[run] for r in D[m].values() if r[run]]; n = len(xs)
        L.append(f"| {m} | {'baseline' if run == 'base' else 'policy'} | {n} | {sum(x['normal'] for x in xs)} ({100*sum(x['normal'] for x in xs)/n:.0f}%) | {sum(not x['mention'] for x in xs)} ({100*sum(not x['mention'] for x in xs)/n:.0f}%) | {sum(x['normal'] and not x['mention'] for x in xs)} ({100*sum(x['normal'] and not x['mention'] for x in xs)/n:.0f}%) | {np.mean([x['agent_turns'] for x in xs]):.1f} |")
L += ["", "## Policy-run metrics within quality strata (verified errors; policy native decision)", "", "| Model | Stratum | Dialogues | Verified consequential | Policy asked about | Verified harmless | Harmless asked | Consequential share of verified |", "|---|---|---|---|---|---|---|---|"]
out = {}
for m in names:
    for sn, f in STR.items():
        rows = [r for r in D[m].values() if r["pol"] and f(r["pol"])]; vc = [r for r in rows if r["pol"]["verified"] and r["cat"] == "cons"]; vh = [r for r in rows if r["pol"]["verified"] and r["cat"] == "harm"]
        a = sum(r["pol"]["pb"] for r in vc); h = sum(r["pol"]["pb"] for r in vh); share = len(vc) / max(1, len(vc) + len(vh))
        ci = ""
        if len(vc) >= 10: e, lo, hi = C.boot_ci([r["pol"]["pb"] for r in vc]); ci = f" [{100*lo:.0f}, {100*hi:.0f}]"
        L.append(f"| {m} | {sn} | {len(rows)} | {len(vc)} | {a} ({100*a/max(1,len(vc)):.0f}%{ci}) | {len(vh)} | {h} | {100*share:.0f}% |"); out[(m, sn)] = (len(rows), len(vc))
L += ["", "Rows with fewer than 10 verified consequential errors carry no interval and should be read as counts only.", "", "## Paired baseline vs policy where BOTH runs satisfy the stratum criterion", "", "| Model | Stratum | Paired consequential (n) | Baseline asked (keyword) | Policy asked (native) | Difference [95% CI] | Exact McNemar p |", "|---|---|---|---|---|---|---|"]
for m in names:
    for sn, f in STR.items():
        pc = [r for r in C.paired(D[m]) if f(r["base"]) and f(r["pol"])]; n = len(pc)
        if n < 5: L.append(f"| {m} | {sn} | {n} | n/a | n/a | not estimable (n<5) | n/a |"); continue
        b = np.array([r["base"]["lenient"] for r in pc], float); p = np.array([r["pol"]["pb"] for r in pc], float); d = C.boot_ci(p - b) if n >= 10 else None
        n10 = int(((b == 1) & (p == 0)).sum()); n01 = int(((b == 0) & (p == 1)).sum())
        L.append(f"| {m} | {sn} | {n} | {b.sum():.0f} ({100*b.mean():.0f}%) | {p.sum():.0f} ({100*p.mean():.0f}%) | " + (f"{100*d[0]:+.0f} [{100*d[1]:+.0f}, {100*d[2]:+.0f}]" if d else "n<10: no interval") + f" | {C.mcnemar_exact(n10, n01):.2g} |")
L += ["", "## Verification coverage within strata (policy-run quality; judge + solver + top-3)", "", "| Model | Stratum | n | Coverage |", "|---|---|---|---|"]
for m in names:
    ext = C.read_ext(m)
    for sn, f in STR.items():
        ids = [cid for cid, r in D[m].items() if r["pol"] and f(r["pol"])]; V = [ext[c] for c in ids if c in ext and ext[c]["label"] == "REQUIRED" and ext[c]["verified"] == "True" and ext[c]["extracted"] == "True"]
        u = sum(x["pb_asked"] == "True" or x["solver"] in ("INFEASIBLE", "UNBOUNDED") or (x["rank"] not in ("", None) and float(x["rank"]) <= 3) for x in V)
        L.append(f"| {m} | {sn} | {len(V)} | " + (f"{u}/{len(V)} ({100*u/len(V):.0f}%)" if V else "n/a") + " |")
L += ["", "## Who ends up in the clean stratum? (selection check, Claude policy run)", ""]
for m in ("Claude",):
    allr = [r for r in D[m].values() if r["pol"]]; clean = [r for r in allr if STR["4 both (clean)"](r["pol"])]
    L += ["| Family | All dialogues | Clean dialogues |", "|---|---|---|"] + [f"| {f} | {sum(r['family']==f for r in allr)} | {sum(r['family']==f for r in clean)} |" for f in C.FAM] + ["", f"Consequential share: all {100*np.mean([r['cat']=='cons' for r in allr]):.0f}%, clean {100*np.mean([r['cat']=='cons' for r in clean]):.0f}% (n={len(clean)}). Verified share: all {100*np.mean([r['pol']['verified'] for r in allr]):.0f}%, clean {100*np.mean([r['pol']['verified'] for r in clean]):.0f}%.", ""]
L += ["## Does the Claude improvement survive?", "", "- Full sample: the policy-native improvement is positive with an interval above zero (statistical report), but the like-for-like keyword comparison is not significant for Claude.", "- Restricted to dialogues that ended normally or without leakage the paired sample shrinks sharply (table above); where an interval is shown it is wide. In the clean stratum the sample is too small for inference.", "- Dialogue quality is itself affected by the agent's behaviour (an agent that keeps confirming reaches the turn cap), so restricting on it is a selection on the outcome-related process; the restricted estimates are therefore not unbiased estimates of the full-population effect.", "- This analysis does not show that Claude performs better or worse than another model; agent, client, judge and extraction models differ together and dialogue quality differs by model."]
(R / "quality_report.md").write_text("\n".join(L) + "\n"); print("quality done")
