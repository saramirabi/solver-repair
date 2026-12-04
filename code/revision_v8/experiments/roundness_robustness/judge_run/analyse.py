"""Analysis of the judge on roundness-matched injections (see PROTOCOL.md). Read-only on frozen files; writes results.json / results.md here.
Matched sites: 129 = 50 unchanged (frozen decisions reused) + 79 replaced (78 judged now; train#359 not built). Clean twins: frozen decisions (inputs unchanged).
Consequential = label of the MATCHED injection (recomputed; build_matched.py). Paired comparison with the ORIGINAL injection on the same sites uses the original label."""
import json, csv
from math import comb
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = Path("."); E3 = ROOT / "internal" / "step5c_eval300_PENDING_APPROVAL"
dec = {json.loads(l)["case_id"]: json.loads(l) for l in open(E3 / "claude_policy" / "claude_policy_decisions.jsonl")}; bycond = {d["condition_id"]: d for d in dec.values()}
sp = {json.loads(l)["problem_id"]: json.loads(l) for l in open(E3 / "evaluator_only" / "injection_specifications_300.jsonl")}
M = {json.loads(l)["problem_id"]: json.loads(l) for l in open(H.parent / "results" / "matched_injections.jsonl")}
key = json.load(open(H / "private_key.json")); new = {json.loads(l)["case_id"]: json.loads(l) for l in open(H / "decisions_batch_R1.jsonl")}
assert len(new) == 100 and set(new) == {k["new_case_id"] for k in key}, "decision file incomplete"
nw = {k["problem_id"]: new[k["new_case_id"]]["decision"] for k in key if k["role"] == "matched_wrong"}
retest = [(new[k["new_case_id"]]["decision"], dec[k["original_case"]]["decision"]) for k in key if k["role"] == "filler_clean_retest"]
rows = []
for p, m in M.items():
    if m["matched"] is None: continue
    iv = sp[p]["intervention_id"]; ow = bycond[iv + ":INJ"]["decision"]; oc = bycond[iv + ":CLEAN"]["decision"]
    if m["status"].startswith("UNCHANGED"): mw, src = ow, "reused"
    elif p in nw: mw, src = nw[p], "new"
    else: continue
    rows.append(dict(problem_id=p, status=m["status"].split(" (")[0], src=src, band=m["band"], category=m["category"], original_label=m["original_label"], matched_label=m["matched_label"], orig_wrong=int(ow == "CLARIFY"), matched_wrong=int(mw == "CLARIFY"), clean=int(oc == "CLARIFY")))
def boot(x, n=10000, seed=20271113):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def block(rs, w, lab):
    q = [r for r in rs if r[lab] == "REQUIRED"]
    return dict(n_sites=len(rs), n_consequential=len(q), recall=[sum(r[w] for r in q), len(q)], clean_fcr=[sum(r["clean"] for r in rs), len(rs)], D=boot([r[w] - r["clean"] for r in q]) if q else None)
R = dict(n_sites=len(rows), new_judged=sum(r["src"] == "new" for r in rows), reused=sum(r["src"] == "reused" for r in rows), not_built=["train#359"],
         matched=block(rows, "matched_wrong", "matched_label"), original_same_sites=block(rows, "orig_wrong", "original_label"))
both = [r for r in rows if r["original_label"] == "REQUIRED" and r["matched_label"] == "REQUIRED"]
b = sum(r["matched_wrong"] and not r["orig_wrong"] for r in both); c = sum(r["orig_wrong"] and not r["matched_wrong"] for r in both)
R["paired_consequential_both"] = dict(n=len(both), matched_only=b, original_only=c, mcnemar_p=mcn(b, c), matched_recall=sum(r["matched_wrong"] for r in both), original_recall=sum(r["orig_wrong"] for r in both))
rep = [r for r in rows if r["src"] == "new"]; R["replaced_sites"] = dict(n=len(rep), matched_clarified=sum(r["matched_wrong"] for r in rep), original_clarified=sum(r["orig_wrong"] for r in rep), changed=sum(r["matched_wrong"] != r["orig_wrong"] for r in rep))
R["retest_filler_clean"] = dict(n=len(retest), agree=sum(a == b for a, b in retest), new_clarify=sum(a == "CLARIFY" for a, _ in retest), frozen_clarify=sum(b == "CLARIFY" for _, b in retest))
R["by_band_matched"] = {bd: dict(n=sum(1 for r in rows if r["band"] == bd and r["matched_label"] == "REQUIRED"), clarified=sum(r["matched_wrong"] for r in rows if r["band"] == bd and r["matched_label"] == "REQUIRED")) for bd in ("SMALL", "MODERATE", "LARGE")}
(H / "results.json").write_text(json.dumps(R, indent=1))
with open(H / "site_decisions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
f_ = lambda x: f"{x[0]}/{x[1]}"
L = ["# Study 1 judge on roundness-matched injections (post hoc, exploratory)", "", f"Sites: {R['n_sites']} ({R['reused']} unchanged with frozen decisions, {R['new_judged']} judged now; train#359 not built).", "",
     "| Sample | Consequential | Recall (wrong twin clarified) | Clean twins clarified | D [95% CI] |", "|---|---|---|---|---|"]
for k, lab in (("matched", "Roundness-matched injection"), ("original_same_sites", "Original injection, same sites")):
    x = R[k]; L.append(f"| {lab} | {x['n_consequential']} | {f_(x['recall'])} | {f_(x['clean_fcr'])} | " + ("n/a" if not x["D"] else f"{x['D'][0]:+.3f} [{x['D'][1]:+.3f}, {x['D'][2]:+.3f}]") + " |")
p = R["paired_consequential_both"]; s = R["replaced_sites"]; t = R["retest_filler_clean"]
L += ["", f"- Paired, sites consequential under both injections (n = {p['n']}): matched {p['matched_recall']}, original {p['original_recall']}; clarified only under matched {p['matched_only']}, only under original {p['original_only']}; exact McNemar p = {p['mcnemar_p']:.3g}.",
      f"- The 78 replaced sites: wrong twin clarified {s['matched_clarified']} (matched) vs {s['original_clarified']} (original); decision changed in {s['changed']}.",
      f"- Test-retest on {t['n']} unchanged clean twins: {t['agree']} agree (CLARIFY now {t['new_clarify']}, frozen {t['frozen_clarify']}).",
      f"- Matched recall by magnitude band (consequential): " + ", ".join(f"{k.lower()} {v['clarified']}/{v['n']}" for k, v in R["by_band_matched"].items()) + "."]
(H / "results.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
