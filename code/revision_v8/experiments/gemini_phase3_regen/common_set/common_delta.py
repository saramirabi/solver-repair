"""Gemini policy agent vs baseline agent net discrimination on problems valid in both arms: (a) frozen strict baseline (103, v2), as published (+19.3, 57 problems);
(b) baseline strict + the 11 regenerated phase-aware pairs (post hoc). Policy arm: strict VALID_PAIR (90). Same functions as policy_pair_stats (bootstrap 10,000, seed 20271113; exact sign test). Read-only."""
import json, os, sys
from pathlib import Path
os.environ["PB_PROVIDER"] = "gemini"
CG = Path("experiments/conversation_generation"); sys.path.insert(0, str(CG / "src"))
import clean_pipeline as P, clean_pair_stats as C, policy_pair_stats as PS   # noqa: E402
H = Path(__file__).resolve().parent; S2 = CG / "results" / "study2"
prows, _ = PS.load(S2 / "gemini_promptb_clean"); pol = [r for r in prows if r["status"] == "VALID_PAIR"]
P.configure("gemini"); brows, _ = C.load_pairs("gemini"); base = [r for r in brows if r["status"] == "VALID_PAIR"]
regen = [r for r in json.load(open(H.parent / "results.json"))["regenerated"]["statuses"].items()]
R = json.load(open(H.parent / "results.json")); new = []
sys.path.insert(0, str(H.parent)); 
for cid, (st, failed, fam, e, c) in R["regenerated"]["statuses"].items():
    rec = json.load(open(H.parent / "conversations" / f"{cid}.json")); new.append(dict(conv_id=cid, problem_id=rec["problem_id"], family=fam, e=e, c=c))
def run(brs, tag):
    bmap = {r["problem_id"]: r for r in brs}; common = [r for r in pol if r["problem_id"] in bmap]; bc = [bmap[r["problem_id"]] for r in common]
    dd = [(r["e"] - r["c"]) - (q["e"] - q["c"]) for r, q in zip(common, bc)]; p, pos, neg = PS.sign_p(dd)
    net = lambda rows: PS.diff_boot([r["e"] - r["c"] for r in rows])
    return dict(sample=tag, n_common=len(common), policy_net=net(common), baseline_net=net(bc), delta=PS.diff_boot(dd), sign_p=p, policy_larger=pos, baseline_larger=neg, tied=len(dd) - pos - neg, added_from_regen=sum(1 for r in common if r["problem_id"] in {x["problem_id"] for x in new}))
out = [run(base, "frozen strict baseline (v2, 103)"), run(base + new, "strict + 11 regenerated (post hoc)")]
(H / "results.json").write_text(json.dumps(out, indent=1, default=float))
for o in out: print(o["sample"], "| common", o["n_common"], "(regen in common:", o["added_from_regen"], ") | policy net %+.1f, baseline net %+.1f | delta %+.1f [%+.1f, %+.1f], sign p %.3g (%d/%d/%d)" % (100*o["policy_net"][0], 100*o["baseline_net"][0], *[100*x for x in o["delta"]], o["sign_p"], o["policy_larger"], o["baseline_larger"], o["tied"]))
