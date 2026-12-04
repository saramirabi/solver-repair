"""Phase 3 (offline part): harmonised strict vs wording-relaxed analysis of the matched erroneous/clean pairs, for ONE provider (env PB_PROVIDER = openai|gemini|anthropic).
Read-only on every frozen artifact. Strict = VALID_PAIR as recorded in each arm's frozen manifest (unchanged). Wording-relaxed (POST HOC sensitivity) = strict plus REVIEW pairs whose
ONLY failed check is the wording check "client does not refer to 'the problem statement'". FAILED pairs, pairs with any other failed check, and the 11 Gemini baseline pairs with the
phase-continuation defect are never admitted. No previously excluded pair is accepted automatically into the strict set."""
import json, os, sys, collections
from pathlib import Path
import numpy as np
CG = Path("experiments/conversation_generation"); sys.path.insert(0, str(CG / "src"))
import clean_pipeline as P, clean_pair_stats as C, policy_pair_stats as PS   # noqa: E402
BP = os.environ.get("PB_PROVIDER", "openai"); NAME = {"openai": "gpt", "gemini": "gemini", "anthropic": "claude"}[BP]; S2 = CG / "results" / "study2"
WORD = "client does not refer to 'the problem statement'"
def man(d): return {m["original_conversation_id"]: m for m in map(json.loads, open(S2 / d / "pairing_manifest.jsonl"))}
def tier(m):
    st = m.get("validation_status"); fc = m.get("failed_checks") or []
    if st == "VALID_PAIR": return "strict"
    if st == "REVIEW" and fc and all(c.startswith(WORD) for c in fc): return "wording_only"
    if st in ("REVIEW", "FAILED"): return "other_check_failed"
    return "not_generated"
def net(rows, e="e", c="c"): return C.stats([dict(r, e=r[e], c=r[c]) for r in rows]) if rows else None
out = dict(provider=BP)
# baseline arm
P.configure(BP); brows, _ = C.load_pairs(BP); bm = man(f"{NAME}_baseline_clean")
for r in brows: r["tier"] = tier(bm[r["conv_id"]])
# policy arm
prows, pman = PS.load(S2 / f"{NAME}_promptb_clean"); pm = {m["original_conversation_id"]: m for m in pman}
for r in prows: r["tier"] = tier(pm[r["conv_id"]])
att = lambda M: dict(collections.Counter(("excluded_at_matching: " + (m.get("exclusion_reason") or "")[:60]) if m.get("matching_status") != "ELIGIBLE" else tier(m) for m in M.values()))
out["attrition"] = dict(baseline=att(bm), policy=att(pm))
for lab, ok in (("strict", ("strict",)), ("wording_relaxed", ("strict", "wording_only"))):
    b = [r for r in brows if r["tier"] in ok]; p = [r for r in prows if r["tier"] in ok]; bmap = {r["problem_id"]: r for r in b}; common = [r for r in p if r["problem_id"] in bmap]
    d = dict(baseline_agent=net(b), policy_prompt_b=net(p, "pb_err", "pb_clean"), policy_agent=net(p), n_common=len(common))
    if common:
        bc = [bmap[r["problem_id"]] for r in common]; d["common_policy_agent"] = net(common); d["common_baseline_agent"] = net(bc); d["common_prompt_b"] = net(common, "pb_err", "pb_clean")
        dd = [(r["e"] - r["c"]) - (q["e"] - q["c"]) for r, q in zip(common, bc)]; p_, pos, neg = PS.sign_p(dd); d["delta_D_agent"] = dict(ci=PS.diff_boot(dd), sign_p=p_, policy_larger=pos, baseline_larger=neg, tied=len(dd) - pos - neg)
        d["delta_clean_asking"] = PS.diff_boot([r["c"] - q["c"] for r, q in zip(common, bc)]); d["delta_erroneous_asking"] = PS.diff_boot([r["e"] - q["e"] for r, q in zip(common, bc)])
    out[lab] = d
(Path(__file__).resolve().parent / "results").mkdir(exist_ok=True)
(Path(__file__).resolve().parent / "results" / f"harmonised_{NAME}.json").write_text(json.dumps(out, indent=1, default=float)); print(NAME, "ok", {k: (out[k]["baseline_agent"]["n"], out[k]["policy_agent"]["n"], out[k]["n_common"]) for k in ("strict", "wording_relaxed")})
