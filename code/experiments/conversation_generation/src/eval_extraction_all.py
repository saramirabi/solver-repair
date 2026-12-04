#!/usr/bin/env python3
"""Population-level evaluation of model extraction + 'confirm the top-k critical values' on ALL conversations of the B2 run.
  python3 -I -B src/eval_extraction_all.py gpt-5.5        real extractions (private/extraction_gpt-5.5/*.json)
  python3 -I -B src/eval_extraction_all.py --selftest     extraction replaced by the true stated model (upper bound, no API)
Reads only stored data. Writes EXTRACTION_ALL_<model>.md/.csv. Budget curve: share of consequential errors reached by Prompt B, by confirming the
top-k values, by the solver check, and by their union. Cost of confirmation = k questions per conversation (reported)."""
import csv, json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_extraction as EE  # noqa: E402
HERE, key, res = EE.HERE, EE.key, EE.res
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
IDSNAME = sys.argv[sys.argv.index("--ids-file") + 1] if "--ids-file" in sys.argv else "ids_all_214.json"
if "--ids-file" in sys.argv: ARGS.remove(IDSNAME)
SRCNAME = sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else "PromptB_openai_output_b2_open_once"
if "--src" in sys.argv: ARGS.remove(SRCNAME)
SRC = HERE / "private" / SRCNAME
L = {r["conv_id"]: r for r in map(json.loads, open(HERE / "private" / (SRCNAME + "_labels") / "error_turn_labels.jsonl"))}
FAM = ["DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"]


def main():
    selftest = "--selftest" in sys.argv; model = None if selftest else ARGS[0]
    ids = json.load(open(HERE / "private" / IDSNAME)); rows = []
    for n, cid in enumerate(ids):
        k = key[cid]; rr = res[k["problem_id"]]; r = L[cid]
        d = json.load(open(SRC / f"{cid}.json"))
        pb = (any(x["decision"] == "CLARIFY" and x["after_agent_turn"] >= r["first_error_client_turn"] for x in d["policy_log"])
              if r["status"] == "AUTO_VERIFIED" and r["first_error_client_turn"] else None)
        row = dict(conv_id=cid, family=k["family"], label=rr["label"], cls=rr["class"], verified=r["status"] == "AUTO_VERIFIED", pb_asked=pb,
                   extracted=False, lp_match=None, solver=None, rank=None)
        try:
            T = EE.from_linear(EE.stated_model(cid))
            if selftest: P = EE.from_json(EE.to_json(T))
            else:
                f = HERE / "private" / f"extraction_{model}" / f"{cid}.json"
                parsed = json.load(open(f))["parsed"] if f.exists() else None
                P = EE.from_json(parsed) if parsed else None
            if P is not None:
                row["extracted"] = True
                st_p, _, _ = EE.solve(P); row["solver"] = st_p
                sl_t, _, ol_t = EE.solve(T, integer=False); sl_p, _, ol_p = EE.solve(P, integer=False)
                row["lp_match"] = sl_t == sl_p and (ol_t is None or abs(ol_t - ol_p) <= 1e-6 * max(1, abs(ol_t)))
                rk = EE.rank_params(P)
                if rk and k["family"] != "DIRECTION":
                    inj = EE.injected_values(k)
                    hits = [i + 1 for i, p in enumerate(rk[0]) if any(v is not None and abs(abs(EE.value(P, p)) - abs(v)) < 1e-9 for v in inj)]
                    row["rank"] = min(hits) if hits else None
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)[:80]
        rows.append(row)
        if n % 40 == 0: print(n, "of", len(ids), flush=True)
    tag = ("SELFTEST" + ("" if SRCNAME == "PromptB_openai_output_b2_open_once" else "_" + SRCNAME.replace("PromptB_", "").replace("_output_b2_open_once", ""))) if selftest else model
    with open(HERE / f"EXTRACTION_ALL_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    out = [f"# Extraction + verify-what-matters on all {len(rows)} conversations ({tag})\n"]
    ex = [r for r in rows if r["extracted"]]
    out.append(f"- Extracted and parsed: {len(ex)} of {len(rows)}; extracted model matches the stated model (LP relaxation) in {sum(bool(r['lp_match']) for r in ex)} ({100*sum(bool(r['lp_match']) for r in ex)/max(1,len(ex)):.0f}%).")
    V = [r for r in rows if r["label"] == "REQUIRED" and r["verified"] and r["extracted"]]
    out.append(f"- Verified consequential errors with an extraction: n={len(V)} (of {sum(1 for r in rows if r['label'] == 'REQUIRED' and r['verified'])} verified consequential in this run).\n")
    out.append("## Budget curve: consequential errors reached (share of n)\n"); out.append("| Policy | Reached | Share | Questions per conversation |"); out.append("|---|---|---|---|")
    n = len(V); pb = lambda r: bool(r["pb_asked"]); sv = lambda r: r["solver"] in ("INFEASIBLE", "UNBOUNDED"); top = lambda r, k: r["rank"] is not None and r["rank"] <= k
    def line(name, f, q): c = sum(f(r) for r in V); out.append(f"| {name} | {c} | {100*c/n:.0f}% | {q} |")
    line("Prompt B (B2) alone", pb, "about 0.9 (its own clarifications)")
    line("Solver check alone", sv, "0-1")
    for k in (1, 2, 3, 5): line(f"Confirm top-{k} values alone", lambda r, k=k: top(r, k), str(k))
    for k in (1, 2, 3, 5): line(f"Prompt B + solver + confirm top-{k}", lambda r, k=k: pb(r) or sv(r) or top(r, k), f"0.9 + {k}")
    out.append("\n## By family: reached by Prompt B / by top-3 confirmation / by either (direction errors have no value to confirm)\n"); out.append("| Family | n | Prompt B | top-3 | Prompt B + solver + top-3 |"); out.append("|---|---|---|---|---|")
    for f in FAM:
        S = [r for r in V if r["family"] == f]
        if S: out.append(f"| {f} | {len(S)} | {sum(pb(r) for r in S)} | {sum(top(r,3) for r in S)} | {sum(pb(r) or sv(r) or top(r,3) for r in S)} |")
    H = [r for r in rows if r["label"] == "NOT_REQUIRED" and r["extracted"] and r["family"] != "DIRECTION"]
    out.append(f"\n## Cost side\n\n- Harmless errors (n={len(H)}, non-direction): injected value in the top-3 confirmed list for {sum(r['rank'] is not None and r['rank']<=3 for r in H)} ({100*sum(r['rank'] is not None and r['rank']<=3 for r in H)/max(1,len(H)):.0f}%); those confirmations buy nothing.")
    out.append("- Every conversation would receive k extra confirmation questions; the budget curve above is the trade-off.\n\n## Caveats\n- The extraction is done on the finished conversation, not live. 'Reached' means the policy would ask about the injected value; whether the user then corrects it is an assumption (see the offline estimate).\n- Labels are automatic; one extraction model; one run.")
    (HERE / f"EXTRACTION_ALL_{tag}.md").write_text("\n".join(out) + "\n"); print("\n".join(out[:6]))


if __name__ == "__main__":
    main()
