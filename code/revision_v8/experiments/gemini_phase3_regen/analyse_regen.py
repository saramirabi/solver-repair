"""Gemini baseline matched control: frozen strict sample (103, v2) versus strict + regenerated phase-aware pairs that pass (PROTOCOL.md). Offline."""
import json, sys
from pathlib import Path
CG = Path("experiments/conversation_generation"); sys.path.insert(0, str(CG / "src"))
import clean_pipeline as P, clean_pair_stats as C, build_clean_comparison as B   # noqa: E402
HERE = Path(__file__).resolve().parent; P.configure("gemini"); S = P.load_sources(); rows, _ = C.load_pairs("gemini")
strict = [r for r in rows if r["status"] == "VALID_PAIR"]; new = []
for f in sorted((HERE / "conversations").glob("G*_validation.json")):
    cid = f.name.split("_")[0]; val = json.load(open(f)); rec = json.load(open(HERE / "conversations" / f"{cid}.json")); err = json.load(open(CG / "private" / "Gemini_output" / f"{cid}.json"))["dialogue"]; t = rec["target_message_index"]; meta = P.build_meta(cid, S)
    ag = lambda dl: [x["Agent"] for x in dl[t + 1:] if "Agent" in x]
    q = lambda dl: sum(bool(B.CONFIRM.search(x["Agent"])) and "?" in x["Agent"] for x in dl if "Agent" in x)
    new.append(dict(qe=q(err), qc=q(rec["dialogue"]), te=sum("Agent" in x for x in err), tc=sum("Agent" in x for x in rec["dialogue"]), conv_id=cid, problem_id=rec["problem_id"], family=rec["family"], label=rec["evaluator_label"], status=val["validation_status"], failed=val["failed_checks"], e=int(B.asks_about_target(ag(err), meta)), c=int(B.asks_about_target(ag(rec["dialogue"]), meta))))
import generate as G
STOP = "stopping condition consistent"
def stop_whole(rec):
    D = rec["dialogue"]; fl = rec["gen_flags"]; na = sum("Agent" in m for m in D)
    return any(G.FAREWELL1 in m.get("Agent", "") for m in D) and bool(fl.get("p1_ended_by_agent")) and (bool(fl.get("p3_ended_by_agent")) or na >= 10)
for r in new:
    rec = json.load(open(HERE / "conversations" / f"{r['conv_id']}.json")); other = [c for c in r["failed"] if not c.startswith(STOP)]
    r["posthoc_valid"] = (not other) and stop_whole(rec)
ok = [r for r in new if r["status"] == "VALID_PAIR"]; ph = [r for r in new if r["posthoc_valid"]]; R = dict(strict=C.stats(strict), regenerated=dict(n=len(new), valid=len(ok), statuses={r["conv_id"]: [r["status"], r["failed"], r["family"], r["e"], r["c"]] for r in new}))
if ok: R["strict_plus_regenerated"] = C.stats(strict + ok)
R["posthoc_valid"] = len(ph); R["posthoc_regenerated_only"] = dict(n=len(ph), asked_erroneous=sum(r["e"] for r in ph), asked_clean=sum(r["c"] for r in ph))
if ph: R["strict_plus_posthoc"] = C.stats(strict + ph)
f_ = lambda s: f"{s['e']}/{s['n']} vs {s['c']}/{s['n']}: net {100*s['net'][0]:+.1f} [{100*s['net'][1]:+.1f}, {100*s['net'][2]:+.1f}], McNemar p = {s['mcnemar_p']:.3g}"
L = ["# Gemini baseline matched control: phase-aware regeneration of 11 pairs", "", f"- Frozen strict sample (v2, primary): {f_(R['strict'])}", f"- Regenerated: {len(new)} of 11; valid {len(ok)}.", ""] + [f"  - {k}: {v[0]} {v[1] or ''} ({v[2]}; asked erroneous {v[3]}, clean {v[4]})" for k, v in R["regenerated"]["statuses"].items()]
if ok: L += ["", f"- Strict + regenerated valid pairs (post-hoc correction, separate sample): {f_(R['strict_plus_regenerated'])}"]
L += ["", f"- POST HOC (stopping check evaluated over the whole dialogue; decided after seeing the results): {len(ph)} of {len(new)} pass every other check; among them the baseline agent asked about the erroneous answer in {sum(r['e'] for r in ph)} and about the correct answer in {sum(r['c'] for r in ph)}."]
if ph: L += [f"- Strict + post-hoc regenerated pairs (n = {len(strict) + len(ph)}): {f_(R['strict_plus_posthoc'])}"]
(HERE / "results.json").write_text(json.dumps(R, indent=1, default=float)); (HERE / "results.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
