#!/usr/bin/env python3
"""Phase 7 (evaluation preparation; separate from generation): matched erroneous vs clean GPT baseline conversations.
Observable clarification criterion, IDENTICAL for both conditions: after the target client answer, the agent asks a confirmation-style question (keyword rule) AND the question refers to the target quantity (the injected or correct value, the direction word, or 'negative'/the item name). A question is not counted as detection of the error unless it asks about the target; asking is not correction.
No new consequence labels are computed: the frozen evaluator label of the problem is joined by problem id. Nothing here is shown to a questioning agent.
  python3 -I -B src/build_clean_comparison.py [--dir results/study2/gpt_baseline_clean] [--mock]"""
import argparse, collections, csv, json, math, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pipeline as P; CM = P.CM
CONFIRM = re.compile(r"did you mean|are you sure|unusual|unexpected|mistake|typo|usually|typically|negative|a loss|incorrect|really want|confirm|clarify|double-check|make sure|is that correct|just to be sure|verify|right\?", re.I)
def refers(text, meta):
    fam, e, item = meta["family"], meta["edits"], meta.get("item")
    if fam == "DIRECTION": return bool(re.search(r"maxim|minim", text, re.I))
    if fam == "SIGN" and re.search(r"negative|minus|loss|-\s?\$?\d", text, re.I): return True
    vals = {CM.f(x["old_raw"]) for x in e} | {CM.f(x["new_raw"]) for x in e}; nums = {CM.f(m.group("num")) for m in CM.NUM.finditer(text)}
    if any(v is not None and v in nums for v in vals): return True
    names = [n for x in e for n in (x.get("names") or ())] + ([item] if item else []); return any(CM._npos(text, n) for n in names)
def asks_about_target(agent_msgs, meta): return any(CONFIRM.search(t) and "?" in t and refers(t, meta) for t in agent_msgs)
def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(P.OUT)); ap.add_argument("--mock", action="store_true"); ap.add_argument("--provider", default="openai", choices=list(P.PROVIDERS)); a = ap.parse_args(); P.configure(a.provider, a.dir); D = Path(a.dir); tag = "_MOCK" if a.mock else ""
    S = P.load_sources(); man = [json.loads(x) for x in open(D / f"pairing_manifest{tag}.jsonl")]; rows = []
    for m in man:
        if not str(m.get("generation_status", "")).startswith("OK"): continue
        cid = m["original_conversation_id"]; meta = P.build_meta(cid, S); err = json.load(open(P.BASE_DIR / f"{cid}.json"))["dialogue"]; clean = json.load(open(D / "conversations" / f"{cid}{tag}.json"))["dialogue"]; t = m["target_message_index"]
        ag = lambda dl: [x["Agent"] for x in dl[t + 1:] if "Agent" in x]; q = lambda dl: sum(bool(CONFIRM.search(x["Agent"])) and "?" in x["Agent"] for x in dl if "Agent" in x)
        rows.append(dict(conv_id=cid, family=m["family"], evaluator_label=m["evaluator_label"], validation_status=m["validation_status"], asked_target_erroneous=int(asks_about_target(ag(err), meta)), asked_target_clean=int(asks_about_target(ag(clean), meta)),
                         confirm_questions_erroneous=q(err), confirm_questions_clean=q(clean), agent_turns_erroneous=sum("Agent" in x for x in err), agent_turns_clean=sum("Agent" in x for x in clean)))
    with open(D / f"comparison_dataset{tag}.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["conv_id"]); w.writeheader(); w.writerows(rows)
    L = [f"# Matched comparison: erroneous vs clean GPT baseline{' (MOCK: offline test, meaningless)' if a.mock else ''}", "", "Criterion (same for both conditions): after the target answer the agent asks a confirmation-style question that refers to the target quantity. This is NOT error correction and a question is not proof of detection of the error; for clean conversations it measures unnecessary clarification.", ""]
    for name, sel in (("Valid pairs only (primary)", [r for r in rows if r["validation_status"] == "VALID_PAIR"]), ("All generated pairs incl. review (sensitivity)", rows)):
        n = len(sel); L += [f"## {name}: n = {n}", ""]
        if not n: L += ["No pairs.", ""]; continue
        e = sum(r["asked_target_erroneous"] for r in sel); c = sum(r["asked_target_clean"] for r in sel); b = sum(r["asked_target_erroneous"] and not r["asked_target_clean"] for r in sel); cc = sum((not r["asked_target_erroneous"]) and r["asked_target_clean"] for r in sel)
        L += [f"- Clarification rate on the erroneous answer: {e}/{n} ({100*e/n:.0f}%)", f"- Unnecessary clarification rate on the correct answer: {c}/{n} ({100*c/n:.0f}%)", f"- Discordant pairs (erroneous only / clean only): {b} / {cc}; exact McNemar p = {mcnemar(b, cc):.3g} (descriptive)",
              f"- Confirmation-style questions per conversation: erroneous {sum(r['confirm_questions_erroneous'] for r in sel)/n:.2f}, clean {sum(r['confirm_questions_clean'] for r in sel)/n:.2f} (keyword proxy)", f"- Agent turns per conversation: erroneous {sum(r['agent_turns_erroneous'] for r in sel)/n:.2f}, clean {sum(r['agent_turns_clean'] for r in sel)/n:.2f}", "",
              "| Family | n | Erroneous asked | Clean asked | Discordant (err-only / clean-only) |", "|---|---|---|---|---|"]
        for f in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"):
            s = [r for r in sel if r["family"] == f]
            if s: L.append(f"| {f} | {len(s)} | {sum(r['asked_target_erroneous'] for r in s)} | {sum(r['asked_target_clean'] for r in s)} | {sum(r['asked_target_erroneous'] and not r['asked_target_clean'] for r in s)} / {sum((not r['asked_target_erroneous']) and r['asked_target_clean'] for r in s)} |")
        L += ["", "| Evaluator label (frozen) | n | Erroneous asked | Clean asked |", "|---|---|---|---|"]
        for lb in ("REQUIRED", "NOT_REQUIRED", "UNRESOLVED"):
            s = [r for r in sel if r["evaluator_label"] == lb]
            if s: L.append(f"| {lb} | {len(s)} | {sum(r['asked_target_erroneous'] for r in s)} | {sum(r['asked_target_clean'] for r in s)} |")
        L.append("")
    (D / f"comparison_summary{tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L)[:1800])
if __name__ == "__main__":
    main()
