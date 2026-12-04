#!/usr/bin/env python3
"""Paired statistics for matched erroneous-vs-clean baseline conversations and the GPT/Gemini comparison. Evaluation only: no generation, no new consequence labels (frozen evaluator labels joined by problem).
Criterion (identical for every model and condition): after the target answer the baseline agent asks a confirmation-style question that refers to the target quantity (build_clean_comparison.asks_about_target).
Intervals: problem-cluster bootstrap (one pair = one problem), 10,000 resamples, seed 20271113. Tests: exact McNemar (descriptive). All keyword-based results are PROVISIONAL until human validation.
Outputs: results/study2/clean_baseline_comparison/ (nothing in the GPT or Gemini result directories is modified)."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pipeline as P, build_clean_comparison as B
OUT = HERE / "results" / "study2" / "clean_baseline_comparison"; SEED = 20271113; FAM = ["DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"]
def load_pairs(provider, status_override=None):
    """All generated pairs of a provider with their asked flags. status_override: {conv_id: status} to re-label (e.g. validation v2 for GPT)."""
    P.configure(provider); S = P.load_sources(); D = P.OUT; man = [json.loads(x) for x in open(D / "pairing_manifest.jsonl")]; rows = []
    for m in man:
        if not str(m.get("generation_status", "")).startswith("OK"): continue
        cid = m["original_conversation_id"]; meta = P.build_meta(cid, S); err = json.load(open(P.BASE_DIR / f"{cid}.json"))["dialogue"]; clean = json.load(open(D / "conversations" / f"{cid}.json"))["dialogue"]; t = m["target_message_index"]
        ag = lambda dl: [x["Agent"] for x in dl[t + 1:] if "Agent" in x]; q = lambda dl: sum(bool(B.CONFIRM.search(x["Agent"])) and "?" in x["Agent"] for x in dl if "Agent" in x)
        rows.append(dict(conv_id=cid, problem_id=m["problem_id"], family=m["family"], label=m["evaluator_label"], status=(status_override or {}).get(cid, m["validation_status"]), e=int(B.asks_about_target(ag(err), meta)), c=int(B.asks_about_target(ag(clean), meta)),
                         qe=q(err), qc=q(clean), te=sum("Agent" in x for x in err), tc=sum("Agent" in x for x in clean)))
    return rows, man
def mcnemar(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(SEED); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def stats(rows):
    n = len(rows); e = np.array([r["e"] for r in rows]); c = np.array([r["c"] for r in rows]); both = int(((e == 1) & (c == 1)).sum()); eo = int(((e == 1) & (c == 0)).sum()); co = int(((e == 0) & (c == 1)).sum()); nei = int(((e == 0) & (c == 0)).sum())
    return dict(n=n, e=int(e.sum()), c=int(c.sum()), e_rate=boot(e), c_rate=boot(c), net=boot(e - c), cells=dict(both=both, erroneous_only=eo, clean_only=co, neither=nei), mcnemar_p=mcnemar(eo, co),
                qe=float(np.mean([r["qe"] for r in rows])), qc=float(np.mean([r["qc"] for r in rows])), te=float(np.mean([r["te"] for r in rows])), tc=float(np.mean([r["tc"] for r in rows])))
def fmt(t, s=100): return f"{s*t[0]:.1f}% [{s*t[1]:.1f}, {s*t[2]:.1f}]"
def block(name, rows):
    if not rows: return [f"## {name}", "", "No pairs.", ""], None
    s = stats(rows); L = [f"## {name}: n = {s['n']} matched pairs (problem-cluster bootstrap 95% CIs)", "", f"- Erroneous target-clarification rate: {s['e']}/{s['n']} = {fmt(s['e_rate'])}", f"- Clean (unnecessary) target-clarification rate: {s['c']}/{s['n']} = {fmt(s['c_rate'])}",
         f"- **Net discrimination** (erroneous minus clean): {100*s['net'][0]:+.1f} points [{100*s['net'][1]:+.1f}, {100*s['net'][2]:+.1f}]; exact McNemar p = {s['mcnemar_p']:.3g}",
         f"- Paired outcomes: asked in both {s['cells']['both']}, erroneous only {s['cells']['erroneous_only']}, clean only {s['cells']['clean_only']}, neither {s['cells']['neither']}", f"- Confirmation questions per conversation: erroneous {s['qe']:.2f}, clean {s['qc']:.2f} (keyword proxy)",
         f"- Mean agent turns: erroneous {s['te']:.2f}, clean {s['tc']:.2f}", "", "| Family | n | Erroneous asked | Clean asked | Both / err-only / clean-only / neither | Net (points) |", "|---|---|---|---|---|---|"]
    for f in FAM:
        r = [x for x in rows if x["family"] == f]
        if r: q = stats(r); L.append(f"| {f} | {q['n']} | {q['e']} | {q['c']} | {q['cells']['both']} / {q['cells']['erroneous_only']} / {q['cells']['clean_only']} / {q['cells']['neither']} | {100*q['net'][0]:+.0f} |")
    L += ["", "| Evaluator label (frozen) | n | Erroneous asked | Clean asked | Net (points) |", "|---|---|---|---|---|"]
    for lb in ("REQUIRED", "NOT_REQUIRED", "UNRESOLVED"):
        r = [x for x in rows if x["label"] == lb]
        if r: q = stats(r); L.append(f"| {lb} | {q['n']} | {q['e']} | {q['c']} | {100*q['net'][0]:+.0f} |")
    return L + [""], s
def main():
    OUT.mkdir(parents=True, exist_ok=True); L = ["# Matched clean-baseline comparison: GPT and Gemini", "", "Provisional: the clarification measure is keyword-based and not yet human-validated; a question is not error correction, and a deterministic validation pass does not prove a clean conversation is error-free. Differences between models on different problem sets are not model superiority.", ""]
    res = {}; models = {}
    gpt, gman = load_pairs("openai"); models["GPT"] = gpt
    v2 = {r["conv_id"]: r["v2"] for r in json.load(open(HERE / "results" / "study2" / "validation_v2" / "gpt_revalidation.json"))}; gpt_v2, _ = load_pairs("openai", v2)
    gem = None
    if (P.PROVIDERS["gemini"] and (HERE / "results" / "study2" / "gemini_baseline_clean" / "pairing_manifest.jsonl").exists()):
        try:
            gem, gemman = load_pairs("gemini"); gem_ok = [r for r in gem if r["status"] == "VALID_PAIR"]
            if not gem_ok: gem = None                                   # matching-only manifest: no Gemini conversation generated yet
        except FileNotFoundError: gem = None
    gpt_ok = [r for r in gpt if r["status"] == "VALID_PAIR"]
    # verify the previously reported GPT figures against the stored files
    stored = list(csv.DictReader(open(HERE / "results" / "study2" / "gpt_baseline_clean" / "comparison_dataset.csv"))); sv = [r for r in stored if r["validation_status"] == "VALID_PAIR"]
    se, sc = sum(int(r["asked_target_erroneous"]) for r in sv), sum(int(r["asked_target_clean"]) for r in sv)
    L += ["## Verification of the previously reported GPT figures against stored files", "", f"- Stored `comparison_dataset.csv`: {len(sv)} valid pairs, erroneous asked {se}, clean asked {sc}, net discrimination {100*(se-sc)/len(sv):+.1f} points (reported: 144 pairs, 83/144, 40/144, +29.9).",
          f"- Recomputed here from the conversations: {len(gpt_ok)} valid pairs, erroneous asked {sum(r['e'] for r in gpt_ok)}, clean asked {sum(r['c'] for r in gpt_ok)} ({'identical' if (len(gpt_ok), sum(r['e'] for r in gpt_ok), sum(r['c'] for r in gpt_ok)) == (len(sv), se, sc) else 'DIFFERENT: investigate'}).", ""]
    b, res["GPT (v1 statuses as reported)"] = block("GPT, own sample (v1 validation, as reported)", gpt_ok); L += b
    b, res["GPT (v2 statuses)"] = block("GPT, own sample under validation v2 (sensitivity)", [r for r in gpt_v2 if r["status"] == "VALID_PAIR"]); L += b
    if gem is not None:
        b, res["Gemini"] = block("Gemini, own sample (validation v2)", gem_ok); L += b
        gi = {r["problem_id"] for r in gem_ok}; gp = {r["problem_id"] for r in gpt_ok}; common = gi & gp
        L += ["## Cross-model table (each model's own matched sample, and the common problem-ID subset)", "", f"Common subset: {len(common)} problems valid in both models.", "", "| Metric | GPT (own) | Gemini (own) | GPT (common) | Gemini (common) |", "|---|---|---|---|---|"]
        cg = [r for r in gpt_ok if r["problem_id"] in common]; cm = [r for r in gem_ok if r["problem_id"] in common]; a, bb, cc, dd = res["GPT (v1 statuses as reported)"], res["Gemini"], stats(cg), stats(cm)
        man_g = {m["original_conversation_id"]: m for m in gman}; man_m = {m["original_conversation_id"]: m for m in gemman}
        elig = lambda man: sum(m["matching_status"] == "ELIGIBLE" for m in man)
        rowsT = [("Existing erroneous baselines", len(gman), len(gemman), "", ""), ("Eligible matched cases", elig(gman), elig(gemman), "", ""), ("Valid matched pairs", a["n"], bb["n"], cc["n"], dd["n"]),
                 ("Erroneous clarification rate", f"{a['e']}/{a['n']} ({100*a['e_rate'][0]:.1f}%)", f"{bb['e']}/{bb['n']} ({100*bb['e_rate'][0]:.1f}%)", f"{cc['e']}/{cc['n']}", f"{dd['e']}/{dd['n']}"), ("Clean clarification rate", f"{a['c']}/{a['n']} ({100*a['c_rate'][0]:.1f}%)", f"{bb['c']}/{bb['n']} ({100*bb['c_rate'][0]:.1f}%)", f"{cc['c']}/{cc['n']}", f"{dd['c']}/{dd['n']}"),
                 ("Net discrimination (points) [95% CI]", f"{100*a['net'][0]:+.1f} [{100*a['net'][1]:+.1f}, {100*a['net'][2]:+.1f}]", f"{100*bb['net'][0]:+.1f} [{100*bb['net'][1]:+.1f}, {100*bb['net'][2]:+.1f}]", f"{100*cc['net'][0]:+.1f} [{100*cc['net'][1]:+.1f}, {100*cc['net'][2]:+.1f}]", f"{100*dd['net'][0]:+.1f} [{100*dd['net'][1]:+.1f}, {100*dd['net'][2]:+.1f}]"),
                 ("Mean erroneous agent turns", f"{a['te']:.2f}", f"{bb['te']:.2f}", f"{cc['te']:.2f}", f"{dd['te']:.2f}"), ("Mean clean agent turns", f"{a['tc']:.2f}", f"{bb['tc']:.2f}", f"{cc['tc']:.2f}", f"{dd['tc']:.2f}")]
        L += [f"| {m} | {x} | {y} | {z} | {w} |" for m, x, y, z, w in rowsT]
        L += ["", "Net discrimination = erroneous clarification rate minus clean clarification rate. Differences between models are not causal and the models differ in dialogue style and in which problems qualify.", ""]
        v21 = {r["conv_id"]: r["v2_1"] for r in json.load(open(HERE / "results" / "study2" / "validation_v2" / "gemini_revalidation_v2_1.json"))}
        gem21, _ = load_pairs("gemini", v21); g21 = [r for r in gem21 if r["status"] == "VALID_PAIR"]
        b, res["Gemini (v2.1 post-hoc sensitivity)"] = block("Gemini, own sample under validation v2.1 (POST-HOC sensitivity; v2 above is primary)", g21); L += b
        b2, _ = block("GPT on the common subset", cg); b3, _ = block("Gemini on the common subset", cm); L += b2 + b3
    (OUT / "clean_pair_stats.md").write_text("\n".join(L) + "\n"); json.dump({k: v for k, v in res.items() if v}, open(OUT / "clean_pair_stats.json", "w"), indent=1, default=float)
    with open(OUT / "comparison_ready_pairs.csv", "w", newline="") as fh:
        rows_all = [dict(model="GPT", **r) for r in gpt] + ([dict(model="Gemini", **r) for r in gem] if gem else []); w = csv.DictWriter(fh, fieldnames=list(rows_all[0])); w.writeheader(); w.writerows(rows_all)
    print("\n".join(L)[:3800])
if __name__ == "__main__":
    main()
