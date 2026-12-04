#!/usr/bin/env python3
"""Claude matched clean-baseline statistics + three-model table (GPT, Gemini, Claude). Evaluation only; same criterion/intervals as clean_pair_stats.py.
Claude primary = validation v2.1 VALID_PAIR (strict). POST-HOC sensitivity ('relaxed'): also counts generated pairs whose ONLY non-passing check is the REVIEW-level "client does not refer to 'the problem statement'"
(a style of the Claude client that occurs in the erroneous baselines too). Labelled post-hoc everywhere. Writes results/study2/clean_baseline_comparison/claude_clean_stats.{md,json}."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pair_stats as C
from clean_pair_stats import load_pairs, block, stats, HERE, OUT, P
LEAK = "client does not refer to 'the problem statement'"
def main():
    cl, cman = load_pairs("anthropic"); D = HERE / "results" / "study2" / "claude_baseline_clean" / "conversations"; only_leak = set(); n_leak = 0
    for r in cl:
        v = json.load(open(D / f"{r['conv_id']}_validation.json")); bad = [c["check"] for c in v["checks"] if c["result"] != "PASS"]
        if LEAK in bad: n_leak += 1
        if bad and all(b == LEAK for b in bad): only_leak.add(r["conv_id"])
    strict = [r for r in cl if r["status"] == "VALID_PAIR"]; relaxed = [r for r in cl if r["status"] == "VALID_PAIR" or r["conv_id"] in only_leak]
    L = ["# Claude matched clean baseline: statistics and three-model comparison", "", "Provisional: keyword-based clarification measure, not yet human-validated; a question is not error correction; a deterministic validation pass does not prove a clean conversation is error-free; differences between models on different problem sets are not model superiority.", "",
         f"Generated 139 of 139 eligible. Validation v2.1 (frozen before the batch): {len(strict)} VALID_PAIR, {len(cl)-len(strict)} REVIEW, 0 FAILED. {n_leak} of {len(cl)} generated conversations are flagged by the single REVIEW-level check \"client refers to 'the problem statement'\"; {len(only_leak)} are flagged by that check alone. "
         "The check fires in the same way on the existing erroneous baselines (checked on the continuation after the target turn: 107 erroneous vs 103 clean of 139), so it reflects the Claude client's wording, not the clean intervention. The relaxed set below counts those cases as pairs and is a POST-HOC sensitivity analysis; the strict v2.1 set is primary.", ""]
    res = {}
    b, res["Claude strict (v2.1, primary)"] = block("Claude, own sample, strict v2.1 VALID_PAIR (primary)", strict); L += b
    b, res["Claude relaxed (post-hoc)"] = block("Claude, own sample, relaxed (POST-HOC: also pairs flagged only by the 'problem statement' wording check)", relaxed); L += b
    gpt, _ = load_pairs("openai"); gem, gman = load_pairs("gemini"); g = [r for r in gpt if r["status"] == "VALID_PAIR"]; m = [r for r in gem if r["status"] == "VALID_PAIR"]
    sets = {"GPT": g, "Gemini": m, "Claude strict": strict, "Claude relaxed": relaxed}; ids = {k: {r["problem_id"] for r in v} for k, v in sets.items()}
    for tag, ck in (("strict", "Claude strict"), ("relaxed", "Claude relaxed")):
        common = ids["GPT"] & ids["Gemini"] & ids[ck]; sub = {k: [r for r in sets[k if k != "Claude" else ck] if r["problem_id"] in common] for k in ("GPT", "Gemini", "Claude")} if False else {"GPT": [r for r in g if r["problem_id"] in common], "Gemini": [r for r in m if r["problem_id"] in common], "Claude": [r for r in sets[ck] if r["problem_id"] in common]}
        L += [f"## Three-model table, Claude {tag} (own samples and the {len(common)} problems valid in all three)", "", "| Metric | GPT (own) | Gemini (own) | Claude (own) | GPT (common) | Gemini (common) | Claude (common) |", "|---|---|---|---|---|---|---|"]
        cols = [stats(g), stats(m), stats(sets[ck])] + [stats(sub[k]) for k in ("GPT", "Gemini", "Claude")]
        row = lambda name, f: L.append(f"| {name} | " + " | ".join(f(s) for s in cols) + " |")
        row("Valid pairs", lambda s: str(s["n"])); row("Erroneous clarification", lambda s: f"{s['e']}/{s['n']} ({100*s['e_rate'][0]:.1f}%)"); row("Clean clarification", lambda s: f"{s['c']}/{s['n']} ({100*s['c_rate'][0]:.1f}%)")
        row("Net discrimination (pts) [95% CI]", lambda s: f"{100*s['net'][0]:+.1f} [{100*s['net'][1]:+.1f}, {100*s['net'][2]:+.1f}]"); row("Exact McNemar p", lambda s: f"{s['mcnemar_p']:.2g}")
        row("Both / err-only / clean-only / neither", lambda s: " / ".join(str(s["cells"][k]) for k in ("both", "erroneous_only", "clean_only", "neither"))); row("Mean agent turns err / clean", lambda s: f"{s['te']:.2f} / {s['tc']:.2f}"); L.append("")
        b, _ = block(f"Claude on the three-model common subset ({tag})", sub["Claude"]); L += b
        res[f"common_{tag}"] = dict(n=len(common))
    (OUT / "claude_clean_stats.md").write_text("\n".join(L) + "\n"); json.dump(res, open(OUT / "claude_clean_stats.json", "w"), indent=1, default=float)
    import csv
    with open(OUT / "comparison_ready_pairs_claude.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cl[0]) + ["only_leak_flag"]); w.writeheader(); w.writerows([dict(r, only_leak_flag=int(r["conv_id"] in only_leak)) for r in cl])
    print("\n".join(L))
main()
