import json, collections, math
R = json.load(open("per_error_table.json"))
def wilson(k, n, z=1.96):
    if n == 0: return "—"
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return f"{max(0,c-h):.2f}–{min(1,c+h):.2f}"
def row(name, S):
    n = len(S); k = sum(r["claude_wrong"] == "CLARIFY" for r in S); kc = sum(r["claude_clean"] == "CLARIFY" for r in S)
    wo = sum(r["claude_wrong"] == "CLARIFY" and r["claude_clean"] != "CLARIFY" for r in S)
    co = sum(r["claude_clean"] == "CLARIFY" and r["claude_wrong"] != "CLARIFY" for r in S)
    return f"| {name} | {n} | {k} ({k/n:.0%}; {wilson(k,n)}) | {kc} | {wo} / {co} |" if n else f"| {name} | 0 | — | — | — |"
H = "| Group | n | Claude asked on WRONG (rate; 95% CI) | Asked on CLEAN twin | Paired wrong-only / clean-only |\n|---|---:|---|---:|---|"
out = []
N = [r for r in R if r["numeric"]]; NR = [r for r in N if r["required"] == "REQUIRED"]
out += ["## A. Overall", "", H, row("All strict (235)", R), row("Objective sense flips (required)", [r for r in R if not r["numeric"] and r["required"]=="REQUIRED"]),
        row("Numeric, required (consequential)", NR), row("Numeric, harmless", [r for r in N if r["required"]=="NOT_REQUIRED"]), ""]
out += ["## B. Numeric required errors by size of the change", "", H]
for fam in ("SMALL", "MODERATE", "LARGE"): out.append(row(f"{fam}", [r for r in NR if r["family"] == fam]))
bins = [(0, .05, "|Δ| ≤ 5%"), (.05, .25, "5% < |Δ| ≤ 25%"), (.25, .6, "25% < |Δ| ≤ 60%"), (.6, 10, "|Δ| > 60%")]
for lo, hi, nm in bins: out.append(row(nm, [r for r in NR if r["rel_change"] is not None and lo < abs(r["rel_change"]) <= hi or (lo == 0 and r["rel_change"] is not None and abs(r["rel_change"]) <= hi and abs(r["rel_change"]) > 0)]))
out += ["", "## C. Numeric required errors by direction and category", "", H]
for d in ("UP", "DOWN"): out.append(row(f"value increased ({d})" if d=="UP" else "value decreased (DOWN)", [r for r in NR if r["direction"] == d]))
for c in sorted({r["category"] for r in NR}): out.append(row(c, [r for r in NR if r["category"] == c]))
out += ["", "## D. Numeric required errors by visible trace (Task 6 rule-evidence class)", "", H]
for e in sorted({r["evidence_class"] for r in NR if r["evidence_class"]}): out.append(row(e, [r for r in NR if r["evidence_class"] == e]))
out += ["", "## E. Roundness (artifact check)", "",
        "Roundness of the number as written: ROUND = one significant digit, or two ending in 0/5 (e.g. 25, 150, 0.5, 3000); otherwise NONROUND (e.g. 227, 6573, 2,562).", ""]
tok = [r for r in N if r["clean_token"]]
cc = collections.Counter(r["clean_round"] for r in tok); wc = collections.Counter(r["wrong_round"] for r in tok)
out += ["| | ROUND | NONROUND | n |", "|---|---:|---:|---:|",
        f"| Correct (clean) values | {cc['ROUND']} ({cc['ROUND']/len(tok):.0%}) | {cc['NONROUND']} | {len(tok)} |",
        f"| Injected (wrong) values | {wc['ROUND']} ({wc['ROUND']/len(tok):.0%}) | {wc['NONROUND']} | {len(tok)} |", "",
        "Claude's asking rate by roundness (numeric, all strict):", "", H]
out.append(row("Wrong value NONROUND", [r for r in tok if r["wrong_round"] == "NONROUND"]))
out.append(row("Wrong value ROUND", [r for r in tok if r["wrong_round"] == "ROUND"]))
out.append(row("Correct value NONROUND (clean twin column is the relevant one)", [r for r in tok if r["clean_round"] == "NONROUND"]))
out.append(row("Correct value ROUND", [r for r in tok if r["clean_round"] == "ROUND"]))
out.append(""); out.append(f"Numeric items where the changed token could not be isolated: {len(N) - len(tok)}")
caught = [r for r in NR if r["claude_wrong"] == "CLARIFY"]
out += ["", f"## F. The {len(caught)} numeric consequential errors Claude caught", "",
        "| Problem | Category | Change | Size | Trace class | Claude on clean twin | Claude's reason (wrong version) |", "|---|---|---|---|---|---|---|"]
for r in caught:
    out.append(f"| {r['problem_id']} | {r['category']} | {r['clean_token']} → {r['wrong_token']} | {r['family']} ({r['rel_change']:+.0%}) | {r['evidence_class']} | {r['claude_clean']} | {r['claude_wrong_reason']} |")
fa = [r for r in N if r["claude_clean"] == "CLARIFY"]
out += ["", f"## G. Numeric items where Claude asked on the CORRECT answer ({len(fa)})", "", "| Problem | Correct value | Claude's reason (clean version) |", "|---|---|---|"]
for r in fa: out.append(f"| {r['problem_id']} | {r['clean_token']} | {r['claude_clean_reason']} |")
open("tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
