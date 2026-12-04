"""Phase 3: audit of every matched pair (6 arms x 214 problems): reason for exclusion, and whether excluded problems differ systematically from the strict sample.
Offline, read-only on the frozen manifests. No validation rule is relaxed here; nothing is regenerated. Tests are descriptive (no correction for multiplicity)."""
import json, sys, collections
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu, fisher_exact
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import rv8_lib as V
C = V.C; S2 = V.L.CG / "results" / "study2"; OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True); WORD = "client does not refer to 'the problem statement'"
ARMS = [(m, a) for m in V.MODELS for a in ("baseline", "policy")]; low = {"GPT": "gpt", "Gemini": "gemini", "Claude": "claude"}
def reason(m):
    if m.get("matching_status") != "ELIGIBLE":
        r = m.get("exclusion_reason") or ""
        if r.startswith("NO_BASELINE"): return "no dialogue exists"
        if "not stated by the client" in r or "target turn does not state" in r: return "matching: injected value not identifiable in the client's words"
        if "Prompt B already clarified" in r: return "matching: judge clarified before the target (clarify-once state unknown)"
        if "statements differ" in r: return "matching: statements differ beyond the injection"
        if "earlier message" in r: return "matching: injected value already stated earlier in the prefix"
        if "corrected answer still states" in r or "REVIEW:" in r: return "matching: correction ambiguous"
        return "matching: other"
    st = m.get("validation_status"); fc = m.get("failed_checks") or []
    if st == "VALID_PAIR": return "VALID (strict)"
    if any(c.startswith("prefix roles alternate") for c in fc): return "generated: phase-continuation defect (baseline restart of phase 1)"
    if fc and all(c.startswith(WORD) for c in fc): return "generated: wording only (client mentions 'the problem statement')"
    if any(("reintroduced" in c) or ("incorrect parameter-value association" in c) or ("ambiguous reappearance" in c) or ("still states" in c) or ("no longer states" in c) for c in fc): return "generated: injected error reappears in the clean dialogue (genuinely invalid)"
    if any("summaries" in c for c in fc): return "generated: summary contains the injected or an unrelated number"
    if any("unsupported client number" in c for c in fc): return "generated: client states an unsupported number"
    if st == "FAILED": return "generated: other failed check"
    return "generated: other check needs review" if fc else f"generated: {st}"
R = {}; L = ["# Matched-control audit: attrition, exclusion reasons and selection bias (offline)", "", "Every one of the 214 problems is classified in every arm. The strict sample is unchanged. Tests compare the strict sample with all other problems of the same arm and are descriptive.", ""]
table = collections.defaultdict(dict)
for mdl, arm in ARMS:
    man = [json.loads(x) for x in open(S2 / f"{low[mdl]}_{'baseline' if arm == 'baseline' else 'promptb'}_clean" / "pairing_manifest.jsonl")]; runs = V.rows(mdl); rows = []
    for m in man:
        cid = m["original_conversation_id"]; run = runs[cid]["base" if arm == "baseline" else "pol"]; rs = reason(m); table[(mdl, arm)][rs] = table[(mdl, arm)].get(rs, 0) + 1
        dl_turns = (run or {}).get("agent_turns"); ft = (run or {}).get("first_turn")
        ncl = None
        if run:
            d = json.load(open(V.dlg_path(mdl, cid, "policy" if arm == "policy" else "baseline")))["dialogue"]; ncl = sum("Client" in x for x in d)
        rows.append(dict(cid=cid, reason=rs, strict=rs == "VALID (strict)", family=m["family"], label=m.get("evaluator_label") or runs[cid]["label"], agent_turns=dl_turns, pos=(ft / ncl) if (ft and ncl) else None,
                         asked=None if not run or not run["verified"] else bool(run["lenient"]), asked_judge=None if not run or not run["verified"] or arm == "baseline" else bool(run["pb"]), normal_end=None if not run else bool(run["normal"]), mention=None if not run else bool(run["mention"])))
    A = [r for r in rows if r["strict"]]; B = [r for r in rows if not r["strict"]]; res = dict(n_strict=len(A), n_other=len(B))
    def cat(key, vals):
        t = [[sum(r[key] == v for r in A) for v in vals], [sum(r[key] == v for r in B) for v in vals]]; keep = [j for j in range(len(vals)) if t[0][j] + t[1][j] > 0]; t2 = [[t[0][j] for j in keep], [t[1][j] for j in keep]]
        p = chi2_contingency(t2)[1] if len(keep) > 1 and min(sum(t2[0]), sum(t2[1])) > 0 else None; return dict(values=vals, strict=t[0], other=t[1], chi2_p=p)
    def binary(key):
        a = [r[key] for r in A if r[key] is not None]; b = [r[key] for r in B if r[key] is not None]
        p = fisher_exact([[sum(a), len(a) - sum(a)], [sum(b), len(b) - sum(b)]])[1] if a and b else None; return dict(strict=[sum(a), len(a)], other=[sum(b), len(b)], fisher_p=p)
    def cont(key):
        a = [r[key] for r in A if r[key] is not None]; b = [r[key] for r in B if r[key] is not None]
        p = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 and len(set(a + b)) > 1 else None; return dict(strict_median=float(np.median(a)) if a else None, other_median=float(np.median(b)) if b else None, n=[len(a), len(b)], mw_p=p)
    res.update(family=cat("family", C.FAM), label=cat("label", ["REQUIRED", "NOT_REQUIRED", "UNRESOLVED"]), agent_turns=cont("agent_turns"), target_position=cont("pos"), asked_keyword=binary("asked"), asked_judge=binary("asked_judge"), normal_end=binary("normal_end"), client_mentions_statement=binary("mention"))
    R[f"{mdl}|{arm}"] = dict(reasons=table[(mdl, arm)], compare=res)
allr = sorted({r for v in table.values() for r in v}, key=lambda r: (not r.startswith("VALID"), r))
L += ["## Attrition by reason (214 problems per arm)", "", "| Reason | " + " | ".join(f"{m} {a}" for m, a in ARMS) + " |", "|---|" + "---|" * len(ARMS)]
L += [f"| {r} | " + " | ".join(str(table[k].get(r, 0)) for k in ARMS) + " |" for r in allr] + [""]
f = lambda p: "n/a" if p is None else f"{p:.3f}"
L += ["## Does the strict sample differ from the rest? (strict vs all other problems of the arm)", "", "| Arm | n strict / other | family (chi2 p) | consequence label (chi2 p) | consequential share: strict / other | target position, median: strict / other (MW p) | asked (keyword): strict / other (Fisher p) | judge asked: strict / other (Fisher p) | client mentions statement: strict / other (Fisher p) | normal ending: strict / other (Fisher p) |", "|---|---|---|---|---|---|---|---|---|---|"]
for mdl, arm in ARMS:
    c = R[f"{mdl}|{arm}"]["compare"]; lb = c["label"]; sh = lambda v, n: "n/a" if not n else f"{100*v/n:.0f}%"; b = lambda x: f"{sh(*x['strict'])} / {sh(*x['other'])} ({f(x['fisher_p'])})"
    tp = c["target_position"]
    L.append(f"| {mdl} {arm} | {c['n_strict']} / {c['n_other']} | {f(c['family']['chi2_p'])} | {f(lb['chi2_p'])} | {sh(lb['strict'][0], sum(lb['strict']))} / {sh(lb['other'][0], sum(lb['other']))} | " + ("n/a" if tp['strict_median'] is None or tp['other_median'] is None else f"{tp['strict_median']:.2f} / {tp['other_median']:.2f} ({f(tp['mw_p'])})") + f" | {b(c['asked_keyword'])} | {b(c['asked_judge'])} | {b(c['client_mentions_statement'])} | {b(c['normal_end'])} |")
L += ["", "Family composition, strict vs other (counts in the order " + ", ".join(C.FAM) + "):", ""] + [f"- {mdl} {arm}: strict {R[f'{mdl}|{arm}']['compare']['family']['strict']}, other {R[f'{mdl}|{arm}']['compare']['family']['other']}" for mdl, arm in ARMS]
(OUT / "exclusion_audit.json").write_text(json.dumps(R, indent=1, default=float)); (OUT / "exclusion_audit.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
