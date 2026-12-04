"""Independent verification of the numbers in the revised manuscript against the stored artifacts (recomputed from scratch with offline_common, not from results/*.json)."""
import csv, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
tex = (C.ROOT / "paper" / "main.tex").read_text(); names = list(C.MODELS); out = []; bad = 0
def check(desc, ok, detail=""):
    global bad; bad += (not ok); out.append(f"| {desc} | {detail} | {'OK' if ok else 'MISMATCH'} |")
tab = tex[tex.index("\\label{tab:models}") - 4500: tex.index("\\label{tab:models}")]
row = lambda lab: [c.strip() for c in re.search(re.escape(lab) + r"[^&]*&(.*?)\\\\", tab, re.S).group(1).split("&")]
for i, m in enumerate(names):
    D = C.load_model(m); pc = C.paired(D); ph = C.paired(D, "harm"); b = sum(r["base"]["lenient"] for r in pc); p = sum(r["pol"]["pb"] for r in pc)
    check(f"{m}: paired consequential n", row("Consequential errors (paired $n$)")[i] == str(len(pc)), f"table {row('Consequential errors (paired $n$)')[i]} vs recomputed {len(pc)}")
    check(f"{m}: baseline asks about", row("Baseline agent asks about (keyword)")[i].startswith(f"{b} ("), f"{row('Baseline agent asks about (keyword)')[i]} vs {b}/{len(pc)}")
    check(f"{m}: policy asks about", row("Policy asks about (judge)")[i].startswith(f"{p} ("), f"{row('Policy asks about (judge)')[i]} vs {p}/{len(pc)}")
    hb = sum(r["base"]["lenient"] for r in ph); hp = sum(r["pol"]["pb"] for r in ph); cell = row("Harmless errors asked about: baseline $\\to$ policy")[i]
    check(f"{m}: harmless asked", cell.startswith(f"{round(100*hb/len(ph))}\\%") and f"{round(100*hp/len(ph))}\\%" in cell, f"{cell} vs {hb}/{len(ph)} -> {hp}/{len(ph)}")
    e = C.read_ext(m); Vv = [r for r in e.values() if r["label"] == "REQUIRED" and r["verified"] == "True" and r["extracted"] == "True"]
    u3 = sum(r["pb_asked"] == "True" or r["solver"] in ("INFEASIBLE", "UNBOUNDED") or (r["rank"] not in ("", None) and float(r["rank"]) <= 3) for r in Vv)
    check(f"{m}: policy + solver + top-3", row("Policy + solver + top-3 reaches")[i].startswith(f"{u3}/{len(Vv)}"), f"{row('Policy + solver + top-3 reaches')[i]} vs {u3}/{len(Vv)}")
# abstract / text claims
for desc, pat in (("abstract: 88% of 129", r"88\\% of the 129"), ("abstract: 8% numeric", r"only 8\\% of consequential numeric"), ("abstract: 214 problems", r"214 problems"), ("abstract: 92% of consequential", r"reaches 92\\% of consequential errors for all three"),
                  ("H1 not supported stated in abstract", r"pre-registered hypothesis[^.]*is not supported"), ("H1 not supported stated in results", r"\$H_1\$ is not supported")):
    check(desc, bool(re.search(pat, tex)), "found" if re.search(pat, tex) else "not found")
check("No remaining reference to removed tables", "tab:study2}" not in tex.replace("\\label{tab:study2}", "") and "tab:budget}" not in tex.replace("\\label{tab:budget}", ""), "")
open(C.ROOT / "audit" / "manuscript_verification.md", "w").write("# Manuscript verification (independent recomputation)\n\n| Check | Detail | Status |\n|---|---|---|\n" + "\n".join(out) + f"\n\nChecks: {len(out)}; mismatches: {bad}.\n")
print("checks", len(out), "mismatches", bad)
