"""Phase 9: benchmark-artifact audit (Study 2 injected values). Offline. Does the injection change surface features (roundness, digits, magnitude, precision, sign, format) so that errors are artificially detectable?"""
import json, math, re, sys, collections
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
R = C.RES; names = list(C.MODELS); D = {m: C.load_model(m) for m in names}
def num(s):
    try: return float(str(s).replace(",", "").replace("$", "").rstrip("%"))
    except ValueError: return None
def sig(s):
    t = re.sub(r"[^\d]", "", str(s).replace(",", "").split("e")[0]); t = t.lstrip("0").rstrip("0"); return t
def is_round(s):
    t = sig(s); return len(t) == 1 or (len(t) == 2 and t[-1] in "05")
def decimals(s): return len(str(s).split(".")[1]) if "." in str(s) else 0
rows = []
for cid in C.IDS:
    k = C.KEY[cid]; e = k["edits"]; f = k["family"]
    if f == "DIRECTION": rows.append(dict(cid=cid, fam=f)); continue
    o, n_ = e[0]["old_raw"], e[0]["new_raw"]; vo, vn = num(o), num(n_)
    rows.append(dict(cid=cid, fam=f, old=o, new=n_, round_old=is_round(o), round_new=is_round(n_), dig_old=len(sig(o)), dig_new=len(sig(n_)), dec_old=decimals(o), dec_new=decimals(n_), pct=str(o).endswith("%"),
                     ratio=(vn / vo if vo and vn else None), negative=(f == "SIGN")))
L = ["# Benchmark-artifact audit (Study 2)", "", "Compares the original (true) stated value with the injected value on surface features. 'Round' follows the manuscript's definition: one significant digit, or two significant digits ending in 0 or 5. Swap errors exchange two true values, so surface features of the pair do not change; direction errors are sentence-level.", "", "## Surface features, original vs injected value", "", "| Family | n | Round: original | Round: injected | Mean significant digits (orig -> inj) | Mean decimals (orig -> inj) | Percent-valued | Median ratio injected/original |", "|---|---|---|---|---|---|---|---|"]
st = {}
for f in ("NUMERIC", "UNIT_SCALE", "SIGN", "SWAP"):
    xs = [r for r in rows if r["fam"] == f]; rat = [r["ratio"] for r in xs if r["ratio"]]
    L.append(f"| {f} | {len(xs)} | {sum(r['round_old'] for r in xs)} ({100*np.mean([r['round_old'] for r in xs]):.0f}%) | {sum(r['round_new'] for r in xs)} ({100*np.mean([r['round_new'] for r in xs]):.0f}%) | {np.mean([r['dig_old'] for r in xs]):.1f} -> {np.mean([r['dig_new'] for r in xs]):.1f} | {np.mean([r['dec_old'] for r in xs]):.2f} -> {np.mean([r['dec_new'] for r in xs]):.2f} | {sum(r['pct'] for r in xs)} | {np.median(rat):.2f} |")
    st[f] = dict(n=len(xs), round_old=sum(r["round_old"] for r in xs), round_new=sum(r["round_new"] for r in xs))
L += ["", "Reading: numeric perturbations replace round originals by non-round values (an artifact: a learned detector could exploit 'non-round'); unit/scale errors multiply or divide by 10, 100, 1000 or 60, which mostly keeps roundness but changes magnitude strongly; sign errors introduce a negative number (visible by rule: a negative capacity, requirement or resource use is impossible), which explains the near-perfect detection of sign errors and is unlikely to reflect real slips; direction errors produce an atypical goal ('minimize profit').", "", "## Does detection correlate with the artifact? (policy native decision; consequential errors with the injected value confirmed)", ""]
L += ["| Model | Family | Injected value round: asked / n | Injected value non-round: asked / n | Fisher exact p |", "|---|---|---|---|---|"]
for m in names:
    for f in ("NUMERIC", "UNIT_SCALE"):
        pc = [r for r in C.paired(D[m]) if r["family"] == f]; rr = {r["cid"]: r for r in rows}
        a = [r for r in pc if rr[r["cid"]]["round_new"]]; b = [r for r in pc if not rr[r["cid"]]["round_new"]]
        ka, kb = sum(r["pol"]["pb"] for r in a), sum(r["pol"]["pb"] for r in b)
        p = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1] if a and b else float("nan")
        L.append(f"| {m} | {f} | {ka}/{len(a)} | {kb}/{len(b)} | {p:.2g} |")
L += ["", "Small cells: these are descriptive stratified counts, not confirmatory tests. For the NUMERIC family the 'round injected' cell is nearly empty by construction (perturbations are non-round), so roundness cannot explain the near-zero numeric detection; for UNIT_SCALE both cells are populated.", "", "## Magnitude of the unit/scale factor and detection (pooled over the three models, counts)", "", "| Factor | n consequential (pooled) | policy asked |", "|---|---|---|"]
rr = {r["cid"]: r for r in rows}; fac = collections.defaultdict(lambda: [0, 0])
for m in names:
    for r in C.paired(D[m]):
        if r["family"] == "UNIT_SCALE":
            ratio = rr[r["cid"]]["ratio"]
            if ratio: b = "up (x10 or more)" if ratio >= 10 else ("down (/10 or less)" if ratio <= 0.1 else "x60 or /60"); fac[b][0] += 1; fac[b][1] += r["pol"]["pb"]
for b, (n, a) in fac.items(): L.append(f"| {b} | {n} | {a} |")
L += ["", "## Which artifacts could limit generalisation to real user mistakes?", "", "- **Non-round injected numbers (numeric family):** real slips (e.g. 20 typed as 21, or digits transposed) are also non-round, but real users also state non-round true values; the benchmark's clean values are round more often (Study 1: 89% round clean vs 19% round injected, frozen analysis). A detector that uses roundness would look better than it is.",
      "- **Negative values (sign family):** they are impossible by rule and almost always asked about; real users seldom state negative capacities.", "- **Scale factors of exactly 10, 100, 1000 or 60:** they create magnitude outliers that real unit confusions often do (minutes/hours, thousands) but not always.", "- **Swap:** the pair of values is true, so the error is not visible in magnitude; the dataset's original values themselves sometimes look odd, which makes some swaps more natural than the original (found in the missed-case reading for GPT).", "- **Direction:** the reversed goal is stated as a sentence; real direction mistakes are rarer.", "",
      "Only the Study 2 surface features above are recomputed here; Study 1's roundness figure (89% vs 19%) is quoted from the frozen analysis (`experiments/claude_error_analysis/tables.md`) and was not recomputed. No new model outputs were generated."]
(R / "artifact_report.md").write_text("\n".join(L) + "\n"); print("artifact audit done")
