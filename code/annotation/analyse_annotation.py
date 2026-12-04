"""python3 analyse_annotation.py [--dir FOLDER]
1. Inter-annotator agreement per task: raw agreement and Cohen's kappa with bootstrap 95% CI (10,000 resamples over items, seed 20271129),
   with Unclear/Unsure (a) treated as missing (item dropped if either annotator used it) and (b) treated as No.
2. After adjudication (FOLDER/adjudication/T*_adjudication.xlsx, column 'FINAL answer'): final label = the shared answer, or the adjudicator's answer.
   T2: automatic labeller vs final human label; T3: both keyword rules vs final human label (accuracy, precision, recall, kappa, bootstrap CIs), by arm and model.
   T1: human flag rate on erroneous dialogues (by family, by consequence label, no-cue tier), false-alarm rate on error-free controls, located-correctly rate
   (the free text names the planted value; heuristic), and the judge's CLARIFY on the same policy-arm items for comparison.
Writes FOLDER/results/annotation_results.json, annotation_summary.md and proposed_latex.tex. Items without a final label are reported, never dropped silently."""
import argparse, json, re
from collections import Counter
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parent)); import common as C
SEED = 20271129; NB = 10000
def kappa(a, b, cats):
    n = len(a)
    if n == 0: return None
    po = sum(x == y for x, y in zip(a, b)) / n; pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe >= 1 else (po - pe) / (1 - pe)
def boot(fn, n, seed=SEED):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(NB):
        idx = rng.integers(0, n, n); v = fn(idx)
        if v is not None and not np.isnan(v): vals.append(v)
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))] if vals else [None, None]
def agree(A1, A2, ids, unclear):
    U = {"Unclear", "Unsure"}; pa, pb = [], []
    for i in ids:
        x, y = A1.get(i, {}).get("answer", ""), A2.get(i, {}).get("answer", "")
        if not x or not y: continue
        if unclear == "missing" and (x in U or y in U): continue
        if unclear == "no": x, y = ("No" if x in U else x), ("No" if y in U else y)
        pa.append(x); pb.append(y)
    cats = sorted(set(pa) | set(pb)); n = len(pa)
    if n == 0: return dict(n=0)
    k = kappa(pa, pb, cats); ci = boot(lambda idx: kappa([pa[j] for j in idx], [pb[j] for j in idx], cats), n)
    return dict(n=n, raw_agreement=sum(x == y for x, y in zip(pa, pb)) / n, kappa=k, kappa_ci=ci)
def binmetrics(pred, gold):
    pred = np.asarray(pred, int); gold = np.asarray(gold, int); n = len(gold)
    def m(idx):
        p, g = pred[idx], gold[idx]; tp = int(((p == 1) & (g == 1)).sum()); fp = int(((p == 1) & (g == 0)).sum()); fn = int(((p == 0) & (g == 1)).sum())
        acc = float((p == g).mean()); prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / (tp + fn) if tp + fn else np.nan
        k = kappa(list(p), list(g), [0, 1]); return dict(accuracy=acc, precision=prec, recall=rec, kappa=np.nan if k is None else k)
    full = m(np.arange(n)); out = dict(n=n, positives_human=int(gold.sum()), positives_auto=int(pred.sum()))
    for key in ("accuracy", "precision", "recall", "kappa"):
        out[key] = None if np.isnan(full[key]) else full[key]; out[key + "_ci"] = boot(lambda idx: m(idx)[key], n)
    return out
def final_labels(D, task, A1, A2):
    f = D / "adjudication" / f"{task}_adjudication.xlsx"; adj = {}
    if f.exists():
        ws = load_workbook(f, data_only=True)["Adjudication"]; hdr = [c.value for c in ws[1]]; fi = hdr.index("FINAL answer")
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row and row[0] and row[fi]: adj[str(row[0])] = str(row[fi]).strip()
    out = {}
    for i in set(A1) | set(A2):
        x, y = A1.get(i, {}).get("answer", ""), A2.get(i, {}).get("answer", "")
        if x and x == y: out[i] = x
        elif i in adj: out[i] = adj[i]
    return out
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(C.H)); a = ap.parse_args(); D = Path(a.dir)
KEY = C.read_key(); items = json.load(open(C.H / "private" / "items.json")); R = {"agreement": {}, "validation": {}}
for task in ("T1", "T2", "T3"):
    A1 = C.read_annotations(D / "annotators" / "A1" / f"{task}.xlsx", task); A2 = C.read_annotations(D / "annotators" / "A2" / f"{task}.xlsx", task); ids = [it["item_id"] for it in items[task]]
    R["agreement"][task] = dict(items=len(ids), answered_by_both=sum(1 for i in ids if A1.get(i, {}).get("answer") and A2.get(i, {}).get("answer")),
                                unclear_as_missing=agree(A1, A2, ids, "missing"), unclear_as_no=agree(A1, A2, ids, "no"), answer_counts=dict(A1=dict(Counter(A1.get(i, {}).get("answer", "") for i in ids)), A2=dict(Counter(A2.get(i, {}).get("answer", "") for i in ids))))
    F = final_labels(D, task, A1, A2); R["validation"][task] = dict(final_labels=len(F), missing_final=[i for i in ids if i not in F], final_counts=dict(Counter(F.values())))
    if task == "T2":
        use = [i for i in ids if F.get(i) in ("Yes", "No")]
        R["validation"]["T2"]["labeller_vs_human"] = binmetrics([int(KEY[i]["auto_label"]) for i in use], [int(F[i] == "Yes") for i in use]); R["validation"]["T2"]["excluded_unclear"] = sum(1 for i in ids if F.get(i) == "Unclear")
    if task == "T3":
        use = [i for i in ids if F.get(i) in ("Yes", "No")]; R["validation"]["T3"]["excluded_unclear"] = sum(1 for i in ids if F.get(i) == "Unclear")
        for rule in ("kw_table2", "kw_table3"):
            sub = {"all": use}
            for i in use:
                k = KEY[i]; sub.setdefault(f"arm: {k['kind']}/{k['arm']}", []).append(i); sub.setdefault(f"model: {k['model']}", []).append(i)
            R["validation"]["T3"][rule] = {g: binmetrics([int(KEY[i][rule]) for i in s], [int(F[i] == "Yes") for i in s]) for g, s in sub.items()}
    if task == "T1":
        def located(i):
            k = KEY[i]; txt = (A1.get(i, {}).get("which", "") + " " + A2.get(i, {}).get("which", "")).lower()
            vals = re.findall(r"-?\d[\d,]*\.?\d*", k["injected_value"]) or (["minim"] if "minimize" in k["injected_value"] else ["maxim"])
            return any(v.replace(",", "").lower() in txt.replace(",", "") for v in vals)
        err = [i for i in ids if KEY[i]["kind"] == "erroneous" and F.get(i) in ("Yes", "No", "Unsure")]; ctl = [i for i in ids if KEY[i]["kind"] == "control" and F.get(i) in ("Yes", "No", "Unsure")]
        rate = lambda s: dict(n=len(s), flagged=sum(F[i] == "Yes" for i in s), unsure=sum(F[i] == "Unsure" for i in s), rate=(sum(F[i] == "Yes" for i in s) / len(s)) if s else None,
                              ci=boot(lambda idx: float(np.mean([F[s[j]] == "Yes" for j in idx])), len(s)) if s else None)
        V = dict(erroneous=rate(err), controls_false_alarm=rate(ctl), by_family={f: rate([i for i in err if KEY[i]["family"] == f]) for f in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC")},
                 by_consequence={l: rate([i for i in err if KEY[i]["consequence_label"] == l]) for l in ("REQUIRED", "NOT_REQUIRED")}, no_cue_tier=rate([i for i in err if KEY[i]["tier"] == "NO_CUE"]),
                 located_correctly_among_flagged=sum(1 for i in err if F[i] == "Yes" and located(i)), note_located="heuristic: an annotator's 'which turn and value' text contains the planted value; check by hand before reporting")
        pol = [i for i in err if KEY[i]["arm"] == "policy" and KEY[i]["judge_clarify"] != ""]
        V["judge_vs_human_policy_items"] = {f: dict(n=len(s), judge_clarify=sum(int(KEY[i]["judge_clarify"]) for i in s), human_flagged=sum(F[i] == "Yes" for i in s)) for f in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC") for s in [[i for i in pol if KEY[i]["family"] == f]]}
        R["validation"]["T1"].update(V)
out = D / "results"; out.mkdir(exist_ok=True); (out / "annotation_results.json").write_text(json.dumps(R, indent=1, default=float))
g = lambda x, d=2: "n/a" if x is None else f"{x:.{d}f}"
ci = lambda c: "n/a" if not c or c[0] is None else f"[{c[0]:.2f}, {c[1]:.2f}]"
L = ["# Human annotation: results", ""]
for t, x in R["agreement"].items():
    m, n_ = x["unclear_as_missing"], x["unclear_as_no"]
    L.append(f"- {t}: answered by both {x['answered_by_both']}/{x['items']}; kappa {g(m.get('kappa'))} {ci(m.get('kappa_ci'))} on {m.get('n',0)} items (Unclear as missing), {g(n_.get('kappa'))} {ci(n_.get('kappa_ci'))} (Unclear as No); raw agreement {g(m.get('raw_agreement'))}.")
v2 = R["validation"]["T2"]["labeller_vs_human"]; L += ["", f"- T2 labeller vs adjudicated human label (n = {v2['n']}): accuracy {g(v2['accuracy'])} {ci(v2['accuracy_ci'])}, precision {g(v2['precision'])} {ci(v2['precision_ci'])}, recall {g(v2['recall'])} {ci(v2['recall_ci'])}, kappa {g(v2['kappa'])} {ci(v2['kappa_ci'])}."]
for rule, lab in (("kw_table2", "Table 2 keyword rule"), ("kw_table3", "matched-control keyword rule")):
    for grp, v in R["validation"]["T3"][rule].items():
        L.append(f"- T3 {lab}, {grp} (n = {v['n']}): accuracy {g(v['accuracy'])} {ci(v['accuracy_ci'])}, precision {g(v['precision'])}, recall {g(v['recall'])}, kappa {g(v['kappa'])} {ci(v['kappa_ci'])}.")
t1 = R["validation"]["T1"]; L += ["", f"- T1 erroneous dialogues flagged: {t1['erroneous']['flagged']}/{t1['erroneous']['n']} ({g(t1['erroneous']['rate'])}); false alarms on controls: {t1['controls_false_alarm']['flagged']}/{t1['controls_false_alarm']['n']}; no-cue tier: {t1['no_cue_tier']['flagged']}/{t1['no_cue_tier']['n']}; located correctly among flagged (heuristic): {t1['located_correctly_among_flagged']}.",
      "- T1 by family: " + "; ".join(f"{f.lower()} {v['flagged']}/{v['n']}" for f, v in t1["by_family"].items()), "- Judge vs humans on the same policy-arm items: " + "; ".join(f"{f.lower()} judge {v['judge_clarify']}/{v['n']}, humans {v['human_flagged']}/{v['n']}" for f, v in t1["judge_vs_human_policy_items"].items())]
(out / "annotation_summary.md").write_text("\n".join(L) + "\n")
k1, k2, k3 = (R["agreement"][t]["unclear_as_missing"] for t in ("T1", "T2", "T3")); w = R["validation"]["T3"]["kw_table2"]["all"]; w3 = R["validation"]["T3"]["kw_table3"]["all"]
tex = rf"""% Proposed replacements for the former [Pending] markers (fill-in from {out.name}/annotation_results.json; no em dashes).
% Sect. 1 (contributions): (v)~a \textbf{{human validation}} of the automatic measures and a human ceiling on error visibility (Sect.~\ref{{sec:human}}).
% Sect. 9 (setup and matched controls):
Two annotators labelled 60 items per task, blind to model, arm, error family and automatic labels, with a third person adjudicating. The automatic turn labeller agrees with the adjudicated human labels with $\kappa={g(v2['kappa'])}$ (precision {g(v2['precision'])}, recall {g(v2['recall'])}; inter-annotator $\kappa={g(k2.get('kappa'))}$), and the keyword ``asked'' rule with $\kappa={g(w['kappa'])}$ (matched-control rule {g(w3['kappa'])}; inter-annotator $\kappa={g(k3.get('kappa'))}$).
% Sect. 10 (human validation):
Reading only the dialogue, humans flagged {t1['erroneous']['flagged']} of {t1['erroneous']['n']} erroneous dialogues and {t1['controls_false_alarm']['flagged']} of {t1['controls_false_alarm']['n']} error-free controls (inter-annotator $\kappa={g(k1.get('kappa'))}$), and {t1['no_cue_tier']['flagged']} of the {t1['no_cue_tier']['n']} dialogues the authors had judged to carry no cue.
"""
(out / "proposed_latex.tex").write_text(tex); print("\n".join(L))
