"""Phase 4: controlled versus gold-independent recovery (offline, post hoc; no LLM, no network; read-only on frozen artifacts).
Three operational pipelines are applied to the same policy-run dialogues and scored by ONE offline evaluator:
  A  controlled (Version 8 protocol): integrality taken from the gold problem; a judge question corrects the injected cells located through the gold alignment.
  B1 as A, but integrality as EXTRACTED from the dialogue (no gold domain information in the solver input).
  B3 as B2, but the system ASSUMES every decision variable is a whole number (a default prior, not gold information).
  B2 gold-independent: extracted integrality AND the system itself locates where to apply the user's corrected answer, by matching the wrong value the user restates
     against its own extracted values (no gold metadata). Parameter confirmations ask about one extracted parameter; the simulated user answers truthfully about that parameter.
The simulated USER is an oracle in all three (truthful); the SYSTEM uses gold information only in A (integrality, cell location for the judge question) and never in B2.
Rankings (sensitivity, last-mentioned) are computed from the extraction and the dialogue only in every pipeline.
Offline evaluator (gold allowed, applied after the repaired model is frozen): the repaired model is solved once (HiGHS via SciPy), its optimum x is mapped to the gold variables and checked
in the gold model: feasibility (rows, bounds, integrality; tolerance 1e-6) and regret against the gold optimum (zero tolerance 1e-6 relative). This is a SINGLE-SOLUTION evaluation
(not the set-valued protocol), so tie-dependence is not resolved; pipeline A is re-scored with it for a like-for-like comparison and its set-valued result is quoted alongside."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import rv8_lib as V
L, C, EE = V.L, V.C, V.EE; OUT = Path(__file__).resolve().parent; (OUT / "outputs").mkdir(exist_ok=True); TOL = 1e-6
def num(s):
    try: return float(str(s).replace(",", "").rstrip("%")) / (100 if str(s).endswith("%") else 1)
    except ValueError: return None
def gold_solve(G):
    n = len(G.c); sg = -1.0 if G.sense.startswith("max") else 1.0; f = lambda v, d: d if v is None else float(v)
    cons = LinearConstraint(np.array([[float(v) for v in r] for r in G.A]).reshape(-1, n), [f(v, -np.inf) for v in G.row_lb], [f(v, np.inf) for v in G.row_ub]) if G.A else []
    r = milp(c=sg * np.array([float(v) for v in G.c]), constraints=cons, integrality=np.array(G.integrality, float), bounds=Bounds([f(v, 0.0) for v in G.lb], [f(v, np.inf) for v in G.ub]))
    return (sg * r.fun) if r.status == 0 else None
def judge_single(G, vstar, M, integ):
    """M: repaired model in GOLD variable order (dict); integ: integrality used by the system. Returns outcome label and relative regret."""
    N = dict(M, integ=list(integ)); st, x, obj = EE.solve(N, integer=True)
    if st != "OPTIMAL": return f"NO_DECISION_{st}", None
    n = len(G.c); f = lambda v, d: d if v is None else float(v); x = np.asarray(x, float)
    viol = 0.0
    for i, r in enumerate(G.A):
        a = float(np.dot([float(v) for v in r], x)); s = max(1.0, abs(f(G.row_lb[i], 0.0)), abs(f(G.row_ub[i], 0.0)), max(abs(float(v)) for v in r) if r else 1.0); viol = max(viol, (f(G.row_lb[i], -np.inf) - a) / s, (a - f(G.row_ub[i], np.inf)) / s)
    for j in range(n):
        viol = max(viol, f(G.lb[j], 0.0) - x[j], x[j] - f(G.ub[j], np.inf))
        if G.integrality[j]: viol = max(viol, abs(x[j] - round(x[j])))
    if viol > TOL: return "INFEASIBLE_IN_GOLD", None
    if vstar is None: return "GOLD_UNSOLVED", None
    sg = -1.0 if G.sense.startswith("max") else 1.0; g = float(np.dot([float(v) for v in G.c], x)); reg = sg * (g - vstar); rel = reg / max(1.0, abs(vstar))
    return ("HARMLESS" if rel <= TOL else "SUBOPTIMAL"), float(rel)
def value_correct(Pg, k, G):
    """GOLD-INDEPENDENT localisation of the user's corrected answer: the user restates the answer with the right value(s); the system replaces, in its OWN extraction,
    every parameter whose value equals the wrong value. Uses only the injected/true VALUES that the user utters (conversation_key edits), never cell positions."""
    N = json.loads(json.dumps(Pg)); fam = k["family"]; e = k["edits"]; hits = 0
    if fam == "DIRECTION":
        N["sense"] = G.sense; return N, 1      # the user restates the goal (the true direction is what the user utters); the system sets its objective sense to it
    pairs = [(-num(x["old_raw"]), num(x["old_raw"])) for x in e] if fam == "SIGN" else [(num(x["new_raw"]), num(x["old_raw"])) for x in e]
    for p in EE.param_list(Pg):
        cur = EE.value(Pg, p) if p[0] in ("c", "A") else Pg[p[0]][p[1]]
        for wrong, right in pairs:
            if wrong is None or right is None: continue
            ok = abs(cur - wrong) < 1e-9 if fam == "SIGN" else abs(abs(cur) - abs(wrong)) < 1e-9
            if ok:
                new = right if fam == "SIGN" else abs(right) * (1 if cur > 0 else -1); hits += 1
                if p[0] == "c": N["c"][p[1]] = new
                elif p[0] == "A": N["A"][p[1]][p[2]] = new
                else: N[p[0]][p[1]] = new
                break
    return N, hits
def one(a):
    m, cid = a; x = V.prepare(m, cid, "policy"); row = {k: x[k] for k in ("model", "conv_id", "family", "label", "verified", "asked_judge", "failure")}
    if x["failure"]: return row
    G, T, Pg, k = x["G"], x["T"], x["Pg"], C.KEY[cid]; vstar = gold_solve(G); gi = [int(v) for v in G.integrality]; ei = [int(v) for v in Pg["integ"]]
    def apply(M, sel):
        for d, p in sorted(sel, key=repr):
            Nn = L.correct(M, G, T, d, p); M = Nn if Nn is not None else M
        return M
    conf = lambda order: frozenset(q for p in order[:3] for q in x["by_param"].get(p, [])); ALL = frozenset(x["pairs"]); POL = ALL if x["asked_judge"] else frozenset()
    vc, nh = value_correct(Pg, k, G) if x["asked_judge"] else (Pg, 0)
    row.update(gold_all_integer=all(gi), gold_any_integer=any(gi), extracted_any_integer=any(ei), integrality_differs=gi != ei, value_hits=nh, located_cells=len(x["pairs"]), judge_localised_by_value=bool(nh) if x["asked_judge"] else None, res={})
    for cname, sel in (("none", frozenset()), ("policy", POL), ("policy_last_k3", POL | conf(x["last"])), ("policy_sensitivity_k3", POL | conf(x["sens"])), ("oracle_selection", ALL)):
        confirm_only = sel - POL if cname.startswith("policy_") else frozenset()
        A_model = apply(Pg, sel)
        if cname == "none": B2_model = Pg
        elif cname == "oracle_selection": B2_model = apply(Pg, ALL)                 # upper bound (not deployable): identical cells in all pipelines
        else:
            val = lambda M, p: (EE.value(M, p) if p[0] in ("c", "A") else M[p[0]][p[1]])
            todo = conf(x["last"]) if "last" in cname else conf(x["sens"]) if "sens" in cname else frozenset()
            B2_model = apply(vc, frozenset((d, p) for d, p in todo if d[0] != "sense" and val(vc, p) == val(Pg, p)))   # a value the system already corrected is simply confirmed by the truthful user
        row["res"][cname] = dict(A=judge_single(G, vstar, A_model, gi), B1=judge_single(G, vstar, A_model, ei), B2=judge_single(G, vstar, B2_model, ei), B3=judge_single(G, vstar, B2_model, [1] * len(ei)))
    return row
if __name__ == "__main__":
    for m in V.MODELS:
        with Pool(6) as p: R = p.map(one, [(m, c) for c in C.IDS if V.rows(m)[c]["pol"]])
        (OUT / "outputs" / f"e2e_cases_{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in R)); print(m, len(R), collections.Counter(r["failure"].split(":")[0] or "OK" for r in R), flush=True)
