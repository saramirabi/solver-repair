"""Decision-repair library (Phase 1). READ-ONLY on every existing artifact; no network, no LLM call.
Maps an extracted model into the gold variable order, simulates an ORACLE-USER correction of selected parameters, and scores the repaired model
against the gold model with the existing set-valued consequence evaluator (internal/step5b consequence.evaluate, unchanged)."""
import itertools, json, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
ROOT = Path("."); CG = ROOT / "experiments" / "conversation_generation"
sys.path.insert(0, str(ROOT / "analysis_offline")); import offline_common as C   # noqa: E402
sys.path.insert(0, str(CG / "src")); import eval_extraction as EE               # noqa: E402
from lib_c import EvalConfig, LinearModel, evaluate, gold_context                # noqa: E402
from consequence.evaluator import to_jsonable                                   # noqa: E402
CFG = EvalConfig(); TOL = 1e-9
def fr(v): return None if v is None else Fraction(str(v)) if not isinstance(v, Fraction) else v
def gold_model(cid): return gold_context(EE.sel[C.KEY[cid]["problem_id"]])["model"]
def to_dict(m): return EE.from_linear(m)
def close(a, b): return abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(a)), abs(float(b)))

def changed_cells(G, T):
    """Cells where the stated (erroneous) model T differs from gold G, in gold variable order. ('sense',) | ('c', j) | ('A', i, j) | ('lo'|'hi', i)."""
    D = []
    if G.sense != T.sense: D.append(("sense",))
    D += [("c", j) for j, (x, y) in enumerate(zip(G.c, T.c)) if x != y]
    D += [("A", i, j) for i, (r1, r2) in enumerate(zip(G.A, T.A)) for j, (x, y) in enumerate(zip(r1, r2)) if x != y]
    D += [("lo", i) for i, (x, y) in enumerate(zip(G.row_lb, T.row_lb)) if x != y] + [("hi", i) for i, (x, y) in enumerate(zip(G.row_ub, T.row_ub)) if x != y]
    D += [("lb", j) for j, (x, y) in enumerate(zip(G.lb, T.lb)) if x != y] + [("ub", j) for j, (x, y) in enumerate(zip(G.ub, T.ub)) if x != y]
    return D
def cell(M, d): return {"c": lambda: M.c[d[1]], "A": lambda: M.A[d[1]][d[2]], "lo": lambda: M.row_lb[d[1]], "hi": lambda: M.row_ub[d[1]], "lb": lambda: M.lb[d[1]], "ub": lambda: M.ub[d[1]], "sense": lambda: M.sense}[d[0]]()

def permute(P, perm):
    """P (extraction dict) re-indexed so that gold variable j is P's variable perm[j]."""
    return dict(c=[P["c"][p] for p in perm], A=[[r[p] for p in perm] for r in P["A"]], lo=list(P["lo"]), hi=list(P["hi"]), integ=[P["integ"][p] for p in perm], sense=P["sense"], names=[P["names"][p] for p in perm])
def col_sig(M, j): return tuple(sorted(round(abs(float(r[j])), 9) for r in M["A"] if r[j]))
def map_variables(P, T):
    """Variable permutation aligning the extraction P with the stated model T (dict form). Returns (perm, status).
    Score of a permutation = objective coefficients equal (per variable) + column-signature overlap. Ties between different permutations are accepted only
    if they give the same permuted model (symmetric variables); otherwise AMBIGUOUS. Different dimension -> DIMENSION_MISMATCH."""
    n = len(T["c"])
    if len(P["c"]) != n: return None, "DIMENSION_MISMATCH"
    if n > 7: return None, "TOO_MANY_VARIABLES"
    best, bestperms = None, []
    for perm in itertools.permutations(range(n)):
        s = 0.0
        for j, p in enumerate(perm):
            s += 2.0 * close(abs(P["c"][p]), abs(T["c"][j])); a, b = col_sig(P, p), col_sig(T, j); s += len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
        if best is None or s > best + 1e-12: best, bestperms = s, [perm]
        elif abs(s - best) <= 1e-12: bestperms.append(perm)
    models = {json.dumps(permute(P, p), sort_keys=True, default=str) for p in bestperms}
    if len(models) > 1: return bestperms[0], "AMBIGUOUS"
    return bestperms[0], "OK"

def to_linear(Pg, G):
    """Extraction in gold variable order -> LinearModel. Variable bounds: non-negative (as assumed throughout eval_extraction.solve). Integrality as extracted."""
    n = len(Pg["c"])
    return LinearModel(c=tuple(fr(v) for v in Pg["c"]), sense="maximize" if Pg["sense"].startswith("max") else "minimize", A=tuple(tuple(fr(v) for v in r) for r in Pg["A"]),
                       row_lb=tuple(fr(v) for v in Pg["lo"]), row_ub=tuple(fr(v) for v in Pg["hi"]), lb=tuple(Fraction(0) for _ in range(n)), ub=tuple(None for _ in range(n)), integrality=tuple(int(v) for v in Pg["integ"]))

def locate(Pg, G, T, d):
    """Parameters of the gold-ordered extraction Pg that realise injected cell d of T (same variable for c/A cells; value equal in absolute value). Returns list of param tuples."""
    if d[0] == "sense": return [("sense",)] if Pg["sense"][:3] == T.sense[:3] else []
    tv = cell(T, d)
    if tv is None: return []
    out = []
    if d[0] == "c": out = [("c", d[1])] if close(abs(Pg["c"][d[1]]), abs(tv)) else []
    elif d[0] == "A": out = [("A", i, d[2]) for i, r in enumerate(Pg["A"]) if r[d[2]] and close(abs(r[d[2]]), abs(tv))]
    elif d[0] in ("lo", "hi"): out = [(k, i) for k in ("lo", "hi") for i, v in enumerate(Pg[k]) if v is not None and close(abs(v), abs(tv))]
    elif d[0] in ("lb", "ub"):   # a variable bound is a single-variable row in the extraction
        out = [(k, i) for k in ("lo", "hi") for i, v in enumerate(Pg[k]) if v is not None and close(abs(v), abs(tv)) and sum(1 for x in Pg["A"][i] if x) == 1 and Pg["A"][i][d[1]]]
    return out
def correct(Pg, G, T, d, p):
    """ORACLE USER: parameter p (which realises injected cell d) is set to the gold value of d, keeping the extraction's own sign orientation. Returns a new dict."""
    N = json.loads(json.dumps(Pg))
    if d[0] == "sense": N["sense"] = G.sense; return N
    gv, tv = cell(G, d), cell(T, d); cur = EE.value(Pg, p) if p[0] in ("c", "A") else Pg[p[0]][p[1]]
    if gv is None or tv is None or float(tv) == 0: return None
    new = float(gv) * (1 if (float(cur) > 0) == (float(tv) > 0) else -1)
    if p[0] == "c": N["c"][p[1]] = new
    elif p[0] == "A": N["A"][p[1]][p[2]] = new
    else: N[p[0]][p[1]] = new
    return N

_cache = {}
def score(G, M):
    """Existing consequence evaluator: decisions optimal in M, evaluated in gold G. Returns a small dict; never raises."""
    key = (id(G), repr(M))
    if key in _cache: return _cache[key]
    try:
        t0 = time.time(); r = evaluate(G, M, CFG); js = to_jsonable(r); feas = r.get("feasibility") or {}; reg = js.get("regret") or {}
        out = dict(cls=r.get("consequence_class", "UNDETERMINED"), status=r.get("corrupted_status"), profile=feas.get("profile") or feas.get("nominal_profile"), regret=reg if isinstance(reg, dict) else {"value": reg},
                   gold_value=js.get("gold", {}).get("v_native") if isinstance(js.get("gold"), dict) else None, certainty=r.get("certainty_status"), mode=r.get("mode_used"), seconds=round(time.time() - t0, 2), error="")
    except Exception as e:  # noqa: BLE001
        out = dict(cls="EVALUATOR_ERROR", status=None, profile=None, regret={}, gold_value=None, certainty=None, mode=None, seconds=None, error=repr(e)[:160])
    _cache[key] = out; return out
