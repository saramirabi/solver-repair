"""Shared context builder for the Version 8 revision experiments (read-only on all frozen artifacts; no LLM, no network).
prepare(model, cid, arm) loads the dialogue of the given ARM ('policy' or 'baseline'), its extraction, aligns it to the gold variable order and returns everything the
recovery, end-to-end and ranking analyses need. Reuses experiments/decision_repair/repair_lib.py and run_repair.py helpers unchanged."""
import collections, dataclasses, json, sys
from pathlib import Path
import numpy as np
ROOT = Path("."); RV = ROOT / "revision_v8"
sys.path.insert(0, str(ROOT / "experiments" / "decision_repair")); import repair_lib as L, run_repair as RR   # noqa: E402
C, EE = L.C, L.EE; SEED = 20271113; MODELS = ("GPT", "Gemini", "Claude")
BASE_EXT = RV / "experiments" / "baseline_decision_recovery" / "extractions"      # new baseline extractions (one folder per model)
_M = {}
def rows(model):
    if model not in _M: _M[model] = C.load_model(model)
    return _M[model]
def ext_path(model, cid, arm): return (L.CG / "private" / C.MODELS[model]["extdir"] / f"{cid}.json") if arm == "policy" else (BASE_EXT / model / f"{cid}.json")
def dlg_path(model, cid, arm): return L.CG / "private" / C.MODELS[model]["pol" if arm == "policy" else "base"] / f"{cid}.json"

def prepare(model, cid, arm="policy"):
    k = C.KEY[cid]; rr = C.RESULTS[k["problem_id"]]; run = rows(model)[cid]["pol" if arm == "policy" else "base"]
    ctx = dict(model=model, conv_id=cid, arm=arm, problem_id=k["problem_id"], family=k["family"], label=rr["label"], gold_class=rr["class"], exists=bool(run), verified=bool(run and run["verified"]),
               asked_judge=bool(run and run.get("pb")), asked_keyword=bool(run and run.get("lenient")), agent_turns=(run or {}).get("agent_turns"), first_turn=(run or {}).get("first_turn"), policy_questions=(run or {}).get("asked_n", 0), failure="")
    if not run: ctx["failure"] = "NO_DIALOGUE"; return ctx
    f = ext_path(model, cid, arm)
    if not f.exists(): ctx["failure"] = "NO_EXTRACTION_FILE"; return ctx
    parsed = json.load(open(f))["parsed"]
    if not parsed: ctx["failure"] = "EXTRACTION_UNPARSEABLE"; return ctx
    try: P = EE.from_json(parsed)
    except Exception as e: ctx["failure"] = f"EXTRACTION_BAD_SCHEMA: {repr(e)[:60]}"; return ctx  # noqa: BLE001
    G = L.gold_model(cid); T = EE.stated_model(cid); perm, st = L.map_variables(P, L.to_dict(T)); ctx.update(P=P, G=G, T=T, map_status=st)
    if perm is None: ctx["failure"] = f"MAPPING_{st}"; return ctx
    Pg = L.permute(P, perm); cells = L.changed_cells(G, T); locs = {d: L.locate(Pg, G, T, d) for d in cells}; pairs = [(d, p) for d in cells for p in locs[d]]
    by_param = collections.defaultdict(list)
    for d, p in pairs: by_param[p].append((d, p))
    params = EE.param_list(Pg); rk = EE.rank_params(Pg); sens = rk[0] if rk else params; score = rk[1] if rk else {}
    dl = json.load(open(dlg_path(model, cid, arm)))["dialogue"]; cl = [x["Client"] for x in dl if "Client" in x]; pos = RR.positions(Pg, RR.mention_values(cl))
    first = sorted(pos, key=lambda p: (pos[p][0], params.index(p))) + [p for p in params if p not in pos]; last = sorted(pos, key=lambda p: (-pos[p][1], params.index(p))) + [p for p in params if p not in pos]
    ctx.update(perm=perm, Pg=Pg, cells=cells, locs=locs, pairs=pairs, by_param=dict(by_param), params=params, sens=sens, sens_score=score, sens_ok=bool(rk), first=first, last=last, pos=pos, n_client_turns=len(cl),
               integrality_differs=[int(v) for v in Pg["integ"]] != [int(v) for v in G.integrality], lp_status=EE.solve(Pg, integer=False)[0])
    return ctx

def boot(x, n=10000, seed=SEED):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def mcnemar(b, c):
    from math import comb
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0.0] * len(ps); m = 0.0
    for r, i in enumerate(o): m = max(m, min(1.0, (len(ps) - r) * ps[i])); out[i] = m
    return out
