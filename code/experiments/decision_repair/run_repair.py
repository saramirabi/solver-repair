"""Phase 1: downstream decision recovery under an ORACLE-USER simulation (no LLM, no network; read-only on existing artifacts).
Population per model: policy-run dialogues of Study 2 with a parsed extraction. For each case the extracted model is aligned to the gold variable order,
selected parameters that realise the injected error are set to their gold value (truthful oracle user), and the resulting model is scored against the gold model
with the existing set-valued consequence evaluator. Nothing is replaced by the gold model wholesale; mapping/extraction/evaluator failures are recorded.
Assumptions (see README.md): integrality is taken from the gold problem (the evaluator does not score domain changes; dialogues rarely state integrality);
variables are non-negative as in eval_extraction.solve; a Prompt B question about the injected answer corrects every located cell of the injection,
a parameter confirmation corrects only the confirmed parameter; a solver flag carries no parameter (conservative: no correction; optimistic variant reported)."""
import dataclasses, json, re, sys, time, collections
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import repair_lib as L
C, EE = L.C, L.EE; OUT = HERE / "outputs"; KS = (0, 1, 2, 3, 4, 5); NDRAW = 200; SEED = 20271113
NUM = re.compile(r"(?<![\w.])\$?(\d[\d,]*\.?\d*)\s?%?")
def mention_values(msgs):
    out = []
    for i, t in enumerate(msgs):
        for m in NUM.finditer(t):
            try: v = float(m.group(1).replace(",", ""))
            except ValueError: continue
            out.append((i, v))
            if "%" in m.group(0): out.append((i, v / 100))
    return out
def positions(P, ment):
    pos = {}
    for p in EE.param_list(P):
        v = abs(EE.value(P, p)); idx = [i for i, x in ment if abs(x - v) < 1e-9 or abs(x * 100 - v) < 1e-9 or abs(x / 100 - v) < 1e-9]
        if idx: pos[p] = (min(idx), max(idx))
    return pos
def summ(s):
    r = s["regret"] if isinstance(s["regret"], dict) else {}; v = r.get("R_max_rel"); rel = (v.get("float") if isinstance(v, dict) else v) if r.get("kind") == "FINITE" else None
    return dict(cls=s["cls"], profile=s["profile"], rel_regret=rel, regret_kind=r.get("kind"), status=s["status"], err=s["error"])

def _case(args):
    name, cid = args; _t0 = time.time(); k = C.KEY[cid]; rr = C.RESULTS[k["problem_id"]]; D = C.load_model_cached(name)[cid]; pol = D["pol"]
    row = dict(model=name, conv_id=cid, problem_id=k["problem_id"], family=k["family"], label=rr["label"], gold_class=rr["class"], verified=bool(pol and pol["verified"]), pb=bool(pol and pol["pb"]),
               policy_questions=(pol or {}).get("asked_n", 0), failure="", cond={})
    f = L.CG / "private" / C.MODELS[name]["extdir"] / f"{cid}.json"
    if not f.exists(): row["failure"] = "NO_EXTRACTION_FILE"; return row
    parsed = json.load(open(f))["parsed"]
    if not parsed: row["failure"] = "EXTRACTION_UNPARSEABLE"; return row
    try: P = EE.from_json(parsed)
    except Exception as e: row["failure"] = f"EXTRACTION_BAD_SCHEMA: {repr(e)[:80]}"; return row  # noqa: BLE001
    try: G = L.gold_model(cid); T = EE.stated_model(cid)
    except Exception as e: row["failure"] = f"GOLD_OR_STATED_MODEL: {repr(e)[:80]}"; return row  # noqa: BLE001
    perm, st = L.map_variables(P, L.to_dict(T)); row["map_status"] = st
    if perm is None: row["failure"] = f"MAPPING_{st}"; return row
    Pg = L.permute(P, perm); row["integrality_differs"] = [int(v) for v in Pg["integ"]] != [int(v) for v in G.integrality]
    cells = L.changed_cells(G, T); locs = {d: L.locate(Pg, G, T, d) for d in cells}; pairs = [(d, p) for d in cells for p in locs[d]]
    row.update(n_cells=len(cells), n_located_cells=sum(bool(v) for v in locs.values()), n_params=len(EE.param_list(Pg)))
    lin = lambda M: dataclasses.replace(L.to_linear(M, G), integrality=tuple(G.integrality))
    memo = {}
    def run(sel):                                    # sel: frozenset of (cell, param) pairs to correct
        if sel in memo: return memo[sel]
        M = Pg
        for d, p in sorted(sel, key=repr):
            N = L.correct(M, G, T, d, p)
            if N is not None: M = N
        memo[sel] = summ(L.score(G, lin(M))); return memo[sel]
    by_param = collections.defaultdict(list)
    for d, p in pairs: by_param[p].append((d, p))
    conf = lambda params: frozenset(x for p in params for x in by_param.get(p, []))
    ALL = frozenset(pairs); POL = ALL if row["pb"] else frozenset()
    st_lp = EE.solve(Pg, integer=False)[0]; row["solver_status_lp"] = st_lp; SOLV = ALL if st_lp in ("INFEASIBLE", "UNBOUNDED") else frozenset()
    row["stated_model"] = summ(L.score(G, T))        # the model the client was given (reference: equals the frozen label when extraction is perfect)
    cond = row["cond"]; cond["none"] = run(frozenset()); cond["policy"] = run(POL); cond["policy_solver_optimistic"] = run(POL | SOLV); cond["oracle_selection"] = run(ALL)
    params = EE.param_list(Pg); N = len(params); rk = EE.rank_params(Pg); sens = rk[0] if rk else params
    dl = json.load(open(L.CG / "private" / C.MODELS[name]["pol"] / f"{cid}.json"))["dialogue"]; pos = positions(Pg, mention_values([x["Client"] for x in dl if "Client" in x]))
    first = sorted(pos, key=lambda p: (pos[p][0], params.index(p))) + [p for p in params if p not in pos]; last = sorted(pos, key=lambda p: (-pos[p][1], params.index(p))) + [p for p in params if p not in pos]
    rng = np.random.default_rng([SEED, int(cid[1:9], 16)])
    draws = [list(rng.permutation(N)) for _ in range(NDRAW)]
    for kk in KS:
        for nm, order in (("sensitivity", sens), ("first", first), ("last", last)):
            cond[f"confirm_{nm}_k{kk}"] = run(conf(order[:kk])); cond[f"policy_{nm}_k{kk}"] = run(POL | conf(order[:kk]))
        for pre, base in (("confirm", frozenset()), ("policy", POL)):
            rs = [run(base | conf([params[i] for i in d[:kk]])) for d in draws]
            rel = [r["rel_regret"] for r in rs if r["rel_regret"] is not None]
            cond[f"{pre}_random_k{kk}"] = dict(p_harmless=float(np.mean([r["cls"] == "HARMLESS" for r in rs])), p_feasible=float(np.mean([r["profile"] == "ALL_FEASIBLE" for r in rs])), mean_rel_regret=float(np.mean(rel)) if rel else None, p_regret_defined=len(rel) / len(rs))
    row["n_confirmable"] = N; row["hits_top3"] = {nm: sum(p in by_param for p in order[:3]) for nm, order in (("sensitivity", sens), ("first", first), ("last", last))}; row["n_error_params"] = len(by_param); row["n_evaluations"] = len(memo); row["seconds"] = round(time.time() - _t0, 1); return row

class _Timeout(Exception): pass
def _alarm(*_): raise _Timeout()
CASE_LIMIT = 120          # seconds per case; a timeout is recorded as a failure (never dropped)
def case(args):
    import signal
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(CASE_LIMIT)
    try: r = _case(args); signal.alarm(0); return r
    except _Timeout:
        name, cid = args; k = C.KEY[cid]; rr = C.RESULTS[k["problem_id"]]; pol = C.load_model_cached(name)[cid]["pol"]
        return dict(model=name, conv_id=cid, problem_id=k["problem_id"], family=k["family"], label=rr["label"], gold_class=rr["class"], verified=bool(pol and pol["verified"]), pb=bool(pol and pol["pb"]), policy_questions=(pol or {}).get("asked_n", 0), failure=f"TIMEOUT: evaluation exceeded {CASE_LIMIT}s", cond={})
    except Exception as e:  # noqa: BLE001  recorded, never dropped
        name, cid = args; k = C.KEY[cid]; rr = C.RESULTS[k["problem_id"]]; pol = C.load_model_cached(name)[cid]["pol"]
        signal.alarm(0)
        return dict(model=name, conv_id=cid, problem_id=k["problem_id"], family=k["family"], label=rr["label"], gold_class=rr["class"], verified=bool(pol and pol["verified"]), pb=bool(pol and pol["pb"]), policy_questions=(pol or {}).get("asked_n", 0), failure=f"PIPELINE_ERROR: {repr(e)[:120]}", cond={})

_M = {}
def _lm(name):
    if name not in _M: _M[name] = C.load_model(name)
    return _M[name]
C.load_model_cached = _lm

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); t0 = time.time(); names = sys.argv[1:] or list(C.MODELS)
    for name in names:
        ids = [cid for cid in C.IDS if _lm(name)[cid]["pol"]]
        rows = []
        with Pool(6) as pool:
            for i, r in enumerate(pool.imap_unordered(case, [(name, c) for c in ids], chunksize=1), 1):
                rows.append(r)
                if i % 20 == 0: print(name, i, "/", len(ids), round(time.time() - t0), "s", flush=True)
        rows.sort(key=lambda r: ids.index(r["conv_id"]))
        (OUT / f"repair_cases_{name}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows)); print(name, len(rows), "cases", collections.Counter(r["failure"].split(":")[0] or "OK" for r in rows), round(time.time() - t0), "s", flush=True)
