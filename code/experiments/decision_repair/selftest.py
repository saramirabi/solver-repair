"""Self-test of the repair machinery (no LLM): the 'extraction' is the true stated model serialised into the extraction schema (variables shuffled).
Expected: (1) no correction reproduces the frozen consequence class; (2) correcting all located injected cells gives HARMLESS for every problem."""
import dataclasses, json, sys, collections, random
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent)); import repair_lib as L
C, EE = L.C, L.EE
def one(cid):
    import signal
    def al(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, al); signal.alarm(120)
    try:
        k = C.KEY[cid]; rr = C.RESULTS[k["problem_id"]]; G = L.gold_model(cid); T = EE.stated_model(cid); Td = L.to_dict(T); js = EE.to_json(Td)
        rnd = random.Random(cid); rnd.shuffle(js["variables"]); P = EE.from_json(js)
        perm, st = L.map_variables(P, Td)
        if perm is None: return dict(cid=cid, fam=k["family"], st=st)
        Pg = L.permute(P, perm); lin = lambda M: dataclasses.replace(L.to_linear(M, G), integrality=tuple(G.integrality), lb=tuple(G.lb), ub=tuple(G.ub))
        cells = L.changed_cells(G, T); M = Pg; nl = 0
        locs = {d: L.locate(Pg, G, T, d) for d in cells}      # located once on the uncorrected extraction, exactly as in run_repair.py
        for d in cells:
            ps = locs[d]; nl += bool(ps)
            for p in ps:
                N = L.correct(M, G, T, d, p); M = N if N is not None else M
        a = L.score(G, lin(Pg))["cls"]; b = L.score(G, lin(M))["cls"]; signal.alarm(0)
        return dict(cid=cid, fam=k["family"], st=st, frozen=rr["class"], none=a, all=b, cells=len(cells), located=nl, kinds=sorted({d[0] for d in cells}))
    except TimeoutError: return dict(cid=cid, fam=C.KEY[cid]["family"], st="TIMEOUT")
    except Exception as e: return dict(cid=cid, fam=C.KEY[cid]["family"], st=f"ERROR {repr(e)[:80]}")  # noqa: BLE001
if __name__ == "__main__":
    with Pool(6) as p: R = p.map(one, C.IDS)
    ok = [r for r in R if "none" in r]; S = dict(n=len(R), status=dict(collections.Counter(r["st"] for r in R)), none_reproduces_frozen_class=sum(r["none"] == r["frozen"] for r in ok), all_corrected_harmless=sum(r["all"] == "HARMLESS" for r in ok), evaluated=len(ok),
             not_harmless_after_full_correction=[(r["cid"], r["fam"], r["all"], r["cells"], r["located"], r["kinds"]) for r in ok if r["all"] != "HARMLESS"], class_mismatch=[(r["cid"], r["fam"], r["frozen"], r["none"]) for r in ok if r["none"] != r["frozen"]][:20])
    Path("results/selftest.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1)[:3500])
