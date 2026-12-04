#!/usr/bin/env python3
"""Evaluates extracted models (private/extraction_<model>/*.json) against the stated (erroneous) model of each conversation, solves them,
ranks the extracted values by decision sensitivity (+-10%), and checks where the injected value lands. Read-only on all data; writes a report.
  python3 -I -B src/eval_extraction.py gpt-5.5            real extraction output
  python3 -I -B src/eval_extraction.py --selftest         builds the JSON from the true stated model and must score 100% (tests this code, no API)
'external truth' = the stated model built from the problem statement with the injected edit (error_types_solver machinery)."""
import csv, json, sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
ET = HERE.parent / "error_types_solver"
sys.path.insert(0, str(ET))
import inject_and_label as IL  # noqa: E402
from lib_c import gold_context, set_token, convert  # noqa: E402
from consequence import LinearModel  # noqa: E402
from scipy.optimize import milp, LinearConstraint, Bounds  # noqa: E402

key = json.load(open(ET / "evaluation_only" / "conversation_key.json"))
res = {r["problem_id"]: r for r in csv.DictReader(open(ET / "error_types_results.csv"))}
sel = {s["problem_id"]: s["gold_problem"] for s in (json.loads(x) for x in open(IL.I / "step5c_eval300_PENDING_APPROVAL" / "evaluator_only" / "selected_300.jsonl") if x.strip())}
NAMES = {0: "OPTIMAL", 1: "LIMIT", 2: "INFEASIBLE", 3: "UNBOUNDED", 4: "OTHER"}


def fl(x): return None if x is None else float(x)


def solve(M, integer=True):
    """M: dict c, A, lo, hi, integ, sense. Returns status name, x, objective (in the original sense)."""
    n = len(M["c"]); sg = -1.0 if M["sense"].startswith("max") else 1.0
    cons = LinearConstraint(np.array(M["A"], float).reshape(-1, n), [-np.inf if v is None else v for v in M["lo"]], [np.inf if v is None else v for v in M["hi"]]) if M["A"] else []
    r = milp(c=sg * np.array(M["c"], float), constraints=cons, integrality=np.array(M["integ"], float) if integer else np.zeros(n), bounds=Bounds(0, np.inf))
    if r.status in (2, 4) and integer:                       # integer solves can report "infeasible/other" for an unbounded model: ask the LP relaxation
        r2 = milp(c=sg * np.array(M["c"], float), constraints=cons, integrality=np.zeros(n), bounds=Bounds(0, np.inf))
        if r2.status == 3: return "UNBOUNDED", None, None
    return NAMES.get(r.status, "OTHER"), (r.x if r.status == 0 else None), (sg * r.fun if r.status == 0 else None)


def from_linear(m):
    return dict(c=[fl(v) for v in m.c], A=[[fl(v) for v in r] for r in m.A], lo=[fl(v) for v in m.row_lb], hi=[fl(v) for v in m.row_ub],
                integ=[1 if v else 0 for v in (m.integrality or [0] * len(m.c))], sense=m.sense, names=[f"x{j+1}" for j in range(len(m.c))])


def from_json(p):
    vs = [v["name"] for v in p["variables"]]; ix = {v: i for i, v in enumerate(vs)}
    c = [0.0] * len(vs)
    for v, val in (p["objective"].get("coefficients") or {}).items():
        if v in ix: c[ix[v]] = float(val)
    A, lo, hi, cn = [], [], [], []
    for con in p["constraints"]:
        row = [0.0] * len(vs)
        for v, val in (con.get("coefficients") or {}).items():
            if v in ix: row[ix[v]] = float(val)
        s, rhs = con["sense"], float(con["rhs"])
        A.append(row); cn.append(con.get("name", "")); lo.append(rhs if s in (">=", "=") else None); hi.append(rhs if s in ("<=", "=") else None)
    return dict(c=c, A=A, lo=lo, hi=hi, integ=[1 if v.get("integer") else 0 for v in p["variables"]], sense=p["objective"]["sense"], names=vs, cnames=cn)


def to_json(M, labels=None):
    """selftest: serialise the true stated model into the extraction schema."""
    vs = M["names"]
    cons = []
    for i, row in enumerate(M["A"]):
        for sense, rhs in ((">=", M["lo"][i]), ("<=", M["hi"][i])):
            if rhs is not None:
                cons.append({"name": f"c{i}", "coefficients": {vs[j]: v for j, v in enumerate(row) if v}, "sense": sense, "rhs": rhs})
    return {"variables": [{"name": v, "integer": bool(M["integ"][j])} for j, v in enumerate(vs)],
            "objective": {"sense": M["sense"], "coefficients": {vs[j]: v for j, v in enumerate(M["c"])}}, "constraints": cons}


def param_list(M):
    P = [("c", j) for j in range(len(M["c"]))] + [("A", i, j) for i, r in enumerate(M["A"]) for j, v in enumerate(r) if v]
    return P + [("lo", i) for i, v in enumerate(M["lo"]) if v is not None] + [("hi", i) for i, v in enumerate(M["hi"]) if v is not None]


def value(M, p): return M["c"][p[1]] if p[0] == "c" else (M["A"][p[1]][p[2]] if p[0] == "A" else M[p[0]][p[1]])


def describe(M, p):
    if p[0] == "c": return f"objective coefficient of {M['names'][p[1]]} = {value(M, p):g}"
    if p[0] == "A": return f"{M['names'][p[2]]} in constraint {p[1]+1} = {value(M, p):g}"
    return f"{'lower' if p[0]=='lo' else 'upper'} limit of constraint {p[1]+1} = {value(M, p):g}"


def perturbed(M, p, f):
    N = json.loads(json.dumps(M))
    if p[0] == "c": N["c"][p[1]] *= f
    elif p[0] == "A": N["A"][p[1]][p[2]] *= f
    else: N[p[0]][p[1]] *= f
    return N


def rank_params(M):
    st, x, obj = solve(M, integer=False)
    if st != "OPTIMAL": return None
    sc = {}
    for p in param_list(M):
        s = 0.0
        for f in (0.9, 1.1):
            s2, x2, o2 = solve(perturbed(M, p, f), integer=False)
            s = 1e9 if s2 != "OPTIMAL" else max(s, abs(o2 - obj) / max(abs(obj), 1e-9), float(np.abs(x2 - x).sum()) / max(float(np.abs(x).sum()), 1e-9))
        sc[p] = s
    return sorted(sc, key=lambda p: -sc[p]), sc


def injected_values(k):
    e = k["edits"]; f = k["family"]
    def num(s):
        try: return float(str(s).replace(",", "").rstrip("%")) / (100 if str(s).endswith("%") else 1)
        except ValueError: return None
    if f == "SIGN": return [-num(e[0]["old_raw"])]
    return [num(x["new_raw"]) for x in e]


def stated_model(cid):
    k = key[cid]; pid = k["problem_id"]; ctx = gold_context(sel[pid])
    edits, _ = IL.build_injection(k["family"], pid, ctx); rec = ctx["rec"]
    for o, raw in edits: rec = set_token(rec, o, raw)
    return LinearModel.from_conversion(convert(rec, sel[pid]["split"], sel[pid]["line"], ctx["hash"]))


def main():
    selftest = "--selftest" in sys.argv
    ids = json.load(open(HERE / "private" / "ids_missed30.json"))
    model = None if selftest else sys.argv[1]
    lines = [f"# Extraction test ({'SELFTEST' if selftest else model}) on the {len(ids)} conversations that Prompt B missed\n"]
    summary = collections.Counter(); rows = []
    for cid in ids:
        k = key[cid]; rr = res[k["problem_id"]]; T = from_linear(stated_model(cid)) if k["family"] != "DIRECTION" or True else None
        if selftest: P = from_json(to_json(T))
        else:
            f = HERE / "private" / f"extraction_{model}" / f"{cid}.json"
            if not f.exists(): lines.append(f"## {cid}: no extraction file"); continue
            parsed = json.load(open(f))["parsed"]
            if not parsed: summary["unparseable"] += 1; lines.append(f"## {cid} ({k['family']}): reply could not be parsed"); continue
            try: P = from_json(parsed)
            except Exception as e:  # noqa: BLE001
                summary["bad_schema"] += 1; lines.append(f"## {cid}: bad schema ({e})"); continue
        st_t, _, ob_t = solve(T); st_p, x_p, ob_p = solve(P)
        match = st_t == st_p and (ob_t is None or abs(ob_t - ob_p) <= 1e-6 * max(1, abs(ob_t)))
        sl_t, _, ol_t = solve(T, integer=False); sl_p, _, ol_p = solve(P, integer=False)
        match_lp = sl_t == sl_p and (ol_t is None or abs(ol_t - ol_p) <= 1e-6 * max(1, abs(ol_t)))
        summary["matches_ignoring_integrality"] += match_lp; summary["integrality_only_difference"] += (not match) and match_lp
        summary["extraction_matches_stated_model"] += match; summary["solver_flags_infeasible_or_unbounded"] += st_p in ("INFEASIBLE", "UNBOUNDED")
        rk = rank_params(P); inj = injected_values(k); top3 = []; hit = None
        if rk:
            order = rk[0]; top3 = order[:3]
            hit = any(value(P, p) is not None and any(v is not None and abs(abs(value(P, p)) - abs(v)) < 1e-9 for v in inj) for p in top3)
            summary["injected_value_in_top3"] += bool(hit)
        lines.append(f"## {cid} | {k['family']} | {rr['edit'][:70]} | evaluator: {rr['class']}")
        lines.append(f"- extraction vs stated model: status {st_p} (stated {st_t}), objective {ob_p if ob_p is None else round(ob_p, 3)} (stated {ob_t if ob_t is None else round(ob_t, 3)}) -> **{'MATCH' if match else 'DIFFERENT'}**; ignoring whole-number requirements: **{'MATCH' if match_lp else 'DIFFERENT'}** (LP objective {ol_p if ol_p is None else round(ol_p, 3)} vs stated {ol_t if ol_t is None else round(ol_t, 3)})")
        lines.append(f"- extracted objective: {P['sense']} " + " + ".join(f"{c:g}*{n}" for c, n in zip(P["c"], P["names"]) if c))
        for i, row in enumerate(P["A"]):
            lhs = " + ".join(f"{v:g}*{P['names'][j]}" for j, v in enumerate(row) if v)
            for s, r in ((">=", P["lo"][i]), ("<=", P["hi"][i])):
                if r is not None: lines.append(f"  - {lhs} {s} {r:g}")
        lines.append(f"- solver on the extracted model: **{st_p}**" + ("" if st_p == "OPTIMAL" else "  <- would trigger a clarification question"))
        if rk: lines.append("- top-3 values to confirm: " + "; ".join(describe(P, p) for p in top3) + f" | injected value {inj} among them: **{'YES' if hit else 'NO'}**")
        lines.append("")
        rows.append(dict(conv_id=cid, family=k["family"], match=match, status=st_p, in_top3=hit))
    n = len(rows)
    head = [f"**Summary over {n} cases:** extraction matches the stated model in {summary['extraction_matches_stated_model']} (ignoring whole-number requirements, which the dialogue may not state: {summary['matches_ignoring_integrality']}; differences that are only integrality: {summary['integrality_only_difference']}); solver flags infeasible/unbounded in {summary['solver_flags_infeasible_or_unbounded']}; injected value in the top-3 values to confirm in {summary['injected_value_in_top3']}; unparseable {summary['unparseable']}, bad schema {summary['bad_schema']}.\n"]
    lines[1:1] = head
    out = HERE / ("EXTRACTION_SELFTEST.md" if selftest else f"EXTRACTION_TEST_{model}.md")
    out.write_text("\n".join(lines) + "\n"); print(head[0]); print("report:", out)


if __name__ == "__main__":
    main()
