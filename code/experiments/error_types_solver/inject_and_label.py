#!/usr/bin/env python3
"""Solver side only. Injects one error from five families into each of the 300 problem models (RULES.md, hash-frozen),
solves the original and the erroneous model, and labels the consequence with the unchanged v1.2 evaluator.
Run: python3 -I -B inject_and_label.py [--limit N]"""
import argparse, collections, csv, hashlib, itertools, json, sys, time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = Path("internal")
sys.path.insert(0, str(I / "step5c_task1_controlled_injection_100"))
from lib_c import EvalConfig, LinearModel, convert, evaluate, gold_context, hu, set_token  # noqa: E402
from consequence.evaluator import to_jsonable  # noqa: E402
import s2_perturb as P2  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import textrules as TR  # noqa: E402

SEED = 20271001
FAMILIES = ["SWAP", "DIRECTION", "UNIT_SCALE", "SIGN", "NUMERIC"]          # assignment order
PER = 60
KINDS = ("objective_coefficient", "constraint_coefficient", "constraint_rhs")
FACTORS = [("x10", Fraction(10)), ("x100", Fraction(100)), ("x1000", Fraction(1000)), ("/10", Fraction(1, 10)),
           ("/100", Fraction(1, 100)), ("/1000", Fraction(1, 1000)), ("x60", Fraction(60)), ("/60", Fraction(1, 60))]
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}


def h(*parts):
    return int(hashlib.sha256("|".join(str(x) for x in (SEED,) + parts).encode()).hexdigest(), 16)


def u(*parts):
    return (h(*parts) % 10**9) / 10**9


def numval(x):
    """Plain float from an evaluator quantity that may be a dict with 'float', a number, or None."""
    x = to_jsonable(x) if x is not None else None
    if isinstance(x, dict):
        return x.get("float", x.get("kind"))
    return x


def label_of(cls):
    return "REQUIRED" if cls in SAFETY or cls == "CONSEQUENTIAL_SUBOPTIMAL" else ("NOT_REQUIRED" if cls == "HARMLESS" else "UNRESOLVED")


def numeric_literal(raw):
    try:
        Fraction(str(raw).replace(",", "").rstrip("%"))
        return True
    except (ValueError, ZeroDivisionError):
        return False


def admissible(ctx):          # Amendment 1: the raw token must be a numeric literal (no implicit coefficients)
    doc = ctx["rec"]["document"]          # Amendment 2: the numeric token must occur exactly once in the statement text
    ok = [o for o in ctx["occ"] if o.kind in KINDS and o.value is not None and o.value > 0 and numeric_literal(o.raw)
          and TR.unique_token(doc, o.raw) is not None]
    groups = collections.Counter(o.param_group for o in ok)
    return [o for o in ok if groups[o.param_group] == 1]


def swap_pairs(occs):
    out = []
    for a, b in itertools.combinations(occs, 2):
        if a.kind != b.kind or a.value == b.value:
            continue
        ok = (a.kind == "objective_coefficient") or (a.kind == "constraint_coefficient" and a.const_index == b.const_index) \
            or (a.kind == "constraint_rhs" and a.const_index != b.const_index)
        if ok:
            out.append((a, b))
    return out


def dec_str(fr, places=6):
    s = f"{float(fr):.{places}f}".rstrip("0").rstrip(".")
    return s or "0"


def build_injection(fam, pid, ctx):
    """Returns a list of (occ, new_raw) edits and a description dict, or None if not possible."""
    occs = admissible(ctx)
    if fam == "DIRECTION":
        if not TR.has_direction_word(ctx["rec"]["document"]):          # Amendment 2
            return None
        o = next(o for o in ctx["occ"] if o.occ_id == "OBJ.direction")
        new = "minimize" if str(o.raw).lower().startswith("max") else "maximize"
        return [(o, new)], {"edit": f"sense {o.raw} -> {new}"}
    if fam == "SWAP":
        pairs = swap_pairs(occs)
        if not pairs:
            return None
        a, b = sorted(pairs, key=lambda p: h("swap", pid, p[0].occ_id, p[1].occ_id))[0]
        return [(a, str(b.raw)), (b, str(a.raw))], {"edit": f"swap {a.occ_id}({a.raw}) <-> {b.occ_id}({b.raw})", "kinds": a.kind}
    if not occs:
        return None
    o = sorted(occs, key=lambda x: h(fam, "occ", pid, x.occ_id))[0]
    v = Fraction(str(o.raw).replace(",", "").rstrip("%"))
    if fam == "SIGN":
        return [(o, "-" + str(o.raw).lstrip("-"))], {"edit": f"negate {o.occ_id} ({o.raw})", "kind": o.kind}
    if fam == "UNIT_SCALE":
        name, f = FACTORS[h("factor", pid) % len(FACTORS)]
        base = Fraction(str(o.value)) if str(o.raw).endswith("%") else v
        nv = base * f
        return [(o, dec_str(nv))], {"edit": f"scale {o.occ_id} ({o.raw}) {name} -> {dec_str(nv)}", "factor": name, "kind": o.kind}
    if fam == "NUMERIC":
        fam_size = ["SMALL", "MODERATE", "LARGE"][h("size", pid) % 3]
        d0 = P2.decimals(str(o.raw).rstrip("%"))
        nv, d, rel, how = P2.perturb(v, fam_size, ("pilot", pid), False, d0, str(o.raw).endswith("%"))
        raw = P2.fmt(nv, d) + ("%" if str(o.raw).endswith("%") else "")
        return [(o, raw)], {"edit": f"numeric {o.occ_id} ({o.raw}) -> {raw}", "size_family": P2.realised_family(rel), "rel_change": round(float(rel), 4), "kind": o.kind}
    raise ValueError(fam)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    sel = [json.loads(x) for x in open(I / "step5c_eval300_PENDING_APPROVAL" / "evaluator_only" / "selected_300.jsonl") if x.strip()][: a.limit]
    ctxs = {s["problem_id"]: gold_context(s["gold_problem"]) for s in sel}
    gp = {s["problem_id"]: s["gold_problem"] for s in sel}
    pids = sorted(ctxs, key=lambda p: h("order", p))
    # eligibility
    elig = {p: {f: build_injection(f, p, ctxs[p]) is not None for f in FAMILIES} for p in pids if ctxs[p] is not None}
    assign, left = {}, [p for p in pids if p in elig]
    n_target = PER if a.limit is None else max(1, len(left) // len(FAMILIES))
    for f in FAMILIES:
        pool = [p for p in left if elig[p][f]][:n_target]
        for p in pool:
            assign[p] = (f, "primary")
        left = [p for p in left if p not in assign]
    rr = itertools.cycle([f for f in FAMILIES if f != "SWAP"])
    for p in left:                                         # leftovers, round robin, reported
        for _ in range(len(FAMILIES)):
            f = next(rr)
            if elig[p][f]:
                assign[p] = (f, "round_robin_leftover"); break
    cfg = EvalConfig()
    rows, edit_log = [], []
    for k, p in enumerate(sorted(assign, key=lambda x: pids.index(x)), 1):
        fam, how = assign[p]; ctx = ctxs[p]; g = gp[p]; gm = ctx["model"]
        edits, desc = build_injection(fam, p, ctx)
        edit_log.append({"problem_id": p, "family": fam, "edits": [{"kind": o.kind, "old_raw": str(o.raw), "new_raw": raw, "family": fam} for o, raw in edits]})
        rec = ctx["rec"]
        try:
            for o, raw in edits:
                rec = set_token(rec, o, raw)
            conv = convert(rec, g["split"], g["line"], ctx["hash"])
            if conv.status != "ok":
                raise ValueError(f"conversion status {conv.status}")
            corr = LinearModel.from_conversion(conv)
        except Exception as e:  # noqa: BLE001  never repaired
            rows.append({"problem_id": p, "family": fam, "assignment": how, "edit": desc["edit"], "class": "NOT_EVALUABLE", "label": "UNRESOLVED", "error": repr(e)[:160]})
            continue
        ident = evaluate(gm, gm, cfg).get("consequence_class")
        t0 = time.time(); res = evaluate(gm, corr, cfg); dt = time.time() - t0
        js = to_jsonable(res); cls = res.get("consequence_class", "UNDETERMINED"); feas = res.get("feasibility") or {}; reg = js.get("regret") or {}
        ref = to_jsonable((res.get("gold") or {}).get("v_native")); shift = js.get("optimal_value_shift")
        changed = {"objective_coef": sum(x != y for x, y in zip(corr.c, gm.c)), "matrix": sum(x != y for r1, r2 in zip(corr.A, gm.A) for x, y in zip(r1, r2)),
                   "row_limits": sum(x != y for x, y in zip(corr.row_lb + corr.row_ub, gm.row_lb + gm.row_ub)), "bounds": sum(x != y for x, y in zip(corr.lb + corr.ub, gm.lb + gm.ub)),
                   "sense": int(corr.sense != gm.sense)}
        rows.append({"problem_id": p, "family": fam, "assignment": how, "edit": desc["edit"], "detail": json.dumps({k: v for k, v in desc.items() if k != "edit"}),
                     "cells_changed": json.dumps(changed), "identity_control": ident,
                     "reference_status": (res.get("gold") or {}).get("status"), "reference_objective": json.dumps(numval(ref)),
                     "corrupted_status": res.get("corrupted_status"), "optimal_value_shift": json.dumps(numval(shift)),
                     "feasible_set_relation": json.dumps(js.get("feasible_set_relation"), default=str)[:80],
                     "feasibility_profile": feas.get("profile") or feas.get("nominal_profile"), "max_true_violation": json.dumps(numval(feas.get("V_max"))),
                     "regret": json.dumps(numval(reg)), "regret_kind": reg.get("kind") if isinstance(reg, dict) else None,
                     "class": cls, "certainty": res.get("certainty_status"), "mode": res.get("mode_used"), "label": label_of(cls), "seconds": round(dt, 2), "error": ""})
        if k % 25 == 0:
            print(k, "done", flush=True)
    if a.limit is None:
        (HERE / "evaluation_only").mkdir(exist_ok=True)
        (HERE / "evaluation_only" / "edits.jsonl").write_text("".join(json.dumps(e) + "\n" for e in edit_log))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / ("error_types_results.csv" if a.limit is None else "error_types_results_smoke.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("rows", len(rows), "| assignment", dict(collections.Counter(r["family"] for r in rows)), "| leftovers", sum(r["assignment"] != "primary" for r in rows))
    print("identity control non-HARMLESS:", sum(r.get("identity_control") not in (None, "HARMLESS") for r in rows))


if __name__ == "__main__":
    main()
