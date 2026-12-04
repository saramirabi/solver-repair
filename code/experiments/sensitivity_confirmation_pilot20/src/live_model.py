"""LIVE SIDE — structured model from an extracted conversation model, with a parameter registry.

Input: one extraction record (R1-style schema extended with message ids and units) plus the live dialogue messages.
Output: a validated model, a registry of user-supplied numeric parameters, and HiGHS solve results.

This module never reads files and never imports evaluation-side code (tests/test_firewall.py checks this).

Extraction schema (per conversation):
{"variables": [{"id": "x1", "name": str, "integer": bool|null, "span": str|null, "msg": int|null}],
 "objective": {"sense": "maximize"|"minimize"|null, "sense_span": str|null, "sense_msg": int|null,
               "coefficients": [{"var": "x1", "value": num|null, "span": str|null, "msg": int|null, "unit": str|null}]},
 "constraints": [
   {"id": "c1", "type": "linear", "description": str, "terms": [{"var", "value", "span", "msg", "unit"}], "op": "<="|">="|"=",
    "rhs": {"value", "span", "msg", "unit"}},
   {"id": "c2", "type": "ratio", "var": "x1", "op": "<="|">=", "fraction": {"value", "span", "msg", "unit"}},
   {"id": "c3", "type": "multiple", "lhs_var": "x1", "op": "<="|">=", "factor": {"value", "span", "msg", "unit"}, "rhs_var": "x2"},
   {"id": "c4", "type": "bound", "var": "x1", "op": "<="|">=", "rhs": {"value", "span", "msg", "unit"}}],
 "notes": str}
"msg" is the index of the dialogue message that contains the verbatim span.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

FEAS_TOL = 1e-6
KINDS = {"objective_coefficient", "constraint_coefficient", "constraint_rhs", "ratio_fraction", "multiple_factor", "bound"}


@dataclass
class Param:
    pid: str            # e.g. "obj.x1", "c1.x2", "c1.rhs", "c2.fraction", "c3.factor", "c4.rhs"
    kind: str
    value: float
    span: str | None
    msg: int | None
    speaker: str | None
    unit: str | None
    var: str | None = None
    constraint: str | None = None
    integer_var_bound: bool = False


@dataclass
class Built:
    ok: bool
    reason: str | None
    var_ids: list = field(default_factory=list)
    var_names: list = field(default_factory=list)
    sense: str | None = None
    c: list = field(default_factory=list)
    rows: list = field(default_factory=list)          # (constraint_id, coeffs, op, rhs)
    lb: list = field(default_factory=list)
    ub: list = field(default_factory=list)
    integer: list = field(default_factory=list)
    params: list = field(default_factory=list)
    issues: list = field(default_factory=list)


def _norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _prov(entry, messages, where, issues):
    """Return (speaker, ok) for a value's provenance; record issues."""
    msg, span = entry.get("msg"), entry.get("span")
    if msg is None or span is None or not (0 <= msg < len(messages)):
        issues.append(f"{where}: missing or invalid provenance")
        return None, False
    if _norm(span) not in _norm(messages[msg]["text"]):
        issues.append(f"{where}: span not verbatim in message {msg}")
        return messages[msg]["speaker"], False
    return messages[msg]["speaker"], True


def build(extraction: dict, messages: list, percent_coefficients_as_fraction: bool = False) -> Built:
    """Validate an extraction against the live dialogue and build the model. Never fills a missing value.
    percent_coefficients_as_fraction (post-hoc schema correction, default OFF): a coefficient whose stated unit is a
    percentage (unit starts with "%" or contains "percent") is divided by 100. Uses only the extraction; applied to every case."""
    if percent_coefficients_as_fraction:
        extraction = _percent_fix(extraction)
    m, issues = extraction, []
    b = Built(ok=False, reason=None)
    vars_ = [v["id"] for v in m.get("variables", [])]
    if not vars_:
        b.reason = "no variables"
        return b
    if len(set(vars_)) != len(vars_):
        b.reason = "duplicate variable ids"
        return b
    idx = {v: i for i, v in enumerate(vars_)}
    n = len(vars_)
    b.var_ids, b.var_names = vars_, [v.get("name") for v in m["variables"]]
    b.integer = [1 if v.get("integer") else 0 for v in m["variables"]]
    b.lb, b.ub = [0.0] * n, [None] * n
    sense = (m.get("objective") or {}).get("sense")
    if sense not in ("minimize", "maximize"):
        b.reason = "objective sense unknown"
        return b
    b.sense = sense

    def add_param(pid, kind, entry, var=None, con=None):
        spk, ok = _prov(entry, messages, pid, issues)
        v = entry.get("value")
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            issues.append(f"{pid}: non-numeric value")
            return None
        p = Param(pid=pid, kind=kind, value=float(v), span=entry.get("span"), msg=entry.get("msg"), speaker=spk if ok else None,
                  unit=entry.get("unit"), var=var, constraint=con)
        b.params.append(p)
        return p

    c = [0.0] * n
    coefs = (m.get("objective") or {}).get("coefficients") or []
    if not coefs:
        b.reason = "no objective coefficients"
        return b
    for t in coefs:
        if t.get("var") not in idx:
            b.reason = f"objective refers to unknown variable {t.get('var')}"
            return b
        if t.get("value") is None:
            b.reason = f"objective coefficient of {t['var']} missing"
            return b
        add_param(f"obj.{t['var']}", "objective_coefficient", t, var=t["var"])
        c[idx[t["var"]]] = float(t["value"])
    b.c = c

    for con in m.get("constraints", []):
        cid, ty, op = con.get("id"), con.get("type"), con.get("op")
        if op not in ("<=", ">=", "="):
            b.reason = f"{cid}: bad operator"
            return b
        a = [0.0] * n
        if ty == "linear":
            for t in con.get("terms", []):
                if t.get("var") not in idx or t.get("value") is None:
                    b.reason = f"{cid}: coefficient missing"
                    return b
                a[idx[t["var"]]] += float(t["value"])
                add_param(f"{cid}.{t['var']}", "constraint_coefficient", t, var=t["var"], con=cid)
            r = con.get("rhs") or {}
            if r.get("value") is None:
                b.reason = f"{cid}: rhs missing"
                return b
            add_param(f"{cid}.rhs", "constraint_rhs", r, con=cid)
            b.rows.append((cid, a, op, float(r["value"])))
        elif ty == "ratio":
            f = con.get("fraction") or {}
            if f.get("value") is None or con.get("var") not in idx:
                b.reason = f"{cid}: fraction missing"
                return b
            if not (0.0 <= float(f["value"]) <= 1.0):
                issues.append(f"{cid}: fraction outside [0,1]")
            add_param(f"{cid}.fraction", "ratio_fraction", f, var=con["var"], con=cid)
            a = [-float(f["value"])] * n
            a[idx[con["var"]]] += 1.0
            b.rows.append((cid, a, op, 0.0))
        elif ty == "multiple":
            k = con.get("factor") or {}
            if k.get("value") is None or con.get("lhs_var") not in idx or con.get("rhs_var") not in idx:
                b.reason = f"{cid}: factor missing"
                return b
            add_param(f"{cid}.factor", "multiple_factor", k, var=con["lhs_var"], con=cid)
            a[idx[con["lhs_var"]]] += 1.0
            a[idx[con["rhs_var"]]] -= float(k["value"])
            b.rows.append((cid, a, op, 0.0))
        elif ty == "bound":
            r = con.get("rhs") or {}
            if r.get("value") is None or con.get("var") not in idx:
                b.reason = f"{cid}: bound missing"
                return b
            p = add_param(f"{cid}.rhs", "bound", r, var=con["var"], con=cid)
            if p is not None:
                p.integer_var_bound = bool(b.integer[idx[con["var"]]])
            a[idx[con["var"]]] = 1.0
            b.rows.append((cid, a, op, float(r["value"])))
        else:
            b.reason = f"{cid}: unknown type {ty}"
            return b
    b.issues = issues
    b.ok = True
    return b


def _is_pct(u):
    return bool(u) and (u.strip().startswith("%") or "percent" in u.lower())


def _percent_fix(m):
    m = copy.deepcopy(m)
    for t in (m.get("objective") or {}).get("coefficients") or []:
        if t.get("value") is not None and _is_pct(t.get("unit")):
            t["value"] = t["value"] / 100.0
    for con in m.get("constraints", []):
        for t in con.get("terms", []) if con.get("type") == "linear" else []:
            if t.get("value") is not None and _is_pct(t.get("unit")):
                t["value"] = t["value"] / 100.0
    return m


def with_value(b: Built, pid: str, new_value: float) -> Built:
    """Copy of the model with ONE parameter set to new_value (rebuilt from the registry semantics)."""
    nb = copy.deepcopy(b)
    p = next(q for q in nb.params if q.pid == pid)
    old, p.value = p.value, float(new_value)
    idx = {v: i for i, v in enumerate(nb.var_ids)}
    if p.kind == "objective_coefficient":
        nb.c[idx[p.var]] = p.value
        return nb
    for k, (cid, a, op, rhs) in enumerate(nb.rows):
        if cid != p.constraint:
            continue
        a = list(a)
        if p.kind in ("constraint_rhs", "bound"):
            rhs = p.value
        elif p.kind == "constraint_coefficient":
            a[idx[p.var]] += p.value - old
        elif p.kind == "ratio_fraction":
            a = [x + (old - p.value) for x in a]
        elif p.kind == "multiple_factor":
            other = [j for j in range(len(a)) if j != idx[p.var] and a[j] != 0]
            for j in other:
                a[j] = -p.value
        nb.rows[k] = (cid, a, op, rhs)
    return nb


@dataclass
class Solve:
    status: str                 # OPTIMAL | INFEASIBLE | UNBOUNDED | ERROR
    x: list | None = None
    objective: float | None = None
    slacks: dict | None = None
    message: str | None = None


def solve(b: Built, time_limit: float = 30.0) -> Solve:
    n = len(b.var_ids)
    sign = -1.0 if b.sense == "maximize" else 1.0
    cons = []
    if b.rows:
        A = np.array([r[1] for r in b.rows], dtype=float)
        lo = np.array([r[3] if r[2] in (">=", "=") else -np.inf for r in b.rows], dtype=float)
        hi = np.array([r[3] if r[2] in ("<=", "=") else np.inf for r in b.rows], dtype=float)
        cons.append(LinearConstraint(A, lo, hi))
    bounds = Bounds(np.array([x if x is not None else -np.inf for x in b.lb], dtype=float),
                    np.array([x if x is not None else np.inf for x in b.ub], dtype=float))
    try:
        res = milp(sign * np.array(b.c, dtype=float), constraints=cons, bounds=bounds,
                   integrality=np.array(b.integer, dtype=int), options={"mip_rel_gap": 0.0, "time_limit": time_limit, "presolve": True})
    except Exception as e:  # noqa: BLE001
        return Solve("ERROR", message=repr(e)[:200])
    if res.status == 0 and res.x is not None:
        x = [float(v) for v in res.x]
        sl = {cid: (rhs - float(np.dot(a, x))) if op == "<=" else (float(np.dot(a, x)) - rhs) if op == ">=" else abs(float(np.dot(a, x)) - rhs)
              for cid, a, op, rhs in b.rows}
        return Solve("OPTIMAL", x=x, objective=float(np.dot(b.c, x)), slacks=sl, message=res.message)
    if res.status == 2:
        return Solve("INFEASIBLE", message=res.message)
    if res.status == 3:
        return Solve("UNBOUNDED", message=res.message)
    return Solve("ERROR", message=f"status {res.status}: {res.message}")


def max_scaled_violation(b: Built, x) -> float:
    """Largest scaled violation of x in model b (same scaling idea as protocol v1.2 §4, re-implemented here)."""
    worst = 0.0
    for _, a, op, rhs in b.rows:
        lhs = float(np.dot(a, x))
        s = max(1.0, abs(rhs), max((abs(v) for v in a), default=0.0))
        if op in ("<=", "="):
            worst = max(worst, (lhs - rhs) / s)
        if op in (">=", "="):
            worst = max(worst, (rhs - lhs) / s)
    for j, v in enumerate(x):
        if b.lb[j] is not None:
            worst = max(worst, (b.lb[j] - v) / max(1.0, abs(b.lb[j])))
        if b.ub[j] is not None:
            worst = max(worst, (v - b.ub[j]) / max(1.0, abs(b.ub[j])))
    return max(0.0, worst)


def objective_of(b: Built, x) -> float:
    return float(np.dot(b.c, x))
