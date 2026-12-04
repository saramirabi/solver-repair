"""Solver backends for the Step 5B consequence evaluator.

NumericBackend: SciPy `milp` (HiGHS) with mip_rel_gap = 0. The status comes from the HiGHS model
status code, not SciPy's coarse code. SciPy maps HiGHS "model error" to its 'infeasible' code 2,
and "unbounded or infeasible" (HiGHS 9, typical for unbounded MILPs) to 'other' code 4.
Ambiguous or contradictory statuses are resolved by a c = 0 feasibility solve plus a
recession-ray LP. A solver failure is never reported as infeasibility.

ExactBackend: rational arithmetic for SMALL tractable models only (Protocol v1.2 §3: optional
verification). Pointed LPs use vertex/extreme-ray enumeration. Pure-integer models use bounded
enumeration, with an exactly verified numeric incumbent where the box is unbounded.
Anything else raises ExactUnsupported; nothing is approximated.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import Problem, to_fraction

OPTIMAL, INFEASIBLE, UNBOUNDED, UNRESOLVED = "OPTIMAL", "INFEASIBLE", "UNBOUNDED", "UNRESOLVED"
_HIGHS_RE = re.compile(r"HiGHS Status (\d+)")
H_OPTIMAL, H_INFEASIBLE, H_UNB_OR_INF, H_UNBOUNDED, H_TIME, H_ITER = 7, 8, 9, 10, 13, 14


class ExactUnsupported(Exception):
    """The exact backend cannot handle this problem (not an error in the model)."""


@dataclass
class Outcome:
    status: str                      # OPTIMAL | INFEASIBLE | UNBOUNDED | UNRESOLVED
    mode: str                        # NUMERIC | EXACT
    value: Any = None                # minimised objective c·x (OPTIMAL only)
    x: Optional[List[Any]] = None    # optimal point, or a feasible point when UNBOUNDED
    ray: Optional[List[Any]] = None  # improving recession direction when UNBOUNDED
    reason: Optional[str] = None     # TIMEOUT | SOLVER_ERROR | STATUS_UNRESOLVED | SOLUTION_CHECK_FAILED
    detail: Dict[str, Any] = field(default_factory=dict)


# =========================================================================================
# Numeric (HiGHS) backend
# =========================================================================================

def _scaled_residual(problem: Problem, x: Sequence[float]) -> float:
    worst = 0.0
    for a, l, u in zip(problem.A, problem.row_lb, problem.row_ub):
        ax = float(np.dot(a, x))
        amax = max((abs(v) for v in a), default=0.0)
        if u is not None:
            worst = max(worst, (ax - u) / max(1.0, abs(u), amax))
        if l is not None:
            worst = max(worst, (l - ax) / max(1.0, abs(l), amax))
    for xj, l, u in zip(x, problem.lb, problem.ub):
        if u is not None:
            worst = max(worst, (xj - u) / max(1.0, abs(u)))
        if l is not None:
            worst = max(worst, (l - xj) / max(1.0, abs(l)))
    return worst


class NumericBackend:
    mode = "NUMERIC"

    def __init__(self, time_limit: float = 10.0, tau_feas: float = 1e-6, tau_int: float = 1e-6,
                 ray_tol: float = 1e-9):
        self.time_limit = time_limit
        self.tau_feas = tau_feas
        self.tau_int = tau_int
        self.ray_tol = ray_tol
        self.calls = 0

    # -- raw solve --------------------------------------------------------------------------
    def _run(self, problem: Problem):
        from scipy.optimize import Bounds, LinearConstraint, milp

        self.calls += 1
        inf = np.inf
        c = np.asarray([float(v) for v in problem.c], dtype=float)
        lb = np.asarray([-inf if v is None else float(v) for v in problem.lb], dtype=float)
        ub = np.asarray([inf if v is None else float(v) for v in problem.ub], dtype=float)
        cons = []
        if problem.A:
            A = np.asarray([[float(v) for v in r] for r in problem.A], dtype=float)
            rl = np.asarray([-inf if v is None else float(v) for v in problem.row_lb], dtype=float)
            ru = np.asarray([inf if v is None else float(v) for v in problem.row_ub], dtype=float)
            cons.append(LinearConstraint(A, rl, ru))
        return milp(c=c, integrality=np.asarray(problem.integrality, dtype=np.int8), bounds=Bounds(lb, ub),
                    constraints=cons, options={"time_limit": self.time_limit, "mip_rel_gap": 0.0,
                                               "disp": False, "presolve": True})

    @staticmethod
    def _highs_code(res) -> Optional[int]:
        m = _HIGHS_RE.search(str(getattr(res, "message", "")))
        return int(m.group(1)) if m else None

    def _snap(self, problem: Problem, x) -> List[float]:
        out = []
        for xj, integer in zip(x, problem.integrality):
            xj = float(xj)
            if integer and abs(xj - round(xj)) <= self.tau_int:
                xj = float(round(xj))
            out.append(0.0 if xj == 0 else xj)  # normalise -0.0
        return out

    def check_point(self, problem: Problem, x: Sequence[float]) -> Tuple[bool, float, float]:
        res = _scaled_residual(problem, x)
        intv = max((abs(xj - round(xj)) for xj, i in zip(x, problem.integrality) if i), default=0.0)
        return (res <= self.tau_feas and intv <= self.tau_int), res, intv

    def _find_ray(self, problem: Problem, c: Sequence[float]) -> Optional[List[float]]:
        """Improving recession direction of the LP relaxation: min c·d over the homogenised cone, |d|<=1."""
        n = problem.n
        rows, rl, ru = [], [], []
        for a, l, u in zip(problem.A, problem.row_lb, problem.row_ub):
            if l is None and u is None:
                continue
            rows.append(tuple(float(v) for v in a))
            rl.append(0.0 if l is not None else None)
            ru.append(0.0 if u is not None else None)
        lb = tuple(0.0 if problem.lb[j] is not None else -1.0 for j in range(n))
        ub = tuple(0.0 if problem.ub[j] is not None else 1.0 for j in range(n))
        cone = Problem(tuple(float(v) for v in c), tuple(rows), tuple(rl), tuple(ru), lb, ub, tuple(0 for _ in range(n)))
        try:
            res = self._run(cone)
        except Exception:
            return None
        if self._highs_code(res) != H_OPTIMAL or res.x is None:
            return None
        scale = max(1.0, max((abs(float(v)) for v in c), default=0.0))
        if float(np.dot(c, res.x)) < -self.ray_tol * scale:
            d = [float(v) for v in res.x]
            # verify homogeneous feasibility
            for a, l, u in zip(cone.A, cone.row_lb, cone.row_ub):
                ad = float(np.dot(a, d))
                if (u is not None and ad > 1e-9) or (l is not None and ad < -1e-9):
                    return None
            return d
        return None

    # -- public -----------------------------------------------------------------------------
    def minimize(self, problem: Problem) -> Outcome:
        try:
            res = self._run(problem)
        except Exception as e:  # noqa: BLE001
            return Outcome(UNRESOLVED, self.mode, reason="SOLVER_ERROR", detail={"exception": repr(e)})
        code = self._highs_code(res)
        detail = {"highs_status": code, "scipy_status": int(res.status), "message": str(res.message)}
        if code == H_OPTIMAL and res.x is not None:
            x = self._snap(problem, res.x)
            ok, resid, intv = self.check_point(problem, x)
            if not ok:
                return Outcome(UNRESOLVED, self.mode, reason="SOLUTION_CHECK_FAILED",
                               detail=detail | {"residual": resid, "integrality_violation": intv})
            val = float(np.dot([float(v) for v in problem.c], x))
            return Outcome(OPTIMAL, self.mode, value=val, x=x, detail=detail)
        if code in (H_TIME, H_ITER):
            return Outcome(UNRESOLVED, self.mode, reason="TIMEOUT", detail=detail)
        if code in (H_INFEASIBLE, H_UNB_OR_INF, H_UNBOUNDED):
            return self._resolve(problem, code, detail)
        return Outcome(UNRESOLVED, self.mode, reason="SOLVER_ERROR", detail=detail)

    def _resolve(self, problem: Problem, code: int, detail: Dict[str, Any]) -> Outcome:
        """Resolve infeasible / unbounded / ambiguous by a c=0 feasibility solve + recession-ray LP."""
        feas_p = problem.with_objective(tuple(0.0 for _ in problem.c))
        try:
            fres = self._run(feas_p)
        except Exception as e:  # noqa: BLE001
            return Outcome(UNRESOLVED, self.mode, reason="SOLVER_ERROR", detail=detail | {"feas_exception": repr(e)})
        fcode = self._highs_code(fres)
        detail = detail | {"feasibility_highs_status": fcode, "resolution": "c=0 feasibility solve + ray LP"}
        if fcode == H_INFEASIBLE:
            if code == H_UNBOUNDED:
                return Outcome(UNRESOLVED, self.mode, reason="STATUS_UNRESOLVED",
                               detail=detail | {"why": "claimed unbounded but feasibility solve infeasible"})
            return Outcome(INFEASIBLE, self.mode, detail=detail)
        if fcode == H_OPTIMAL and fres.x is not None:
            p = self._snap(problem, fres.x)
            ok, _, _ = self.check_point(problem, p)
            if not ok:
                return Outcome(UNRESOLVED, self.mode, reason="SOLUTION_CHECK_FAILED", detail=detail)
            ray = self._find_ray(problem, problem.c)
            if ray is not None:
                return Outcome(UNBOUNDED, self.mode, x=p, ray=ray,
                               detail=detail | {"ray_note": "LP-relaxation recession direction (numeric evidence)"})
            return Outcome(UNRESOLVED, self.mode, reason="STATUS_UNRESOLVED",
                           detail=detail | {"why": "feasible but no improving ray found"})
        if fcode in (H_TIME, H_ITER):
            return Outcome(UNRESOLVED, self.mode, reason="TIMEOUT", detail=detail)
        return Outcome(UNRESOLVED, self.mode, reason="STATUS_UNRESOLVED", detail=detail)


# =========================================================================================
# Exact (rational) backend — small tractable models only
# =========================================================================================

def _rank(rows: List[List[Fraction]], n: int) -> int:
    M = [list(r) for r in rows]
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(len(M)):
            if i != r and M[i][col] != 0:
                f = M[i][col] / M[r][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        r += 1
        if r == len(M):
            break
    return r


def _solve_square(M: List[List[Fraction]], b: List[Fraction]) -> Optional[List[Fraction]]:
    n = len(M)
    A = [list(M[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((i for i in range(col, n) if A[i][col] != 0), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [v / pv for v in A[col]]
        for i in range(n):
            if i != col and A[i][col] != 0:
                f = A[i][col]
                A[i] = [a - f * c for a, c in zip(A[i], A[col])]
    return [A[i][n] for i in range(n)]


def _nullspace_1d(M: List[List[Fraction]], n: int) -> Optional[List[Fraction]]:
    """Basis vector of the null space of an (n-1) x n matrix of rank n-1 (None otherwise)."""
    if n == 1:
        return [Fraction(1)] if not M else None
    A = [list(r) for r in M]
    pivots = []
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, len(A)) if A[i][col] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][col]
        A[r] = [v / pv for v in A[r]]
        for i in range(len(A)):
            if i != r and A[i][col] != 0:
                f = A[i][col]
                A[i] = [a - f * c for a, c in zip(A[i], A[r])]
        pivots.append(col)
        r += 1
    if r != n - 1:
        return None
    free = [c for c in range(n) if c not in pivots]
    if len(free) != 1:
        return None
    fcol = free[0]
    d = [Fraction(0)] * n
    d[fcol] = Fraction(1)
    for i, pc in enumerate(pivots):
        d[pc] = -A[i][fcol]
    return d


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class ExactBackend:
    mode = "EXACT"

    def __init__(self, numeric_hint: Optional[NumericBackend] = None, max_combinations: int = 50_000,
                 max_points: int = 200_000):
        self.hint = numeric_hint
        self.max_combinations = max_combinations
        self.max_points = max_points

    # -- LP by vertex / extreme-ray enumeration (pointed polyhedra) --------------------------
    def _lp(self, p: Problem) -> Outcome:
        n = p.n
        G = [(list(q), h) for q, h in p.one_sided()]
        m = len(G)
        if _rank([q for q, _ in G], n) < n:
            raise ExactUnsupported("non-pointed polyhedron (lineality space); vertex enumeration not valid")
        if math.comb(m, n) > self.max_combinations or (n > 1 and math.comb(m, n - 1) > self.max_combinations):
            raise ExactUnsupported(f"too many vertex candidates: C({m},{n})")
        verts = set()
        for S in combinations(range(m), n):
            x = _solve_square([G[i][0] for i in S], [G[i][1] for i in S])
            if x is None:
                continue
            if all(_dot(q, x) <= h for q, h in G):
                verts.add(tuple(x))
        if not verts:
            return Outcome(INFEASIBLE, self.mode, detail={"method": "vertex enumeration (pointed)"})
        rays = set()
        for S in combinations(range(m), n - 1):
            d = _nullspace_1d([G[i][0] for i in S], n)
            if d is None:
                continue
            for sgn in (1, -1):
                dd = [sgn * v for v in d]
                if all(_dot(q, dd) <= 0 for q, _ in G):
                    mx = max(abs(v) for v in dd)
                    rays.add(tuple(v / mx for v in dd))
        c = list(p.c)
        vs = sorted(verts)
        for r in sorted(rays):
            if _dot(c, r) < 0:
                return Outcome(UNBOUNDED, self.mode, x=list(vs[0]), ray=list(r),
                               detail={"method": "extreme ray", "n_vertices": len(vs), "n_rays": len(rays)})
        best = min(_dot(c, v) for v in vs)
        arg = [list(v) for v in vs if _dot(c, v) == best]
        return Outcome(OPTIMAL, self.mode, value=best, x=arg[0],
                       detail={"method": "vertex enumeration", "optimal_vertices": arg,
                               "optimal_rays": [list(r) for r in sorted(rays) if _dot(c, r) == 0]})

    # -- pure-integer by bounded enumeration -------------------------------------------------
    def _box(self, p: Problem) -> Optional[List[Tuple[int, int]]]:
        n = p.n
        box = []
        rp = p.relaxed()
        for j in range(n):
            e = [Fraction(0)] * n
            e[j] = Fraction(1)
            lo = self._lp(rp.with_objective(e))
            hi = self._lp(rp.with_objective([-v for v in e]))
            if lo.status == INFEASIBLE:
                return []
            if lo.status != OPTIMAL or hi.status != OPTIMAL:
                return None
            box.append((math.ceil(lo.value), math.floor(-hi.value)))
        return box

    def integer_points(self, problem: Problem) -> List[List[int]]:
        """All integer-feasible points of a bounded pure-integer problem (ExactUnsupported otherwise)."""
        p = problem.exact()
        if not all(p.integrality):
            raise ExactUnsupported("integer_points requires a pure-integer problem")
        box = self._box(p)
        if box is None:
            raise ExactUnsupported("integer feasible region not bounded (box from exact LP relaxation)")
        return self._enumerate(p, box)

    def _enumerate(self, p: Problem, box) -> List[List[int]]:
        if not box or any(lo > hi for lo, hi in box):
            return []
        size = 1
        for lo, hi in box:
            size *= (hi - lo + 1)
        if size > self.max_points:
            raise ExactUnsupported(f"integer box too large ({size} points)")
        G = p.one_sided()
        pts = []
        for pt in product(*[range(lo, hi + 1) for lo, hi in box]):
            if all(_dot(q, pt) <= h for q, h in G):
                pts.append(list(pt))
        return pts

    def _ilp(self, p: Problem) -> Outcome:
        relax = self._lp(p.relaxed())
        if relax.status == INFEASIBLE:
            return Outcome(INFEASIBLE, self.mode, detail={"method": "LP relaxation infeasible (exact)"})
        box = self._box(p)
        work = p
        if box is None:
            if relax.status == UNBOUNDED:
                raise ExactUnsupported("integer problem with unbounded LP relaxation")
            if self.hint is None:
                raise ExactUnsupported("unbounded integer box and no numeric incumbent hint")
            h = self.hint.minimize(Problem(tuple(float(v) for v in p.c), tuple(tuple(float(v) for v in r) for r in p.A),
                                           tuple(None if v is None else float(v) for v in p.row_lb),
                                           tuple(None if v is None else float(v) for v in p.row_ub),
                                           tuple(None if v is None else float(v) for v in p.lb),
                                           tuple(None if v is None else float(v) for v in p.ub), p.integrality))
            if h.status != OPTIMAL:
                raise ExactUnsupported("no numeric incumbent for bounding")
            inc = [Fraction(round(v)) for v in h.x]
            if not all(_dot(q, inc) <= hh for q, hh in p.one_sided()):
                raise ExactUnsupported("numeric incumbent not exactly feasible")
            U = _dot(p.c, inc)
            work = p.add_rows([(p.c, None, U)])
            box = self._box(work)
            if box is None:
                raise ExactUnsupported("integer box unbounded even with incumbent cut")
        pts = self._enumerate(work, box)
        if not pts:
            return Outcome(INFEASIBLE, self.mode, detail={"method": "bounded enumeration"})
        best = min(_dot(p.c, x) for x in pts)
        arg = sorted([x for x in pts if _dot(p.c, x) == best])
        return Outcome(OPTIMAL, self.mode, value=best, x=[Fraction(v) for v in arg[0]],
                       detail={"method": "bounded enumeration", "optimal_points": arg, "n_points": len(pts)})

    def minimize(self, problem: Problem) -> Outcome:
        p = problem.exact()
        if not any(p.integrality):
            return self._lp(p)
        if all(p.integrality):
            return self._ilp(p)
        raise ExactUnsupported("mixed-integer problems are not supported by the exact backend")
