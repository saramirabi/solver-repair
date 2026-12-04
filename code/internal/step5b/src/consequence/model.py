"""Linear model containers for the Step 5B consequence evaluator.

`LinearModel` mirrors the Step 4 converter arrays (`ConversionResult`): objective c and sense,
rows  row_lb <= A x <= row_ub, variable bounds lb <= x <= ub, integrality vector.
`None` means an absent (infinite) bound. Numbers may be floats or Fractions.

`Problem` is the internal "always minimise" form handed to solver backends.
Nothing here depends on the number of variables, the IR constraint type, or x >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, List, Optional, Sequence, Tuple

Number = Any  # float | int | Fraction


def to_fraction(v: Number) -> Fraction:
    """Exact conversion; floats go through repr() so IR decimals such as 4.0000005 stay exact."""
    if isinstance(v, Fraction):
        return v
    if isinstance(v, bool):
        raise TypeError("bool is not a number here")
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite value {v!r} cannot be made exact")
        return Fraction(repr(v))
    return Fraction(str(v))


def _opt(v: Optional[Number], conv) -> Optional[Number]:
    return None if v is None else conv(v)


@dataclass(frozen=True)
class OneSided:
    """One-sided inequality q·x <= h with protocol scaling s (§4)."""
    q: Tuple[Number, ...]
    h: Number
    s: Number
    origin: str  # e.g. "row3:ub", "bound1:lb"

    def key(self) -> Tuple[Tuple[Number, ...], Number]:
        return (tuple(self.q), self.h)


@dataclass(frozen=True)
class Problem:
    """minimise c·x  s.t.  row_lb <= A x <= row_ub,  lb <= x <= ub,  x_j integer if integrality[j]."""
    c: Tuple[Number, ...]
    A: Tuple[Tuple[Number, ...], ...]
    row_lb: Tuple[Optional[Number], ...]
    row_ub: Tuple[Optional[Number], ...]
    lb: Tuple[Optional[Number], ...]
    ub: Tuple[Optional[Number], ...]
    integrality: Tuple[int, ...]

    @property
    def n(self) -> int:
        return len(self.c)

    def with_objective(self, c: Sequence[Number]) -> "Problem":
        if len(c) != self.n:
            raise ValueError("objective length mismatch")
        return Problem(tuple(c), self.A, self.row_lb, self.row_ub, self.lb, self.ub, self.integrality)

    def add_rows(self, rows: Sequence[Tuple[Sequence[Number], Optional[Number], Optional[Number]]]) -> "Problem":
        A = list(self.A)
        lo = list(self.row_lb)
        hi = list(self.row_ub)
        for a, l, u in rows:
            if len(a) != self.n:
                raise ValueError("row length mismatch")
            A.append(tuple(a))
            lo.append(l)
            hi.append(u)
        return Problem(self.c, tuple(A), tuple(lo), tuple(hi), self.lb, self.ub, self.integrality)

    def relaxed(self) -> "Problem":
        return Problem(self.c, self.A, self.row_lb, self.row_ub, self.lb, self.ub, tuple(0 for _ in self.c))

    def exact(self) -> "Problem":
        f = to_fraction
        return Problem(
            tuple(f(v) for v in self.c),
            tuple(tuple(f(v) for v in r) for r in self.A),
            tuple(_opt(v, f) for v in self.row_lb),
            tuple(_opt(v, f) for v in self.row_ub),
            tuple(_opt(v, f) for v in self.lb),
            tuple(_opt(v, f) for v in self.ub),
            self.integrality,
        )

    def one_sided(self) -> List[Tuple[Tuple[Number, ...], Number]]:
        """All constraints (rows + bounds) as q·x <= h."""
        out = []
        n = self.n
        for a, l, u in zip(self.A, self.row_lb, self.row_ub):
            if u is not None:
                out.append((tuple(a), u))
            if l is not None:
                out.append((tuple(-v for v in a), -l))
        for j in range(n):
            e = [0] * n
            if self.ub[j] is not None:
                e[j] = 1
                out.append((tuple(e), self.ub[j]))
            if self.lb[j] is not None:
                e = [0] * n
                e[j] = -1
                out.append((tuple(e), -self.lb[j]))
        return out


@dataclass(frozen=True)
class LinearModel:
    """An optimisation model in Step 4 converter array form (native sense)."""
    c: Tuple[Number, ...]
    sense: str  # "minimize" | "maximize"
    A: Tuple[Tuple[Number, ...], ...]
    row_lb: Tuple[Optional[Number], ...]
    row_ub: Tuple[Optional[Number], ...]
    lb: Tuple[Optional[Number], ...]
    ub: Tuple[Optional[Number], ...]
    integrality: Tuple[int, ...]
    var_names: Optional[Tuple[str, ...]] = None

    def __post_init__(self):
        n = len(self.c)
        if self.sense not in ("minimize", "maximize"):
            raise ValueError(f"sense must be minimize|maximize, got {self.sense!r}")
        if len(self.lb) != n or len(self.ub) != n or len(self.integrality) != n:
            raise ValueError("bounds/integrality length must equal len(c)")
        if not (len(self.A) == len(self.row_lb) == len(self.row_ub)):
            raise ValueError("A, row_lb, row_ub length mismatch")
        for r in self.A:
            if len(r) != n:
                raise ValueError("row length must equal len(c)")
        if any(v not in (0, 1) for v in self.integrality):
            raise ValueError("integrality entries must be 0 or 1")
        if self.var_names is not None and len(self.var_names) != n:
            raise ValueError("var_names length mismatch")

    # -- construction -------------------------------------------------------------------
    @classmethod
    def from_conversion(cls, r: Any) -> "LinearModel":
        """Build from a Step 4 `ConversionResult` (status must be 'ok'). Arrays are copied, not changed."""
        if getattr(r, "status", None) != "ok":
            raise ValueError(f"conversion status {getattr(r, 'status', None)!r} is not 'ok'")
        return cls(
            c=tuple(r.c), sense=r.sense, A=tuple(tuple(row) for row in (r.A or [])),
            row_lb=tuple(r.cons_lb or []), row_ub=tuple(r.cons_ub or []),
            lb=tuple(r.bounds_lb), ub=tuple(r.bounds_ub), integrality=tuple(int(v) for v in r.integrality),
            var_names=tuple(r.var_names) if r.var_names else None,
        )

    @classmethod
    def build(cls, c: Sequence[Number], sense: str, rows: Sequence[Tuple[Sequence[Number], str, Number]],
              lb: Optional[Sequence[Optional[Number]]] = None, ub: Optional[Sequence[Optional[Number]]] = None,
              integer: Optional[Sequence[int]] = None, var_names: Optional[Sequence[str]] = None) -> "LinearModel":
        """Convenience constructor: rows as (coefficients, op, rhs) with op in <=, >=, ==. Default lb = 0."""
        n = len(c)
        A, lo, hi = [], [], []
        for a, op, b in rows:
            A.append(tuple(a))
            if op == "<=":
                lo.append(None); hi.append(b)
            elif op == ">=":
                lo.append(b); hi.append(None)
            elif op in ("==", "="):
                lo.append(b); hi.append(b)
            else:
                raise ValueError(f"bad operator {op!r}")
        return cls(tuple(c), sense, tuple(A), tuple(lo), tuple(hi),
                   tuple(lb) if lb is not None else tuple(0 for _ in range(n)),
                   tuple(ub) if ub is not None else tuple(None for _ in range(n)),
                   tuple(integer) if integer is not None else tuple(0 for _ in range(n)),
                   tuple(var_names) if var_names is not None else None)

    # -- views ----------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.c)

    @property
    def sigma(self) -> int:
        return 1 if self.sense == "minimize" else -1

    def canonical_c(self) -> Tuple[Number, ...]:
        """g(x) = sigma c·x, always minimised."""
        return tuple(self.sigma * v for v in self.c)

    def feasible_problem(self, objective: Optional[Sequence[Number]] = None) -> Problem:
        obj = tuple(objective) if objective is not None else tuple(0 for _ in self.c)
        return Problem(obj, self.A, self.row_lb, self.row_ub, self.lb, self.ub, self.integrality)

    def canonical_problem(self) -> Problem:
        return self.feasible_problem(self.canonical_c())

    def exact(self) -> "LinearModel":
        f = to_fraction
        return LinearModel(
            tuple(f(v) for v in self.c), self.sense, tuple(tuple(f(v) for v in r) for r in self.A),
            tuple(_opt(v, f) for v in self.row_lb), tuple(_opt(v, f) for v in self.row_ub),
            tuple(_opt(v, f) for v in self.lb), tuple(_opt(v, f) for v in self.ub),
            self.integrality, self.var_names,
        )

    def one_sided(self) -> List[OneSided]:
        """All gold constraints (rows and bounds) as scaled one-sided inequalities (§4)."""
        out: List[OneSided] = []
        n = self.n
        for i, (a, l, u) in enumerate(zip(self.A, self.row_lb, self.row_ub)):
            amax = max((abs(v) for v in a), default=0)
            if u is not None:
                out.append(OneSided(tuple(a), u, max(1, abs(u), amax), f"row{i}:ub"))
            if l is not None:
                out.append(OneSided(tuple(-v for v in a), -l, max(1, abs(l), amax), f"row{i}:lb"))
        for j in range(n):
            if self.ub[j] is not None:
                e = [0] * n; e[j] = 1
                out.append(OneSided(tuple(e), self.ub[j], max(1, abs(self.ub[j])), f"bound{j}:ub"))
            if self.lb[j] is not None:
                e = [0] * n; e[j] = -1
                out.append(OneSided(tuple(e), -self.lb[j], max(1, abs(self.lb[j])), f"bound{j}:lb"))
        return out

    def objective_value(self, x: Sequence[Number]) -> Number:
        """Native objective f(x) = c·x."""
        return sum(ci * xi for ci, xi in zip(self.c, x))
