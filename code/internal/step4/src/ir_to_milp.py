#!/usr/bin/env python3
"""Deterministic NL4OPT generation IR → scipy.optimize.milp / HiGHS converter.

Gold IR: /tmp/ijcai-step3/nl4opt-competition/generation_data/{train,dev,test}.jsonl
Policy freezes (Step 4 researcher sign-off, assumed from continue-to-step-4):
  - Gold IR as above
  - Integrality default: INTEGER unless statement is clearly continuous money-allocation
  - Do NOT invent formulations; fail incomplete IR explicitly
  - No repair architecture / no LLM APIs
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Symbolic / numeric parsing (documented lexicon — inferred from corpus)
# ---------------------------------------------------------------------------

# Multipliers / fractions / word numbers appearing in coeffs, limits, xby.param.
# INFERRED lexicon from train/dev/test generation IR tokens (documented in Step 4 report).
SYMBOLIC_NUMBER = {
    "half": 0.5,
    "a half": 0.5,
    "one half": 0.5,
    "third": 1.0 / 3.0,
    "a third": 1.0 / 3.0,
    "one third": 1.0 / 3.0,
    "twice": 2.0,
    "thrice": 3.0,
    # cardinals (incl. Title-case corpus variants)
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "forty": 40.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "seventy": 70.0,
    "eighty": 80.0,
    "ninety": 90.0,
    "hundred": 100.0,
    "thousand": 1000.0,
    # multi-word cardinals observed in corpus
    "one hundred": 100.0,
    "one hundred thousand": 100_000.0,
    # "N times" multipliers
    "two times": 2.0,
    "2 times": 2.0,
    "three times": 3.0,
    "3 times": 3.0,
    "four times": 4.0,
    "4 times": 4.0,
    "five times": 5.0,
    "5 times": 5.0,
    "ten times": 10.0,
    "1.5 times": 1.5,
}

# Trailing unit noise occasionally glued onto numeric limits (INFERRED strip).
_UNIT_SUFFIX_RE = re.compile(
    r"^(?P<num>-?\d[\d,]*(?:\.\d+)?)\s*(?:minutes?|hours?|days?|weeks?|dollars?|usd)?$",
    re.I,
)
# Currency OCR/noise: "2$." / "1.8$."
_CURRENCY_NOISE_RE = re.compile(r"^(?P<num>-?\d[\d,]*(?:\.\d+)?)\$\.?$")
# "35 percent" / "thirty percent" / "fifteen percent"
_PERCENT_WORD_RE = re.compile(r"^(?P<body>.+?)\s*percents?$", re.I)

MIN_DIRS = {
    "minimize",
    "minimum",
    "minimal",
    "minimizing",
    "minimizes",
    "lowest",
    "decrease",
    "reduce",
}
MAX_DIRS = {
    "maximize",
    "maximum",
    "maximal",
    "maximizing",
    "maximized",
    "maximizes",
    "highest",
    "most",
    "increase",
}


def _lookup_symbolic(token: str) -> Optional[float]:
    key = token.strip().lower()
    if key in SYMBOLIC_NUMBER:
        return float(SYMBOLIC_NUMBER[key])
    return None


def parse_number(raw: Any, *, context: str = "generic") -> float:
    """Parse IR numeric / symbolic tokens.

    context:
      - 'ratio_limit': bare integers like 25 mean 25% (→ 0.25); % / 'percent' → fraction
      - 'generic' / 'coeff' / 'limit' / 'xby_param': ordinary scalars / multipliers

    Documented inferences (not gold): currency-noise strip (`2$.`→2), unit strip
    (`8000 minutes`→8000), word-number / percent lexicon from corpus tokens.
    """
    if raw is None:
        raise ValueError("missing numeric token")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if context == "ratio_limit" and val > 1.0:
            return val / 100.0
        return val

    s = str(raw).strip()
    if not s:
        raise ValueError("empty numeric token")

    # Exact symbolic / word-number match
    sym = _lookup_symbolic(s)
    if sym is not None:
        val = sym
        if context == "ratio_limit" and val > 1.0:
            return val / 100.0
        return val

    # "35%" / "30 %"
    if s.endswith("%"):
        return parse_number(s[:-1].strip(), context="generic") / 100.0

    # "35 percent" / "thirty percent" / "fifteen percent"
    m_pct = _PERCENT_WORD_RE.match(s)
    if m_pct:
        return parse_number(m_pct.group("body"), context="generic") / 100.0

    # Currency OCR noise: "2$." → 2
    m_cur = _CURRENCY_NOISE_RE.match(s)
    if m_cur:
        return parse_number(m_cur.group("num"), context=context)

    # Unit suffix: "8000 minutes" → 8000
    m_unit = _UNIT_SUFFIX_RE.match(s)
    if m_unit and m_unit.group(0) != m_unit.group("num"):
        return parse_number(m_unit.group("num"), context=context)

    # commas in thousands: "30,000"
    s_num = s.replace(",", "")
    try:
        val = float(s_num)
    except ValueError as e:
        raise ValueError(f"unparseable number {raw!r}") from e

    if context == "ratio_limit" and val > 1.0:
        # Corpus encodes both "25" and "25%" for percentages of total.
        return val / 100.0
    return val


def normalize_obj_direction(direction: Optional[str]) -> str:
    if direction is None:
        raise ValueError("missing objective direction")
    d = direction.strip().lower()
    if d in MIN_DIRS:
        return "minimize"
    if d in MAX_DIRS:
        return "maximize"
    raise ValueError(f"unknown objective direction {direction!r}")


# ---------------------------------------------------------------------------
# Continuous money-allocation heuristic (INFERRED; default is integer)
# ---------------------------------------------------------------------------

_MONEY_ALLOC_RE = re.compile(
    r"("
    r"\binvest(?:s|ed|ment|ing)?\b|"
    r"dollars?\s+invested|"
    r"amount\s+of\s+money|"
    r"money\s+invested|"
    r"\$[\d,]+\s+to\s+invest|"
    r"available\s+to\s+invest|"
    r"assets\s+should\s+be\s+invested|"
    r"budget\s+of\s+up\s+to\s+\$"
    r")",
    re.I,
)
_DISCRETE_OVERRIDE_RE = re.compile(
    r"("
    r"\bnumber\s+of\b|"
    r"\bhow\s+many\b|"
    r"\bemployees?\b|"
    r"\bworkers?\b|"
    r"\bmachines?\b|"
    r"\btrips?\b|"
    r"\bpeople\b|"
    r"\bstaff\b|"
    r"\bcars?\b|"
    r"\btrucks?\b|"
    r"\bplanes?\b|"
    r"\bpatients?\b"
    r")",
    re.I,
)


def infer_integrality(document: str, n_vars: int) -> Tuple[np.ndarray, str, str]:
    """Return (integrality vector, mode, rationale).

    Policy freeze: integer by default; continuous ONLY for clear money-allocation.
    Missing labels are NEVER treated as continuous solely due to absence.
    """
    doc = document or ""
    if _MONEY_ALLOC_RE.search(doc) and not _DISCRETE_OVERRIDE_RE.search(doc):
        return (
            np.zeros(n_vars, dtype=np.int8),
            "continuous",
            "INFERRED continuous: money-allocation / investment wording without discrete-count override",
        )
    return (
        np.ones(n_vars, dtype=np.int8),
        "integer",
        "DEFAULT integer: no explicit integrality field; not classified as continuous money-allocation",
    )


# ---------------------------------------------------------------------------
# Variable name resolution
# ---------------------------------------------------------------------------

def build_name_index(rec: Dict[str, Any]) -> Tuple[List[str], Dict[str, int]]:
    """Canonical var order = `vars` list. Mentions resolve via order_mapping / maps."""
    vars_list: List[str] = list(rec.get("vars") or [])
    if not vars_list:
        raise ValueError("empty vars")

    name_to_idx: Dict[str, int] = {v: i for i, v in enumerate(vars_list)}

    order_mapping = rec.get("order_mapping") or {}
    for name, idx in order_mapping.items():
        idx = int(idx)
        if idx < 0 or idx >= len(vars_list):
            raise ValueError(f"order_mapping index out of range: {name!r}->{idx}")
        name_to_idx[name] = idx

    for mention, first in (rec.get("var_mention_to_first_var") or {}).items():
        if first in name_to_idx:
            name_to_idx[mention] = name_to_idx[first]
        elif first in vars_list:
            name_to_idx[mention] = vars_list.index(first)

    # Case-insensitive fallback for unresolved mentions later
    lower_map = {k.lower(): v for k, v in name_to_idx.items()}
    return vars_list, name_to_idx | {f"__lower__{k}": v for k, v in lower_map.items()}


def resolve_var(name: str, name_to_idx: Dict[str, int], vars_list: Sequence[str]) -> int:
    if name in name_to_idx:
        return name_to_idx[name]
    key = f"__lower__{name.lower()}"
    if key in name_to_idx:
        return name_to_idx[key]
    # last-resort: match canonical var case-insensitively
    for i, v in enumerate(vars_list):
        if v.lower() == name.lower():
            return i
    raise KeyError(f"unresolved variable mention {name!r}; known={vars_list}")


# ---------------------------------------------------------------------------
# Conversion result
# ---------------------------------------------------------------------------

@dataclass
class ConversionResult:
    split: str
    line: int
    hash_id: str
    status: str  # ok | incomplete | failed
    error: Optional[str] = None
    n_vars: int = 0
    var_names: List[str] = field(default_factory=list)
    sense: Optional[str] = None  # minimize | maximize
    integrality_mode: Optional[str] = None
    integrality_rationale: Optional[str] = None
    n_constraints: int = 0
    n_bound_constraints: int = 0
    obj_type: Optional[str] = None
    const_types: List[str] = field(default_factory=list)
    # milp arrays (serialized later)
    c: Optional[List[float]] = None
    integrality: Optional[List[int]] = None
    bounds_lb: Optional[List[float]] = None
    bounds_ub: Optional[List[float]] = None
    A: Optional[List[List[float]]] = None
    cons_lb: Optional[List[float]] = None
    cons_ub: Optional[List[float]] = None
    notes: List[str] = field(default_factory=list)

    def to_milp_kwargs(self) -> Dict[str, Any]:
        from scipy.optimize import LinearConstraint, Bounds

        if self.status != "ok":
            raise RuntimeError(f"cannot build milp from status={self.status}")
        c = np.asarray(self.c, dtype=float)
        # scipy milp always minimizes
        if self.sense == "maximize":
            c = -c

        def _inf_fill(vals: Sequence[Optional[float]], sign: str) -> np.ndarray:
            out = []
            for v in vals:
                if v is None:
                    out.append(np.inf if sign == "+" else -np.inf)
                else:
                    out.append(float(v))
            return np.asarray(out, dtype=float)

        bounds = Bounds(
            _inf_fill(self.bounds_lb, "-"),
            _inf_fill(self.bounds_ub, "+"),
        )
        constraints = []
        if self.A:
            constraints.append(
                LinearConstraint(
                    np.asarray(self.A, dtype=float),
                    _inf_fill(self.cons_lb, "-"),
                    _inf_fill(self.cons_ub, "+"),
                )
            )
        return {
            "c": c,
            "integrality": np.asarray(self.integrality, dtype=np.int8),
            "bounds": bounds,
            "constraints": constraints,
        }


# ---------------------------------------------------------------------------
# Core converter
# ---------------------------------------------------------------------------

def convert_record(
    rec: Dict[str, Any],
    *,
    split: str,
    line: int,
    hash_id: str,
    domain_overrides: Optional[Mapping[Any, Any]] = None,
) -> ConversionResult:
    """Convert one gold-IR record.

    Step 5A Task 6: optional `domain_overrides` (from domain_overrides.load_overrides),
    keyed by (split, hash_id). With None/empty the result is identical to Step 4.
    An override changes ONLY the integrality vector/mode/rationale/notes.
    """
    result = _convert_record_core(rec, split=split, line=line, hash_id=hash_id)
    if not domain_overrides:
        return result
    from domain_overrides import apply_override

    return apply_override(result, domain_overrides)


def _convert_record_core(
    rec: Dict[str, Any],
    *,
    split: str,
    line: int,
    hash_id: str,
) -> ConversionResult:
    notes: List[str] = []
    try:
        vars_list, name_to_idx = build_name_index(rec)
    except Exception as e:
        return ConversionResult(
            split=split,
            line=line,
            hash_id=hash_id,
            status="failed",
            error=f"var index: {e}",
        )

    n = len(vars_list)
    od = rec.get("obj_declaration")
    if not od:
        return ConversionResult(
            split=split,
            line=line,
            hash_id=hash_id,
            status="incomplete",
            error="missing obj_declaration",
            n_vars=n,
            var_names=vars_list,
        )

    consts = rec.get("const_declarations")
    if consts is None:
        consts = []
    if len(consts) == 0:
        return ConversionResult(
            split=split,
            line=line,
            hash_id=hash_id,
            status="incomplete",
            error="empty const_declarations",
            n_vars=n,
            var_names=vars_list,
            obj_type=od.get("type"),
            notes=["no constraints in gold IR — refusing to invent"],
        )

    # Objective coefficients (native sense; milp negation applied at solve time)
    c = np.zeros(n, dtype=float)
    obj_type = od.get("type")
    try:
        sense = normalize_obj_direction(od.get("direction"))
    except Exception as e:
        return ConversionResult(
            split=split,
            line=line,
            hash_id=hash_id,
            status="failed",
            error=str(e),
            n_vars=n,
            var_names=vars_list,
            obj_type=obj_type,
        )

    try:
        if obj_type == "objective":
            terms = od.get("terms") or {}
            if not terms:
                return ConversionResult(
                    split=split,
                    line=line,
                    hash_id=hash_id,
                    status="incomplete",
                    error="objective with empty terms",
                    n_vars=n,
                    var_names=vars_list,
                    obj_type=obj_type,
                    sense=sense,
                )
            for name, coef in terms.items():
                idx = resolve_var(name, name_to_idx, vars_list)
                c[idx] += parse_number(coef, context="coeff")
        elif obj_type == "objvar":
            # INFERRED: unit coefficients on listed vars (or all decision vars)
            obj_vars = od.get("vars") or vars_list
            notes.append(
                "INFERRED objvar→unit coefficients on listed vars (deterministic expansion)"
            )
            for name in obj_vars:
                idx = resolve_var(name, name_to_idx, vars_list)
                c[idx] += 1.0
        else:
            return ConversionResult(
                split=split,
                line=line,
                hash_id=hash_id,
                status="failed",
                error=f"unknown obj type {obj_type!r}",
                n_vars=n,
                var_names=vars_list,
            )
    except Exception as e:
        return ConversionResult(
            split=split,
            line=line,
            hash_id=hash_id,
            status="failed",
            error=f"objective: {e}",
            n_vars=n,
            var_names=vars_list,
            obj_type=obj_type,
            sense=sense,
        )

    # Bounds: default non-negativity (INFERRED)
    lb = np.zeros(n, dtype=float)
    ub = np.full(n, np.inf, dtype=float)
    notes.append("INFERRED default bounds: x_i >= 0 (non-negativity)")

    A_rows: List[np.ndarray] = []
    cons_lb: List[float] = []
    cons_ub: List[float] = []
    const_types: List[str] = []
    n_bound_as_constraint = 0

    def add_ineq(row: np.ndarray, operator: str, rhs: float) -> None:
        if operator == "LESS_OR_EQUAL":
            A_rows.append(row)
            cons_lb.append(-np.inf)
            cons_ub.append(rhs)
        elif operator == "GREATER_OR_EQUAL":
            A_rows.append(row)
            cons_lb.append(rhs)
            cons_ub.append(np.inf)
        elif operator == "EQUAL":
            A_rows.append(row)
            cons_lb.append(rhs)
            cons_ub.append(rhs)
        else:
            raise ValueError(f"unknown operator {operator!r}")

    try:
        for ci, const in enumerate(consts):
            ctype = const.get("type")
            const_types.append(str(ctype))
            op = const.get("operator")
            if op not in ("LESS_OR_EQUAL", "GREATER_OR_EQUAL", "EQUAL"):
                raise ValueError(f"constraint#{ci} bad operator {op!r}")

            if ctype == "linear":
                terms = const.get("terms") or {}
                if not terms:
                    return ConversionResult(
                        split=split,
                        line=line,
                        hash_id=hash_id,
                        status="incomplete",
                        error=f"linear constraint#{ci} empty terms",
                        n_vars=n,
                        var_names=vars_list,
                        obj_type=obj_type,
                        sense=sense,
                        const_types=const_types,
                        notes=notes,
                    )
                row = np.zeros(n, dtype=float)
                for name, coef in terms.items():
                    idx = resolve_var(name, name_to_idx, vars_list)
                    row[idx] += parse_number(coef, context="coeff")
                rhs = parse_number(const.get("limit"), context="limit")
                add_ineq(row, op, rhs)

            elif ctype == "sum":
                # Expand to all decision vars (deterministic)
                notes.append("EXPAND sum→coefficients 1 on all vars")
                row = np.ones(n, dtype=float)
                rhs = parse_number(const.get("limit"), context="limit")
                add_ineq(row, op, rhs)

            elif ctype in ("lowerbound", "upperbound"):
                vname = const.get("var")
                idx = resolve_var(vname, name_to_idx, vars_list)
                lim = parse_number(const.get("limit"), context="limit")
                # Prefer Bounds when it matches the natural sense; also emit
                # constraint rows for transparency / double enforcement.
                if ctype == "lowerbound" or op == "GREATER_OR_EQUAL":
                    lb[idx] = max(lb[idx], lim)
                if ctype == "upperbound" or op == "LESS_OR_EQUAL":
                    ub[idx] = min(ub[idx], lim)
                # Also as constraint row (redundant with Bounds but explicit)
                row = np.zeros(n, dtype=float)
                row[idx] = 1.0
                add_ineq(row, op, lim)
                n_bound_as_constraint += 1

            elif ctype == "xy":
                xi = resolve_var(const["x_var"], name_to_idx, vars_list)
                yi = resolve_var(const["y_var"], name_to_idx, vars_list)
                row = np.zeros(n, dtype=float)
                # x ? y  →  x - y ? 0
                row[xi] = 1.0
                row[yi] = -1.0
                add_ineq(row, op, 0.0)

            elif ctype == "xby":
                xi = resolve_var(const["x_var"], name_to_idx, vars_list)
                yi = resolve_var(const["y_var"], name_to_idx, vars_list)
                p = parse_number(const.get("param"), context="xby_param")
                # x ? p*y  →  x - p*y ? 0
                row = np.zeros(n, dtype=float)
                row[xi] = 1.0
                row[yi] = -p
                add_ineq(row, op, 0.0)

            elif ctype == "ratio":
                # x_i ? f * sum_j x_j
                vname = const.get("var")
                idx = resolve_var(vname, name_to_idx, vars_list)
                f = parse_number(const.get("limit"), context="ratio_limit")
                notes.append(
                    f"EXPAND ratio: var={vname!r} fraction={f:.6g} of total"
                )
                # x_i - f*sum x  ? 0
                row = np.full(n, -f, dtype=float)
                row[idx] += 1.0
                add_ineq(row, op, 0.0)

            else:
                raise ValueError(f"unknown constraint type {ctype!r}")

    except Exception as e:
        return ConversionResult(
            split=split,
            line=line,
            hash_id=hash_id,
            status="failed",
            error=f"constraint: {e}",
            n_vars=n,
            var_names=vars_list,
            obj_type=obj_type,
            sense=sense,
            const_types=const_types,
            notes=notes,
        )

    integ, integ_mode, integ_why = infer_integrality(rec.get("document", ""), n)
    notes.append(integ_why)

    A = [row.tolist() for row in A_rows] if A_rows else []
    return ConversionResult(
        split=split,
        line=line,
        hash_id=hash_id,
        status="ok",
        n_vars=n,
        var_names=vars_list,
        sense=sense,
        integrality_mode=integ_mode,
        integrality_rationale=integ_why,
        n_constraints=len(A_rows),
        n_bound_constraints=n_bound_as_constraint,
        obj_type=obj_type,
        const_types=const_types,
        c=c.tolist(),
        integrality=integ.astype(int).tolist(),
        bounds_lb=lb.tolist(),
        bounds_ub=[(None if math.isinf(x) else x) for x in ub.tolist()],
        A=A,
        cons_lb=[(None if (isinstance(x, float) and math.isinf(x) and x < 0) else x) for x in cons_lb],
        cons_ub=[(None if (isinstance(x, float) and math.isinf(x) and x > 0) else x) for x in cons_ub],
        notes=notes,
    )


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------

def load_split(path: Path, split: str) -> List[Tuple[int, str, Dict[str, Any]]]:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            obj = json.loads(line)
            if len(obj) != 1:
                raise ValueError(f"{split} line {i}: expected single-key map")
            h, rec = next(iter(obj.items()))
            rows.append((i, str(h), rec))
    return rows


def convert_split(
    path: Path,
    split: str,
    *,
    domain_overrides: Optional[Mapping[Any, Any]] = None,
) -> List[ConversionResult]:
    rows = load_split(path, split)
    results = [
        convert_record(rec, split=split, line=line, hash_id=h, domain_overrides=domain_overrides)
        for line, h, rec in rows
    ]
    if domain_overrides:
        from domain_overrides import assert_all_matched

        assert_all_matched(domain_overrides, split, (h for _, h, _ in rows))
    return results


def result_summary_dict(r: ConversionResult) -> Dict[str, Any]:
    d = asdict(r)
    # Drop bulky matrices from summary exports unless ok and small
    if r.status != "ok":
        for k in ("c", "integrality", "bounds_lb", "bounds_ub", "A", "cons_lb", "cons_ub"):
            d.pop(k, None)
    return d
