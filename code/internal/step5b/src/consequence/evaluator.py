"""Step 5B consequence evaluator — implementation of Protocol v1.2.

    evaluate(M*, M~, config) -> dict with three SEPARATE outputs:
        consequence_class   (§6.1, theta = 0)
        certainty_status    (§6.2)
        oracles             (§6.3: O_cons baseline, O_theta sensitivity grid, O_obs diagnostic)
    plus the quantities behind them: corrupted status, feasibility profile (V_min, V_max),
    regret range over G = X~ ∩ F* (gold objective only), optimal-value shift, value misreport,
    observed outcome of the solver-selected decision, materiality breakpoints, feasible-set
    relation certificates (§4.3) and class-restriction consistency checks (§4.5).

The corrupted optimal set X~ is never represented by one solver point. It is the feasible set
F~ intersected with {sigma~ c~·x <= v~ + eps_opt}, and every set-level quantity is an LP/MILP
over that set. No enumeration is needed in the general (NUMERIC) path, and no 2-variable logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .backends import (INFEASIBLE, OPTIMAL, UNBOUNDED, UNRESOLVED, ExactBackend, ExactUnsupported,
                       NumericBackend, Outcome)
from .model import LinearModel, OneSided, Problem, to_fraction

INF = float("inf")

# Consequence classes (§6.1)
HARMLESS = "HARMLESS"
TIE_DEPENDENT = "TIE_DEPENDENT"
CONS_SUBOPT = "CONSEQUENTIAL_SUBOPTIMAL"
CONS_MIXED = "CONSEQUENTIAL_MIXED"
CONS_INFEAS = "CONSEQUENTIAL_INFEASIBLE"
NO_DEC_INF = "NO_DECISION_INFEASIBLE"
NO_DEC_UNB = "NO_DECISION_UNBOUNDED"
UNDETERMINED_CLASS = "UNDETERMINED"

# Certainty statuses (§6.2)
EVAL_EXACT = "EVALUATED_EXACT"
EVAL_NUM_STABLE = "EVALUATED_NUMERIC_STABLE"
NUM_UNCERTAIN = "NUMERICALLY_UNCERTAIN"
NOT_EVALUABLE = "NOT_EVALUABLE"

ORACLE_DISCLAIMER = ("Evaluation baseline using the gold model M*; not deployable and not an optimal "
                     "clarification policy (Protocol v1.2 §6.3).")


# =========================================================================================
# Configuration
# =========================================================================================

@dataclass(frozen=True)
class Tolerances:
    """NUMERIC-mode tolerances (§3). EXACT mode always uses zero."""
    tau_feas: float = 1e-6      # scaled violation
    tau_int: float = 1e-6
    tau_opt_rel: float = 1e-9   # eps_opt = tau_opt_rel * max(1, |v~|)
    tau_R_rel: float = 1e-6     # eps_R   = tau_R_rel   * max(1, |v*|)
    band_factor: float = 10.0   # near threshold: eps/band <= |q| <= band*eps
    eps_scale: float = 1.0      # relative-regret floor (native objective units)

    def scaled(self, m: float) -> "Tolerances":
        return replace(self, tau_feas=self.tau_feas * m, tau_int=self.tau_int * m,
                       tau_opt_rel=self.tau_opt_rel * m, tau_R_rel=self.tau_R_rel * m)


@dataclass(frozen=True)
class EvalConfig:
    tolerances: Tolerances = Tolerances()
    time_limit: float = 10.0
    exact: str = "auto"                     # off | auto | required
    exact_max_combinations: int = 50_000
    exact_max_points: int = 200_000
    sweep: Tuple[float, ...] = (0.1, 1.0, 10.0)
    theta_R_grid: Tuple[float, ...] = (0.0, 1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)
    theta_V_grid: Tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 5e-2)
    certify: bool = True
    milp_inclusion: bool = True


@dataclass
class _Ctx:
    backend: Any
    mode: str
    eps_feas: Any
    eps_int: Any
    tau_opt_rel: Any
    tau_R_rel: Any
    band: Optional[float]
    eps_scale: Any

    @classmethod
    def numeric(cls, backend, tol: Tolerances) -> "_Ctx":
        return cls(backend, "NUMERIC", tol.tau_feas, tol.tau_int, tol.tau_opt_rel, tol.tau_R_rel,
                   tol.band_factor, tol.eps_scale)

    @classmethod
    def exact(cls, backend, tol: Tolerances) -> "_Ctx":
        z = Fraction(0)
        return cls(backend, "EXACT", z, z, z, z, None, to_fraction(tol.eps_scale))

    def in_band(self, q, eps) -> bool:
        if self.band is None or eps is None or eps <= 0 or q is None or q in (INF, -INF):
            return False
        return eps / self.band <= abs(q) <= self.band * eps


class _AuxFailure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _is_inf(v) -> bool:
    return isinstance(v, float) and math.isinf(v)


# =========================================================================================
# Small pure helpers (public where the protocol tests need them)
# =========================================================================================

def classify(corrupted_status: str, profile: Optional[str], regret_profile: Optional[str]) -> str:
    """Protocol v1.2 §6.1 consequence-class table (theta = 0)."""
    if corrupted_status == INFEASIBLE:
        return NO_DEC_INF
    if corrupted_status == UNBOUNDED:
        return NO_DEC_UNB
    if corrupted_status != OPTIMAL or profile is None:
        return UNDETERMINED_CLASS
    if profile == "ALL_INFEASIBLE":
        return CONS_INFEAS
    if profile == "ALL_FEASIBLE":
        return {"ZERO_ALL": HARMLESS, "ZERO_SOME": TIE_DEPENDENT, "POSITIVE_ALL": CONS_SUBOPT}.get(
            regret_profile, UNDETERMINED_CLASS)
    if profile == "MIXED_FEASIBILITY":
        return {"ZERO_ALL": TIE_DEPENDENT, "ZERO_SOME": TIE_DEPENDENT, "POSITIVE_ALL": CONS_MIXED}.get(
            regret_profile, UNDETERMINED_CLASS)
    return UNDETERMINED_CLASS


def _profile(vmin, vmax, eps) -> str:
    if vmax <= eps:
        return "ALL_FEASIBLE"
    if vmin > eps:
        return "ALL_INFEASIBLE"
    return "MIXED_FEASIBILITY"


def _regret_profile(rmin, rmax, eps) -> str:
    if rmax <= eps:
        return "ZERO_ALL"
    if rmin <= eps:
        return "ZERO_SOME"
    return "POSITIVE_ALL"


def _violation(rows: Sequence[OneSided], x: Sequence[Any]) -> Tuple[Any, List[str]]:
    worst = 0
    violated = []
    for r in rows:
        v = (sum(q * xi for q, xi in zip(r.q, x)) - r.h) / r.s
        if v > 0:
            violated.append(r.origin)
        if v > worst:
            worst = v
    return worst, violated


def observed_outcome(gold: LinearModel, x: Optional[Sequence[Any]], v_canon: Any, eps_feas: Any,
                     eps_R: Any) -> Dict[str, Any]:
    """Diagnostic classification of ONE decision (the solver-selected x~) under the gold model."""
    if x is None:
        return {"category": "NO_DECISION", "V": None, "R": None, "violated_rows": []}
    V, violated = _violation(gold.one_sided(), x)
    g = sum(ci * xi for ci, xi in zip(gold.canonical_c(), x))
    R = g - v_canon
    if V > eps_feas:
        cat = "gold-infeasible"
    elif R <= eps_R:
        cat = "gold-optimal"
    else:
        cat = "gold-feasible-suboptimal"
    return {"category": cat, "V": V, "R": R if V <= eps_feas else None, "violated_rows": violated}


def weakly_loss_optimal(clarify: Sequence[bool], kappa: float, harms: Sequence[float]) -> bool:
    """§6.3 / T17: is a clarify-vector expected-loss optimal for cost kappa and harms h_k?
    Optimal iff it clarifies exactly the items with h_k > kappa (ties at h_k = kappa are indifferent)."""
    return all((h >= kappa) if c else (h <= kappa) for c, h in zip(clarify, harms))


# =========================================================================================
# One evaluation in one mode
# =========================================================================================

def _sup(backend, P: Problem, f: Sequence[Any], const: Any = 0) -> Tuple[Any, Outcome]:
    """sup_{x in P} f·x + const. Returns (value | +inf, outcome). Raises _AuxFailure otherwise."""
    o = backend.minimize(P.with_objective(tuple(-v for v in f)))
    if o.status == OPTIMAL:
        return -o.value + const, o
    if o.status == UNBOUNDED:
        return INF, o
    if o.status == INFEASIBLE:
        raise _AuxFailure("AUX_PROBLEM_FAILED", "auxiliary set unexpectedly empty")
    raise _AuxFailure("AUX_PROBLEM_FAILED", f"auxiliary solve unresolved: {o.reason}")


def _inf_(backend, P: Problem, f: Sequence[Any], const: Any = 0) -> Tuple[Any, Outcome]:
    o = backend.minimize(P.with_objective(tuple(f)))
    if o.status == OPTIMAL:
        return o.value + const, o
    if o.status == UNBOUNDED:
        return -INF, o
    if o.status == INFEASIBLE:
        raise _AuxFailure("AUX_PROBLEM_FAILED", "auxiliary set unexpectedly empty")
    raise _AuxFailure("AUX_PROBLEM_FAILED", f"auxiliary solve unresolved: {o.reason}")


def _unresolved_reason(o: Outcome) -> str:
    return {"TIMEOUT": "TIMEOUT", "SOLVER_ERROR": "SOLVER_ERROR", "SOLUTION_CHECK_FAILED": "SOLVER_ERROR"}.get(
        o.reason or "", "STATUS_UNRESOLVED")


def _evaluate_mode(gold: LinearModel, corr: LinearModel, ctx: _Ctx) -> Dict[str, Any]:
    if ctx.mode == "EXACT":
        gold, corr = gold.exact(), corr.exact()
    be = ctx.backend
    out: Dict[str, Any] = {"mode": ctx.mode, "flags": []}

    # ---- gold baseline -------------------------------------------------------------------
    go = be.minimize(gold.canonical_problem())
    if go.status != OPTIMAL:
        out["not_evaluable"] = "GOLD_NOT_OPTIMAL" if go.status in (INFEASIBLE, UNBOUNDED) else _unresolved_reason(go)
        out["gold_status"] = go.status
        return out
    v = go.value                                     # canonical (min) gold optimum
    out["gold"] = {"status": OPTIMAL, "v_canonical": v, "v_native": gold.sigma * v}
    eps_R = ctx.tau_R_rel * max(1, abs(gold.sigma * v))
    scale = max(abs(gold.sigma * v), ctx.eps_scale)
    out["eps"] = {"feas": ctx.eps_feas, "int": ctx.eps_int, "R": eps_R}

    # ---- corrupted model -----------------------------------------------------------------
    co = be.minimize(corr.canonical_problem())
    out["corrupted_status"] = co.status
    out["corrupted_detail"] = co.detail
    if co.status == UNRESOLVED:
        out["not_evaluable"] = _unresolved_reason(co)
        return out
    if co.status in (INFEASIBLE, UNBOUNDED):
        out["regret"] = {"kind": "UNDEFINED", "reason": "NO_DECISION_INFEASIBLE_MODEL" if co.status == INFEASIBLE
                         else "NO_DECISION_UNBOUNDED_MODEL"}
        if co.status == UNBOUNDED:
            out["recession_direction"] = co.ray
            out["feasible_point"] = co.x
        out["class"] = classify(co.status, None, None)
        out["breakpoints"] = {"theta_star_V": INF, "theta_star_R": INF}
        out["observed"] = observed_outcome(gold, None, v, ctx.eps_feas, eps_R)
        return out

    vt = co.value
    eps_opt = ctx.tau_opt_rel * max(1, abs(vt))
    out["corrupted"] = {"v_canonical": vt, "v_native": corr.sigma * vt, "x_selected": co.x, "eps_opt": eps_opt}
    out["optimal_value_shift"] = corr.sigma * vt - gold.sigma * v

    Xt = corr.feasible_problem().add_rows([(corr.canonical_c(), None, vt + eps_opt)])
    corr_keys = {r.key() for r in corr.one_sided()}
    tested = [r for r in gold.one_sided() if r.key() not in corr_keys]
    out["gold_rows_tested"] = [r.origin for r in tested]

    try:
        # ---- V_max: sup over X~ of each scaled gold violation -------------------------------
        per_row = []
        vmax = 0
        vmax_witness = None
        for r in tested:
            mu, o = _sup(be, Xt, tuple(q / r.s for q in r.q), -r.h / r.s)
            per_row.append({"row": r.origin, "sup_violation": mu})
            if mu > vmax:
                vmax = mu
                vmax_witness = o.x if mu != INF else {"point": o.x, "ray": o.ray}
        # ---- V_min: min over X~ of max violation ----------------------------------------------
        if not tested:
            vmin = 0
        elif ctx.mode == "EXACT" and all(Xt.integrality):
            pts = be.integer_points(Xt)
            if not pts:
                raise _AuxFailure("AUX_PROBLEM_FAILED", "corrupted optimal set empty in exact enumeration")
            vmin = min(max([0] + [(sum(q * xi for q, xi in zip(r.q, p)) - r.h) / r.s for r in tested]) for p in pts)
            out["exact_optimal_points"] = pts
        else:
            n = corr.n
            lifted = Problem(
                tuple([0] * n + [1]),
                tuple(tuple(a) + (0,) for a in Xt.A) + tuple(tuple(q / r.s for q in r.q) + (-1,) for r in tested),
                tuple(Xt.row_lb) + tuple(None for _ in tested),
                tuple(Xt.row_ub) + tuple(r.h / r.s for r in tested),
                tuple(Xt.lb) + (0,), tuple(Xt.ub) + (None,), tuple(Xt.integrality) + (0,),
            )
            lo = be.minimize(lifted)
            if lo.status != OPTIMAL:
                raise _AuxFailure("AUX_PROBLEM_FAILED", f"V_min lifted problem: {lo.status} {lo.reason}")
            vmin = max(0, lo.value)
        nominal_profile = _profile(vmin, vmax, ctx.eps_feas)
        band_V = [name for name, q in (("V_min", vmin), ("V_max", vmax)) if ctx.in_band(q, ctx.eps_feas)]
        out["feasibility"] = {"V_min": vmin, "V_max": vmax, "nominal_profile": nominal_profile,
                              "profile": "FEASIBILITY_UNDETERMINED" if band_V else nominal_profile,
                              "band_hits": band_V, "per_row": per_row, "V_max_witness": vmax_witness}

        # ---- regret over G = X~ ∩ F*_eps, gold objective only --------------------------------
        gc = gold.canonical_c()
        G = Xt.add_rows([(r.q, None, r.h + ctx.eps_feas * r.s) for r in tested])
        g_empty = False
        try:
            rmin, _ = _inf_(be, G, gc, -v)
            rmax, _ = _sup(be, G, gc, -v)
        except _AuxFailure as e:
            gfeas = be.minimize(G)
            if gfeas.status == INFEASIBLE:
                g_empty = True
                rmin = rmax = None
            else:
                raise e
        if (nominal_profile == "ALL_INFEASIBLE") != g_empty:
            out["flags"].append("AUX_INCONSISTENT: feasibility profile vs emptiness of G")
        reg: Dict[str, Any] = {}
        if g_empty:
            reg = {"kind": "UNDEFINED", "reason": "NO_GOLD_FEASIBLE_DECISION"}
            regret_profile = None
        else:
            raw = {"R_min_raw": rmin, "R_max_raw": rmax}
            neg = [q for q in (rmin, rmax) if q is not None and not _is_inf(q) and q < 0]
            if neg:
                if ctx.mode == "EXACT":
                    out["flags"].append("PROTOCOL_ERROR: negative exact regret")
                elif min(neg) < -eps_R:
                    out["flags"].append("NEGATIVE_REGRET_BELOW_TOLERANCE")
            rmin_c = 0 if (rmin is not None and not _is_inf(rmin) and -eps_R <= rmin < 0) else rmin
            rmax_c = 0 if (rmax is not None and not _is_inf(rmax) and -eps_R <= rmax < 0) else rmax
            regret_profile = _regret_profile(rmin_c, rmax_c, eps_R)
            band_R = [nm for nm, q in (("R_min", rmin), ("R_max", rmax)) if ctx.in_band(q, eps_R)]
            reg = {"kind": "DEFINED_POSITIVE_INFINITE" if _is_inf(rmax_c) else "FINITE",
                   "R_min": rmin_c, "R_max": rmax_c, "regret_profile": regret_profile,
                   "R_min_rel": rmin_c / scale, "R_max_rel": (INF if _is_inf(rmax_c) else rmax_c / scale),
                   "band_hits": band_R, **raw}
            if _is_inf(rmax_c):
                reg["infinite_reason"] = "UNBOUNDED_ABOVE_ON_FEASIBLE_PART"
        if "V_min" in band_V:  # emptiness of G depends on eps -> regret reported UNDEFINED (nominal kept)
            reg = {"kind": "UNDEFINED", "reason": "GOLD_FEASIBLE_PART_UNDETERMINED", "nominal": reg}
        out["regret"] = reg
        out["regret_profile_nominal"] = regret_profile

        # ---- sup of gold regret over ALL of X~ (materiality, §5) ------------------------------
        sr, _ = _sup(be, Xt, gc, -v)
        out["sup_regret_over_Xt"] = sr
        out["breakpoints"] = {"theta_star_V": vmax, "theta_star_R": (INF if _is_inf(sr) else sr / scale)}

        # ---- value misreport E(x) = f~(x) - f*(x) over X~ (native) ---------------------------
        dc = tuple(a - b for a, b in zip(corr.c, gold.c))
        emin, _ = _inf_(be, Xt, dc)
        emax, _ = _sup(be, Xt, dc)
        out["value_misreport"] = {"min": emin, "max": emax}
    except _AuxFailure as e:
        out["not_evaluable"] = e.reason
        out["aux_failure"] = e.detail
        return out
    except ExactUnsupported:
        raise

    out["class"] = classify(OPTIMAL, nominal_profile, regret_profile)
    out["observed"] = observed_outcome(gold, co.x, v, ctx.eps_feas, eps_R)
    return out


# =========================================================================================
# Feasible-set relation certification (§4.3)
# =========================================================================================

def _inclusion(P: LinearModel, Q: LinearModel, ctx: _Ctx, milp_inclusion: bool) -> Dict[str, Any]:
    """Certify P ⊆ Q (both as full feasible sets incl. bounds and integrality)."""
    be = ctx.backend
    if ctx.mode == "EXACT":
        P, Q = P.exact(), Q.exact()
        tau = Fraction(0)
    else:
        tau = ctx.eps_feas
    kind = "exact_proof" if ctx.mode == "EXACT" else "numeric_tolerance_evidence"
    res: Dict[str, Any] = {"mode": ctx.mode, "certificate_kind": kind,
                           "thresholds": ({"true_if_all_mu_le": 0, "false_if_some_mu_gt": 0} if ctx.mode == "EXACT"
                                          else {"true_if_all_mu_le": tau / 10, "false_if_some_mu_ge": 10 * tau,
                                                "tau_feas": tau}),
                           "per_row": [], "witness": None, "vacuous": False}
    p_keys = {r.key() for r in P.one_sided()}
    rows = [r for r in Q.one_sided() if r.key() not in p_keys]
    res["rows_tested"] = [r.origin for r in rows]
    PP = P.feasible_problem()
    if not rows:
        res["result"] = "TRUE"
        res["why"] = "every constraint of Q is present identically in P"
        return res
    fo = be.minimize(PP)
    if fo.status == INFEASIBLE:
        res.update(result="TRUE", vacuous=True, why="P is empty")
        return res
    if fo.status != OPTIMAL:
        res.update(result="UNDETERMINED", why=f"feasibility of P unresolved ({fo.reason})")
        return res
    integer = any(PP.integrality)
    any_undet = False
    for r in rows:
        f = tuple(q / r.s for q in r.q)
        const = -r.h / r.s
        row_rec: Dict[str, Any] = {"row": r.origin}
        mu, o = None, None
        if ctx.mode == "NUMERIC" and integer:
            ro = be.minimize(PP.relaxed().with_objective(tuple(-v for v in f)))
            if ro.status == OPTIMAL and -ro.value + const <= tau / 10:
                row_rec.update(result="TRUE", mu=-ro.value + const, via="LP relaxation bound (sufficient)")
                res["per_row"].append(row_rec)
                continue
            if not milp_inclusion:
                row_rec.update(result="UNDETERMINED", via="relaxation not a proof; MILP inclusion check disabled",
                               mu_relaxation=(-ro.value + const) if ro.status == OPTIMAL else ro.status)
                res["per_row"].append(row_rec)
                any_undet = True
                continue
        o = be.minimize(PP.with_objective(tuple(-v for v in f)))
        if o.status == OPTIMAL:
            mu = -o.value + const
        elif o.status == UNBOUNDED:
            mu = INF
        else:
            row_rec.update(result="UNDETERMINED", via=f"sup unresolved ({o.reason})")
            res["per_row"].append(row_rec)
            any_undet = True
            continue
        row_rec["mu"] = mu
        true_thr = 0 if ctx.mode == "EXACT" else tau / 10
        if mu <= true_thr:
            row_rec["result"] = "TRUE"
            res["per_row"].append(row_rec)
            continue
        false_thr = 0 if ctx.mode == "EXACT" else 10 * tau
        if mu > false_thr or (ctx.mode == "NUMERIC" and mu >= false_thr):
            w = _witness(PP, r, o, mu, ctx)
            if w is not None:
                row_rec["result"] = "FALSE"
                res["per_row"].append(row_rec)
                res.update(result="FALSE", witness=w)
                return res
            row_rec.update(result="UNDETERMINED", via="witness could not be verified")
        else:
            row_rec.update(result="UNDETERMINED", via="sup inside numeric boundary band")
        res["per_row"].append(row_rec)
        any_undet = True
    res["result"] = "UNDETERMINED" if any_undet else "TRUE"
    return res


def _witness(PP: Problem, r: OneSided, o: Outcome, mu, ctx: _Ctx) -> Optional[Dict[str, Any]]:
    """A verified point x in P that violates row r of Q."""
    be = ctx.backend
    if mu != INF:
        x = o.x
    elif ctx.mode == "EXACT":
        qd = sum(q * d for q, d in zip(r.q, o.ray))
        if qd <= 0:
            return None
        base = o.x
        t = max(Fraction(0), (r.h + r.s - sum(q * b for q, b in zip(r.q, base))) / qd)
        x = [b + t * d for b, d in zip(base, o.ray)]
    else:
        fo = be.minimize(PP.add_rows([(r.q, r.h + r.s, None)]))  # violation >= 1 (scaled)
        if fo.status != OPTIMAL:
            return None
        x = fo.x
    viol = (sum(q * xi for q, xi in zip(r.q, x)) - r.h) / r.s
    if ctx.mode == "EXACT":
        ok = viol > 0 and all(sum(q * xi for q, xi in zip(qq, x)) <= h for qq, h in PP.one_sided()) and \
            all(Fraction(xi).denominator == 1 for xi, i in zip(x, PP.integrality) if i)
    else:
        inside, _, _ = be.check_point(PP, x)
        ok = inside and viol >= 10 * ctx.eps_feas
    if not ok:
        return None
    return {"point": list(x), "violated_row": r.origin, "scaled_violation": viol, "verified": True}


def certify_relation(gold: LinearModel, corr: LinearModel, backend, mode: str = "NUMERIC",
                     tolerances: Tolerances = Tolerances(), milp_inclusion: bool = True) -> Dict[str, Any]:
    """Bidirectional inclusion test (§4.3). Never uses IR constraint types."""
    ctx = _Ctx.exact(backend, tolerances) if mode == "EXACT" else _Ctx.numeric(backend, tolerances)
    sub = _inclusion(corr, gold, ctx, milp_inclusion)   # F~ ⊆ F*
    sup = _inclusion(gold, corr, ctx, milp_inclusion)   # F* ⊆ F~
    a, b = sub["result"], sup["result"]
    if "UNDETERMINED" in (a, b):
        rel = "UNDETERMINED"
    else:
        rel = {("TRUE", "TRUE"): "EQUAL", ("TRUE", "FALSE"): "TIGHTENING", ("FALSE", "TRUE"): "LOOSENING",
               ("FALSE", "FALSE"): "NON_MONOTONE"}[(a, b)]
    if mode == "EXACT":
        oc = any(to_fraction(x) != to_fraction(y) for x, y in zip(corr.c, gold.c)) or corr.sense != gold.sense
        coc = any(to_fraction(x) != to_fraction(y) for x, y in zip(corr.canonical_c(), gold.canonical_c()))
    else:
        oc = tuple(corr.c) != tuple(gold.c) or corr.sense != gold.sense
        coc = tuple(corr.canonical_c()) != tuple(gold.canonical_c())
    return {"relation": rel, "iota_subset": sub, "iota_superset": sup, "objective_changed": oc,
            "canonical_objective_changed": coc, "mode": mode}


def check_class_restrictions(relation: Dict[str, Any], cls: str, profile: Optional[str],
                             regret_profile: Optional[str]) -> List[Dict[str, str]]:
    """§4.5 consistency checks keyed to CERTIFIED inclusions. Returns violations with certificate mode."""
    v = []
    sub, sup = relation["iota_subset"], relation["iota_superset"]
    oc = relation["objective_changed"]
    if sub["result"] == "TRUE":
        if profile not in (None, "ALL_FEASIBLE") or cls in (CONS_INFEAS, CONS_MIXED):
            v.append({"lemma": "L2", "mode": sub["mode"], "why": f"tightening direction but class {cls}/profile {profile}"})
        if cls == NO_DEC_UNB and not oc:
            v.append({"lemma": "L2", "mode": sub["mode"], "why": "unbounded M~ with unchanged objective under F~⊆F*"})
    if sup["result"] == "TRUE":
        if cls == NO_DEC_INF:
            v.append({"lemma": "L3", "mode": sup["mode"], "why": "F*⊆F~ but M~ infeasible"})
        if not oc and regret_profile is not None and regret_profile != "ZERO_ALL":
            v.append({"lemma": "L3", "mode": sup["mode"], "why": f"loosening, objective unchanged, regret {regret_profile}"})
    if sub["result"] == "TRUE" and sup["result"] == "TRUE" and not oc and cls != HARMLESS:
        v.append({"lemma": "L1", "mode": sub["mode"], "why": f"EQUAL and objective unchanged but class {cls}"})
    return v


# =========================================================================================
# Top level
# =========================================================================================

def _jsonable(v):
    if isinstance(v, Fraction):
        return {"exact": f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator),
                "float": float(v)}
    if isinstance(v, float) and math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def evaluate(gold: LinearModel, corr: LinearModel, config: EvalConfig = EvalConfig(),
             numeric_backend: Optional[NumericBackend] = None,
             exact_backend: Optional[ExactBackend] = None) -> Dict[str, Any]:
    """Evaluate the consequence of one incorrect answer (M~ vs M*). Dialogue-free."""
    tol = config.tolerances
    nb = numeric_backend or NumericBackend(time_limit=config.time_limit, tau_feas=tol.tau_feas, tau_int=tol.tau_int)
    result: Dict[str, Any] = {"protocol": "Step 5B v1.2", "disagreements": [], "notes": []}

    # ---- compatibility -----------------------------------------------------------------------
    if gold.n != corr.n or (gold.var_names and corr.var_names and gold.var_names != corr.var_names):
        return _finish_not_evaluable(result, "DIMENSION_MISMATCH", "variable sets differ")
    if tuple(gold.integrality) != tuple(corr.integrality):
        return _finish_not_evaluable(result, "DIMENSION_MISMATCH", "integrality sets differ (domain change out of scope)")

    # ---- NUMERIC (default) + robustness sweep ---------------------------------------------------
    numeric = _evaluate_mode(gold, corr, _Ctx.numeric(nb, tol))
    sweep = {}
    for m in config.sweep:
        if m == 1.0:
            sweep["1.0"] = numeric.get("class", UNDETERMINED_CLASS)
            continue
        tm = tol.scaled(m)
        nbm = NumericBackend(time_limit=config.time_limit, tau_feas=nb.tau_feas, tau_int=nb.tau_int)
        sweep[str(m)] = _evaluate_mode(gold, corr, _Ctx.numeric(nbm, tm)).get("class", UNDETERMINED_CLASS)
    result["numeric"] = numeric
    result["robustness_sweep"] = sweep

    # ---- EXACT (optional verification) -----------------------------------------------------------
    exact = None
    if config.exact != "off":
        eb = exact_backend or ExactBackend(numeric_hint=nb, max_combinations=config.exact_max_combinations,
                                           max_points=config.exact_max_points)
        try:
            exact = _evaluate_mode(gold, corr, _Ctx.exact(eb, tol))
        except ExactUnsupported as e:
            if config.exact == "required":
                raise
            result["exact_unavailable"] = str(e)
        result["exact"] = exact
    final = exact if exact is not None else numeric
    result["mode_used"] = final["mode"]
    if exact is not None:
        for key in ("class",):
            if exact.get(key) != numeric.get(key):
                result["disagreements"].append({"field": key, "numeric": numeric.get(key), "exact": exact.get(key)})
        fe, fn = exact.get("feasibility", {}), numeric.get("feasibility", {})
        if fe.get("profile") != fn.get("profile"):
            result["disagreements"].append({"field": "feasibility_profile", "numeric": fn.get("profile"),
                                            "exact": fe.get("profile")})

    # ---- relation certification ---------------------------------------------------------------
    relation = None
    if config.certify:
        relation = certify_relation(gold, corr, nb, "NUMERIC", tol, config.milp_inclusion)
        if config.exact != "off":
            eb = exact_backend or ExactBackend(numeric_hint=nb, max_combinations=config.exact_max_combinations,
                                               max_points=config.exact_max_points)
            try:
                rel_exact = certify_relation(gold, corr, eb, "EXACT", tol, config.milp_inclusion)
                result["relation_numeric"] = relation
                relation = rel_exact
            except ExactUnsupported as e:
                result["relation_exact_unavailable"] = str(e)
    result["feasible_set_relation"] = relation

    # ---- not evaluable ----------------------------------------------------------------------------
    if "not_evaluable" in final:
        return _finish_not_evaluable(result, final["not_evaluable"], final.get("aux_failure"), final)

    cls = final["class"]
    feas = final.get("feasibility", {})
    reg = final.get("regret", {})
    regret_profile_nominal = final.get("regret_profile_nominal")

    # ---- consistency checks (§4.5) ----------------------------------------------------------------
    violations = check_class_restrictions(relation, cls, feas.get("nominal_profile"), regret_profile_nominal) \
        if relation else []
    result["consistency_checks"] = {"violations": violations}

    # ---- certainty status (§6.2) ------------------------------------------------------------------
    flags = list(final.get("flags", []))
    exact_errors = [f for f in flags if f.startswith("PROTOCOL_ERROR") or (final["mode"] == "EXACT" and f.startswith("AUX_INCONSISTENT"))]
    exact_errors += [f"restriction {x['lemma']}: {x['why']}" for x in violations if x["mode"] == "EXACT"]
    if exact_errors:
        result["protocol_errors"] = exact_errors
        return _finish_not_evaluable(result, "PROTOCOL_ERROR", "; ".join(exact_errors), final)
    if final["mode"] == "EXACT":
        status = EVAL_EXACT
        reasons = []
    else:
        reasons = []
        if feas.get("band_hits"):
            reasons.append(f"feasibility band: {feas['band_hits']}")
        nominal_reg = reg.get("nominal", reg)
        if nominal_reg.get("band_hits"):
            reasons.append(f"regret band: {nominal_reg['band_hits']}")
        if len(set(sweep.values())) > 1:
            reasons.append(f"robustness sweep flip: {sweep}")
        if any(f.startswith("NEGATIVE_REGRET") or f.startswith("AUX_INCONSISTENT") for f in flags):
            reasons.append(f"flags: {flags}")
        reasons += [f"restriction {x['lemma']} (numeric certificate): {x['why']}" for x in violations]
        status = NUM_UNCERTAIN if reasons else EVAL_NUM_STABLE
    result["certainty_status"] = status
    result["certainty_reasons"] = reasons
    result["consequence_class"] = cls
    result["class_is_nominal"] = status == NUM_UNCERTAIN
    result["corrupted_status"] = final["corrupted_status"]
    result["feasibility"] = feas
    result["regret"] = reg
    result["optimal_value_shift"] = final.get("optimal_value_shift")
    result["value_misreport"] = final.get("value_misreport")
    # O_obs diagnoses the deployed (HiGHS) solver's tie-breaking, so the observed decision is always
    # the NUMERIC run's selected point, even when EXACT mode supplies the class.
    result["observed_outcome"] = numeric.get("observed")
    result["observed_outcome_source"] = "NUMERIC (HiGHS-selected decision)"
    result["breakpoints"] = final.get("breakpoints")
    result["gold"] = final.get("gold")
    result["recession_direction"] = final.get("recession_direction")

    # ---- oracles (§6.3) ---------------------------------------------------------------------------
    evaluated = status in (EVAL_EXACT, EVAL_NUM_STABLE)
    result["oracles"] = _oracles(final, cls, evaluated, config, numeric.get("observed"))
    return result


def _oracles(final: Dict[str, Any], cls: str, evaluated: bool, config: EvalConfig,
             observed: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    exact = final["mode"] == "EXACT"
    conv = to_fraction if exact else float
    o_cons = "NO_CLARIFY" if (cls == HARMLESS and evaluated) else "CLARIFY"
    grid = {}
    bp = final.get("breakpoints") or {}
    tsv, tsr = bp.get("theta_star_V", INF), bp.get("theta_star_R", INF)
    eps_feas = final.get("eps", {}).get("feas", 0)
    eps_R = final.get("eps", {}).get("R", 0)
    gold_v = abs(final.get("gold", {}).get("v_native", 1))
    scale = max(gold_v, conv(config.tolerances.eps_scale) if not exact else to_fraction(config.tolerances.eps_scale))
    decided = final.get("corrupted_status") == OPTIMAL
    for tr in config.theta_R_grid:
        for tv in config.theta_V_grid:
            ok = (evaluated and decided and tsv != INF and tsr != INF
                  and tsv <= max(conv(tv), eps_feas) and tsr <= max(conv(tr), eps_R / scale))
            grid[f"theta_R={tr},theta_V={tv}"] = "NO_CLARIFY" if ok else "CLARIFY"
    obs = observed if observed is not None else (final.get("observed") or {})
    o_obs = "NO_CLARIFY" if obs.get("category") == "gold-optimal" else "CLARIFY"
    return {
        "O_cons": {"recommendation": o_cons, "role": "primary conservative evaluation baseline",
                   "is_optimal_policy": False, "deployable": False},
        "O_theta": {"grid": grid, "theta_R_grid": list(config.theta_R_grid), "theta_V_grid": list(config.theta_V_grid),
                    "breakpoints": {"theta_star_V": tsv, "theta_star_R": tsr},
                    "role": "materiality sensitivity family; no theta is privileged",
                    "is_optimal_policy": False, "deployable": False},
        "O_obs": {"recommendation": o_obs, "observed_category": obs.get("category"),
                  "role": "diagnostic only (solver tie-breaking); never a baseline",
                  "is_optimal_policy": False, "deployable": False},
        "disclaimer": ORACLE_DISCLAIMER,
    }


def _finish_not_evaluable(result: Dict[str, Any], reason: str, detail: Any = None,
                          final: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    result.update({
        "certainty_status": f"{NOT_EVALUABLE}:{reason}",
        "certainty_reasons": [detail] if detail else [],
        "consequence_class": UNDETERMINED_CLASS,
        "class_is_nominal": False,
        "corrupted_status": (final or {}).get("corrupted_status"),
        "regret": {"kind": "UNDEFINED", "reason": f"NOT_EVALUABLE:{reason}"},
        "oracles": {
            "O_cons": {"recommendation": "CLARIFY", "role": "primary conservative evaluation baseline",
                       "is_optimal_policy": False, "deployable": False},
            "O_theta": {"grid": "all CLARIFY (not evaluable)", "is_optimal_policy": False, "deployable": False},
            "O_obs": {"recommendation": "CLARIFY", "role": "diagnostic only", "is_optimal_policy": False,
                      "deployable": False},
            "disclaimer": ORACLE_DISCLAIMER,
        },
    })
    return result


def aggregate_regret(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """§4.2 / T10: summaries over DEFINED FINITE regret only; +inf and UNDEFINED counted separately."""
    finite_max, n_inf, undefined = [], 0, {}
    for r in results:
        reg = r.get("regret") or {}
        kind = reg.get("kind")
        if kind == "FINITE":
            finite_max.append(float(reg["R_max"]))
        elif kind == "DEFINED_POSITIVE_INFINITE":
            n_inf += 1
        else:
            reason = reg.get("reason", "UNKNOWN")
            undefined[reason] = undefined.get(reason, 0) + 1
    s = sorted(finite_max)
    med = None
    if s:
        k = len(s)
        med = s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2
    return {"n_finite": len(s), "median_R_max": med, "max_R_max": (s[-1] if s else None),
            "n_defined_positive_infinite": n_inf, "undefined_by_reason": undefined}


def to_jsonable(result: Dict[str, Any]) -> Dict[str, Any]:
    return _jsonable(result)
