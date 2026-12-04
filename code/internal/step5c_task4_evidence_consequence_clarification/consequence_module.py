"""Phase C — consequence estimation (POLICY SIDE; reads no files). INDEPENDENT of the error-evidence module: it never
looks at evidence items and never says whether the answer is wrong. It answers: IF this answer were wrong, how much could
the agent's decision suffer, and is that identifiable from the information available?

Reuses the frozen Task 3 mathematics (pm5): sensitivity probes (P), robust bounds (R), hypothetical scenarios (S),
feasibility of the known rows. Hypothetical scenario severity is a CONDITIONAL severity, never a probability of error.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step5c_task3_partial_model_clarification"))
import pm5  # noqa: E402  (Task 3 frozen mathematics, read-only)


def _state(m_ext, slots):
    lin, why = pm5.to_linear(m_ext)
    rows = {s.get("constraint_id") for s in slots if s.get("constraint_id")}
    w, _ = pm5.subsystem_status(m_ext)
    wo, _ = pm5.subsystem_status(m_ext, drop_ids=rows) if rows else (None, 0)
    certain = bool(rows) and w == "INFEASIBLE" and wo in ("OPTIMAL", "NO_KNOWN_ROWS")
    idx = {v["id"]: i for i, v in enumerate(m_ext["variables"])}
    known = sorted(cid for cid in rows if (c := next((c for c in m_ext["constraints"] if c["id"] == cid), None)) and pm5.row_of(m_ext, c, idx) is not None)
    app = "FULL" if lin is not None else ("SUBSYSTEM" if known else "STRUCTURAL")
    ent = pm5.entries(m_ext)
    return {"applicability": app, "slots": slots, "incomplete_reason": why, "answer_rows_known": known,
            "evidence": {"subsystem_infeasible_implicating_answer": certain, "subsystem_status_with_answer": w},
            "unknown_elements": [e["ref"] for e in ent if e["status"] == "UNKNOWN"], "evidence_any": False}


def estimate(m_ext, slots, prefix, use_sensitivity=True):
    """Returns a consequence record. m_ext: agent model WITH the answer (or None when the answer could not be mapped)."""
    if m_ext is None or not slots:
        return {"identifiable": False, "status": "UNIDENTIFIABLE", "reason": "answer not mapped to a model parameter",
                "affects": None, "can_change_feasibility": "UNKNOWN", "can_change_decision": "UNKNOWN", "conditional_loss": None,
                "severity_interval": [0.0, 1.0], "severity_basis": "UNIDENTIFIABLE", "resolvable_by_information": ["answer-to-parameter mapping"],
                "assumptions": []}
    st = _state(m_ext, slots)
    affects = sorted({"objective" if s.get("element") in ("objective_coefficient", "objective_sense") else "constraints" for s in slots})
    P = pm5.method_P(st, m_ext)
    R = pm5.method_R(st, m_ext)
    S = pm5.method_S(st, m_ext, prefix)
    feas = "UNKNOWN"
    dec = "UNKNOWN"
    if P.get("status") == "COMPUTED" and P.get("grid") is not None:
        cls = [g["class"] for g in P["grid"]]
        feas = any(c in ("CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE") for c in cls)
        dec = any(c != "HARMLESS" for c in cls)
    elif P.get("status") == "COMPUTED_FEASIBILITY_ONLY":
        feas = P.get("rho_feasibility") is not None
    elif P.get("sensitivity") == "CANDIDATE_NO_DECISION":
        feas, dec = True, True
    elif P.get("sensitivity") == "DECISION_CRITICAL_BY_CONSTRUCTION":
        dec = True
    if R["status"] == "CERTAIN_LOWER_BOUND":
        interval, basis, ident = [1.0, 1.0], "CERTAIN (open-world infeasibility; NONNEG, INTEGRALITY)", True
    elif not use_sensitivity:
        interval, basis, ident = [0.0, 1.0], "ABLATED (sensitivity estimation removed)", False
    elif S["status"] == "COMPUTED":
        interval, basis, ident = [S["mean_loss"], S["mean_loss"]], "SCENARIO MEAN (CWA + hypothetical H_S; conditional on an error)", True
    elif R["status"] == "BOUNDED":
        interval, basis, ident = [0.0, R["upper"]], "ROBUST BOUND (CWA + hypothetical H_R)", True
    else:
        interval, basis, ident = [0.0, 1.0], "UNIDENTIFIABLE", False
    return {"identifiable": ident, "status": "IDENTIFIABLE" if ident else "UNIDENTIFIABLE", "applicability": st["applicability"],
            "affects": affects, "can_change_feasibility": feas, "can_change_decision": dec,
            "conditional_loss": {"scenario_mean": S.get("mean_loss"), "scenario_max": S.get("max_loss"), "robust_upper": R.get("upper"),
                                 "robust_lower": R.get("lower"), "R_status": R["status"], "S_status": S["status"], "P_sensitivity": P.get("sensitivity")},
            "severity_interval": interval, "severity_basis": basis,
            "resolvable_by_information": [] if ident else (st["unknown_elements"] or ["model structure (variables / constraints) not yet stated"]),
            "unknown_elements": st["unknown_elements"], "answer_rows_known": st["answer_rows_known"],
            "assumptions": sorted(set(R.get("assumptions", []) + S.get("assumptions", []))),
            "detail": {"P": {k: P.get(k) for k in ("status", "sensitivity", "rho", "rho_feasibility")}, "R": {k: R.get(k) for k in ("status", "lower", "upper", "reason")},
                       "S": {k: S.get(k) for k in ("status", "mean_loss", "max_loss", "type_means")}}}
