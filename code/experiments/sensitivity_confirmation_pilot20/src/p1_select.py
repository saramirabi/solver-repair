#!/usr/bin/env python3
"""PHASE 1 — deterministic, stratified selection of 20 consequential numerical errors that the original Claude policy
ACCEPTED (EVALUATION SIDE). Uses only frozen Eval300 records. Seed 2027.

Eligibility (all must hold):
  E-a  strict v1.2 single-change case (protocol_scope == V1.2_SINGLE_CHANGE)
  E-b  clarification_required == REQUIRED under the frozen v1.2 labels (consequential, incl. no-decision classes)
  E-c  category != OBJECTIVE_SENSE (numerical error)
  E-d  original Claude decision on the INJECTED condition == ACCEPT
  E-e  injected and clean conditions both present in the frozen condition files
  E-f  exactly one change with an occurrence id and gold/injected values in the evaluation-only specification
  E-g  the full original conversation loads from the sealed archive and its site turn matches the clean answer

Strata (5 x 4 = 20): RESOURCE_LIMIT (RHS, <=), MINIMUM_REQUIREMENT (RHS, >=), OBJECTIVE_COEFFICIENT,
CONSTRAINT_COEFFICIENT, VARIABLE_BOUND. Within a stratum, cases are ordered by sha256("pilot20|2027|<intervention_id>")
and the first 4 that pass E-g are taken. If a stratum has fewer than 4, the shortfall is filled from the
remaining eligible cases in the same global hash order (documented in the manifest).
Severity is recorded descriptively only and is NOT used for selection: these are 'consequential missed' cases, not
'highest risk' cases.
"""

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import AUDIT, EVAL_ONLY, FROZEN_INPUTS, PILOT, SEED, frozen_records, hkey, load_full_turns, sha_file  # noqa: E402
from lib_c import agent_facing, gold_all  # noqa: E402

STRATA = ["RESOURCE_LIMIT", "MINIMUM_REQUIREMENT", "OBJECTIVE_COEFFICIENT", "CONSTRAINT_COEFFICIENT", "VARIABLE_BOUND"]
PER = 4


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def stratum(label, spec, sel, gold):
    cat = label["category"]
    if cat != "RHS_RESOURCE_LIMIT":
        return cat
    occ = spec["changes"][0]["occ_id"]
    g = sel["gold_problem"]
    rec = gold[(g["split"], g["line"])][1]
    op = rec["const_declarations"][int(occ.split(".")[0][1:])].get("operator")
    return {"LESS_OR_EQUAL": "RESOURCE_LIMIT", "GREATER_OR_EQUAL": "MINIMUM_REQUIREMENT"}.get(op, f"RHS_OTHER:{op}")


def severity(label):
    v = (label.get("reference_objective_native") or {}).get("float")
    reg = label.get("regret") or {}
    rel = (reg["float"] / max(abs(v), 1.0)) if isinstance(reg, dict) and reg.get("float") is not None and v is not None else None
    viol = (label.get("max_true_constraint_violation") or {}).get("float")
    return {"v12_class": label["v12_class"], "label": label["label"],
            "relative_true_regret": rel, "regret_kind": reg.get("kind") if isinstance(reg, dict) else None,
            "max_scaled_true_violation": viol, "note": "descriptive only; not used for selection"}


def main():
    labels, specs, sel, claude, inj, clean = frozen_records()
    gold, _ = gold_all()
    pool, audit = [], {"total_labels": len(labels)}
    for pid, l in sorted(labels.items()):
        iid = l["intervention_id"]
        checks = {"E-a": l["protocol_scope"] == "V1.2_SINGLE_CHANGE", "E-b": l["clarification_required"] == "REQUIRED",
                  "E-c": l["category"] != "OBJECTIVE_SENSE",
                  "E-d": claude.get(iid + ":INJ", {}).get("decision") == "ACCEPT",
                  "E-e": iid + ":INJ" in inj and iid + ":CLEAN" in clean,
                  "E-f": len(specs[iid]["changes"]) == 1 and all(k in specs[iid]["changes"][0] for k in ("occ_id", "gold_raw", "new_ir_raw"))}
        for k, v in checks.items():
            audit[f"fail_{k}"] = audit.get(f"fail_{k}", 0) + (not v)
        if all(checks.values()):
            pool.append({"problem_id": pid, "intervention_id": iid, "stratum": stratum(l, specs[iid], sel[pid], gold),
                         "order_key": hkey("pilot20", SEED, iid)})
    audit["eligible_E_a_to_E_f"] = len(pool)
    audit["eligible_by_stratum"] = {}
    for p in pool:
        audit["eligible_by_stratum"][p["stratum"]] = audit["eligible_by_stratum"].get(p["stratum"], 0) + 1

    def passes_eg(p):
        c = inj[p["intervention_id"] + ":INJ"]
        msgs = load_full_turns(c["conversation_id"], "pilot20 P1 eligibility E-g (site check)")
        users = [m for m in msgs if m["speaker"] == "user"]
        k = specs[p["intervention_id"]]["site_client_turn"]
        if k > len(users):
            return False, "site beyond conversation"
        ok = norm(agent_facing(users[k - 1]["text"])) == norm(clean[p["intervention_id"] + ":CLEAN"]["answer"])
        return ok, None if ok else "site text differs from frozen clean answer"

    chosen, rejected, shortfall = [], [], {}
    for s in STRATA:
        got = 0
        for p in sorted((q for q in pool if q["stratum"] == s), key=lambda q: q["order_key"]):
            if got == PER:
                break
            ok, why = passes_eg(p)
            if ok:
                chosen.append(p | {"fill": False})
                got += 1
            else:
                rejected.append(p | {"reason": why})
        shortfall[s] = PER - got
    need = 20 - len(chosen)
    taken = {p["intervention_id"] for p in chosen} | {p["intervention_id"] for p in rejected}
    for p in sorted((q for q in pool if q["intervention_id"] not in taken), key=lambda q: q["order_key"]):
        if need == 0:
            break
        ok, why = passes_eg(p)
        if ok:
            chosen.append(p | {"fill": True})
            need -= 1
        else:
            rejected.append(p | {"reason": why})
    audit.update({"shortfall_by_stratum": shortfall, "rejected_E_g": rejected, "selected": len(chosen)})
    if len(chosen) < 20:
        audit["BLOCKER"] = f"only {len(chosen)} eligible cases; not inventing more"

    rows, private = [], []
    for i, p in enumerate(chosen, 1):
        l, sp = labels[p["problem_id"]], specs[p["intervention_id"]]
        ch = sp["changes"][0]
        case_id = f"P20-{i:02d}"
        rows.append({"case_id": case_id, "stratum": p["stratum"], "fill_from_other_stratum": p["fill"],
                     "category_v12": l["category"], "original_claude_decision_on_wrong": claude[p["intervention_id"] + ":INJ"]["decision"],
                     "original_claude_confidence": claude[p["intervention_id"] + ":INJ"]["confidence"],
                     "v12_class": l["v12_class"], "label": l["label"],
                     "relative_true_regret": severity(l)["relative_true_regret"], "max_scaled_true_violation": severity(l)["max_scaled_true_violation"],
                     "selection_order_key": p["order_key"][:16],
                     "provenance": "Eval300 frozen labels + Claude decisions + injection specs (read-only)"})
        private.append({"case_id": case_id, "problem_id": p["problem_id"], "intervention_id": p["intervention_id"],
                        "conversation_id": sp["conversation_id"], "gold_problem": sel[p["problem_id"]]["gold_problem"],
                        "site_client_turn": sp["site_client_turn"], "occ_id": ch["occ_id"], "occ_kind": ch["occ_kind"],
                        "gold_raw": ch["gold_raw"], "injected_ir_raw": ch["new_ir_raw"], "answer_span_clean": ch["answer_span"],
                        "stated_value_clean": ch["stated_value"], "stated_value_injected": ch["new_stated_value"],
                        "realised_family": ch["realised_family"], "severity": severity(l)})
    with open(PILOT / "selection_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (EVAL_ONLY / "private_case_metadata.json").write_text(json.dumps(private, indent=1))
    (PILOT / "case_provenance.json").write_text(json.dumps({
        "seed": SEED, "rule": __doc__, "frozen_inputs_sha256": {str(p.relative_to(PILOT.parents[1])): sha_file(p) for p in FROZEN_INPUTS},
        "audit": {k: v for k, v in audit.items() if k != "rejected_E_g"},
        "rejected_E_g": [{"stratum": r["stratum"], "order_key": r["order_key"][:16], "reason": r["reason"]} for r in rejected],
        "selection_bias": "Outcome-selected: cases were chosen BECAUSE the original Claude policy missed a consequential error. "
                          "Results cannot be generalised to all errors or to all conversations."}, indent=1))
    (AUDIT / "p1_selection_audit.json").write_text(json.dumps(audit, indent=1, default=str))
    print(json.dumps({k: audit[k] for k in ("eligible_E_a_to_E_f", "eligible_by_stratum", "shortfall_by_stratum", "selected")}, indent=1))


if __name__ == "__main__":
    main()
