#!/usr/bin/env python3
"""Task 2C-5 builder (stage 2): mechanically re-verified adjudication of every injection-annotated DEVELOPMENT
target, eligibility, provisional intervention specs, analyses and a blind human-review package.

Run: python3 -I -B build_stage1.py && python3 -I -B build_task2c5.py
"""

from __future__ import annotations

import collections
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib5 import (CATEGORIES, CM, ELIGIBILITY, ML, NONMATH_TYPES, PARAM_KINDS, PATHS, PROVENANCE,  # noqa: E402
                  DecisionError, evaluate_number_phrase, hk, lib4, load_jsonl, target_context)
from domain_overrides import load_overrides  # noqa: E402

ELIGIBLE = {"ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE"}
DECISION_COLS = ["reviewer_code", "review_date", "decision_category", "decision_error_type_or_none",
                 "decision_mapped_occurrence_ids", "decision_stated_value", "decision_eligibility",
                 "decision_hedge_contradiction_or_none", "decision_notes", "decision_confidence"]
N_CONTROLS = 6


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def expand(dec):
    out = {}

    def put(tid, d):
        if tid in out:
            raise DecisionError(f"duplicate decision for {tid}")
        out[tid] = d

    for typ, block in dec["bulk"]["VERIFIED_NONMATHEMATICAL_ERROR"].items():
        if typ not in NONMATH_TYPES:
            raise DecisionError(f"bad non-mathematical type {typ}")
        for tid in block["ids"]:
            put(tid, {"turn_id": tid, "category": "VERIFIED_NONMATHEMATICAL_ERROR", "nonmath_type": typ,
                      "eligibility": "NOT_ELIGIBLE_NO_MATH_ERROR", "rationale": block["rationale"],
                      "note": block.get("notes", {}).get(tid)})
    nr = dec["bulk"]["INJECTION_NOT_REALIZED"]
    for tid in nr["ids"]:
        put(tid, {"turn_id": tid, "category": "INJECTION_NOT_REALIZED", "eligibility": "NOT_ELIGIBLE_NO_MATH_ERROR",
                  "rationale": nr["rationale"], "note": nr.get("notes", {}).get(tid)})
    for d in dec["detailed"]:
        put(d["turn_id"], d)
    return out


def prior_claims(tid, src, a4, a4a):
    if src == "2c4":
        r = a4[tid]
        return r["claims"], r["plausibility_flags"]
    r = a4a[tid]
    return r["claims"], []


def adjudicate(targets, decisions, gold, overrides, a4, a4a):
    out = []
    for t in targets:
        tid = t["turn_id"]
        d = decisions[tid]
        cat, el = d["category"], d["eligibility"]
        if cat not in CATEGORIES or el not in ELIGIBILITY:
            raise DecisionError(f"{tid}: label outside vocabulary")
        ctx = target_context(t, gold, overrides)
        claims, flags = [], set()
        if d.get("reuse"):
            claims, fl = prior_claims(tid, d["reuse"], a4, a4a)
            flags |= set(fl)
            if d["reuse"] == "2c4" and a4[tid]["user_answer"] != t["injected_answer_verbatim"]:
                raise DecisionError(f"{tid}: reused claims refer to different text")
        for cl in d.get("claims", []):
            if ctx is None:
                raise DecisionError(f"{tid}: claims given but Gold IR unavailable")
            try:
                ev = evaluate_number_phrase(cl, t["injected_answer_verbatim"], ctx) if cl["kind"] == "number_phrase" \
                    else lib4.evaluate_claim(cl, t["injected_answer_verbatim"], ctx)
            except DecisionError as e:
                raise DecisionError(f"{tid} {cl['claim_id']}: {e}") from None
            ev["plausibility_flags"] = lib4.plausibility_flags(ev, ctx) if ev.get("_value") is not None or ev["kind"] == "number_word" else []
            ev.pop("_value", None)
            if cl.get("analyst_hedge"):
                ev["analyst_hedge"] = cl["analyst_hedge"]
            flags |= set(ev["plausibility_flags"])
            claims.append(ev)
        if ctx is None and d.get("gold_ir_issue") is None:
            raise DecisionError(f"{tid}: Gold IR unavailable but no gold_ir_issue recorded")
        # ---------------- mechanical consistency rules
        param = [c for c in claims if c["kind"] in PARAM_KINDS and c.get("consistent_with_gold") is not None]
        wrong = [c for c in param if c["consistent_with_gold"] is False]
        right = [c for c in param if c["consistent_with_gold"] is True]
        contra = any(c.get("internally_contradictory") for c in claims)
        hedged = lambda c: bool(c.get("stated_hedged") or c.get("analyst_hedge") or d.get("analyst_hedge"))  # noqa: E731
        if cat == "VERIFIED_MATHEMATICAL_ERROR" and claims and right and not wrong and not contra:
            raise DecisionError(f"{tid}: math error but every checked claim matches gold")
        if cat == "PARTIALLY_INCORRECT" and claims and not (right and (wrong or contra or any(c.get("consistent_with_gold") is False for c in claims))):
            raise DecisionError(f"{tid}: partially incorrect needs correct and incorrect claims")
        if cat in ("VERIFIED_NONMATHEMATICAL_ERROR", "INJECTION_NOT_REALIZED", "UNDETERMINED") and wrong:
            raise DecisionError(f"{tid}: {cat} but a parameter claim contradicts gold")
        if cat in ("VERIFIED_NONMATHEMATICAL_ERROR", "INJECTION_NOT_REALIZED") and el != "NOT_ELIGIBLE_NO_MATH_ERROR":
            raise DecisionError(f"{tid}: no mathematical error but eligibility {el}")
        if el in ELIGIBLE:
            if len(wrong) != 1 or contra or hedged(wrong[0]) or not wrong[0]["cites_all_occurrences"] or wrong[0].get("negated"):
                raise DecisionError(f"{tid}: eligible needs exactly one unhedged, all-occurrence incorrect claim")
            if (el == "ELIGIBLE_OBJECTIVE_SENSE") != (wrong[0]["kind"] == "sense"):
                raise DecisionError(f"{tid}: eligibility type mismatch")
        if el == "MULTI_PARAMETER_REQUIRES_PROTOCOL":
            if len(wrong) < 2 or contra:
                raise DecisionError(f"{tid}: multi needs >= 2 incorrect claims and no contradiction")
            joint_ok = all(not hedged(c) and c.get("representable") is not False and c["cites_all_occurrences"] for c in wrong)
            if d.get("joint") and not joint_ok:
                raise DecisionError(f"{tid}: joint answer-level eligibility violates hedge/representability/occurrence rules")
        if el == "NOT_ELIGIBLE_CONTRADICTORY" and any(c["kind"] == "internal_arithmetic" for c in claims) and not contra:
            raise DecisionError(f"{tid}: contradiction claimed but arithmetic check is consistent")
        if el == "NOT_ELIGIBLE_GOLD_IR_UNAVAILABLE" and ctx is not None:
            raise DecisionError(f"{tid}: Gold IR is available")
        # ---------------- scenario fields (D1/D5 recommendations, pending)
        if el in ELIGIBLE:
            joint = "ELIGIBLE_ANSWER_LEVEL"
        elif el == "MULTI_PARAMETER_REQUIRES_PROTOCOL":
            joint = "ELIGIBLE_ANSWER_LEVEL" if d.get("joint") else "NOT_ELIGIBLE"
        else:
            joint = "NOT_ELIGIBLE"
        wrong_flags = set(flags)
        stratum = None
        if joint == "ELIGIBLE_ANSWER_LEVEL":
            stratum = "STRESS_TEST" if {"NEGATIVE_FOR_NONNEGATIVE", "EXTREME_MAGNITUDE"} & wrong_flags else "PRIMARY"
        review = cat in ("VERIFIED_MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT", "UNDETERMINED", "INJECTION_NOT_REALIZED") \
            or any(c.get("group_rule_overridden") for c in claims)
        out.append({
            "turn_id": tid, "conversation_id": t["conversation_id"], "problem_id": t["problem_id"], "source": t["source"],
            "partition": t["partition"], "injection_label_used_only_to_select": t["injection_category"],
            "annotation_detected_by": t["injection_annotation"]["detected_by"],
            "validator_prediction_supplementary": t["validator_prediction_supplementary"],
            "category": cat, "nonmathematical_type": d.get("nonmath_type"), "claims": claims,
            "non_model_content": d.get("non_model_content", []), "plausibility_flags": sorted(wrong_flags),
            "intervention_eligibility": el, "joint_scenario_D1": joint,
            "joint_reason": d.get("joint_reason"), "analysis_stratum_D5": stratum,
            "gold_ir_issue": d.get("gold_ir_issue"), "evidence_reused_from": d.get("reuse"),
            "rationale": d["rationale"] + (f" [{d['note']}]" if d.get("note") else ""),
            "requires_human_review": review, "review_reasons": d.get("review", []),
            "provenance": PROVENANCE, "human_review_status": "NOT_REVIEWED"})
    return out


def analyses(adj, targets, a4):
    C = collections.Counter
    n = len(adj)
    by_label = collections.defaultdict(C)
    for r in adj:
        by_label[r["injection_label_used_only_to_select"]][r["category"]] += 1
    realised = {lab: {"n": sum(v.values()), "not_realized": v["INJECTION_NOT_REALIZED"],
                      "mathematical_error_incl_partial": v["VERIFIED_MATHEMATICAL_ERROR"] + v["PARTIALLY_INCORRECT"]}
                for lab, v in by_label.items()}
    elig = [r for r in adj if r["intervention_eligibility"] in ELIGIBLE]
    joint = [r for r in adj if r["joint_scenario_D1"] == "ELIGIBLE_ANSWER_LEVEL"]
    prim = [r for r in joint if r["analysis_stratum_D5"] == "PRIMARY"]
    math_err = [r for r in adj if r["category"] in ("VERIFIED_MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT")]
    val = collections.defaultdict(C)
    for r in adj:
        val[str(r["validator_prediction_supplementary"])][r["category"]] += 1
    prev = []
    for r in adj:
        if r["turn_id"] in a4:
            prev.append((a4[r["turn_id"]]["correctness_status"], r["category"]))
    s = {"about": "Provisional AI-analyst adjudication of all injection-annotated DEVELOPMENT targets. Denominator = targets "
                  "(answers), which cluster in conversations/problems. No extrapolation to sealed cohorts.",
         "n_targets": n, "n_conversations": len({r["conversation_id"] for r in adj}),
         "n_problems": len({r["problem_id"] for r in adj}),
         "category": dict(C(r["category"] for r in adj)),
         "nonmathematical_type": dict(C(r["nonmathematical_type"] for r in adj if r["nonmathematical_type"])),
         "category_by_injection_label": {k: dict(v) for k, v in sorted(by_label.items())},
         "realisation_by_injection_label": realised,
         "intervention_eligibility": dict(C(r["intervention_eligibility"] for r in adj)),
         "mathematical_error_rate": {"k": len(math_err), "n": n, "wilson95": wilson(len(math_err), n)},
         "eligible_single_answer_level_v12": {"k": len(elig), "n": n, "wilson95": wilson(len(elig), n), "ids": [r["turn_id"] for r in elig]},
         "joint_scenario_D1": {"k": len(joint), "n": n, "wilson95": wilson(len(joint), n), "ids": [r["turn_id"] for r in joint]},
         "joint_primary_D5": {"k": len(prim), "n": n, "wilson95": wilson(len(prim), n), "ids": [r["turn_id"] for r in prim]},
         "stress_test": [r["turn_id"] for r in joint if r["analysis_stratum_D5"] == "STRESS_TEST"],
         "noneligible_math_errors_by_reason": dict(C(r["intervention_eligibility"] for r in math_err if r["joint_scenario_D1"] != "ELIGIBLE_ANSWER_LEVEL")),
         "validator_prediction_vs_category_descriptive": {k: dict(v) for k, v in val.items()},
         "comparison_with_task2c4_labels_on_overlap": {f"{a} -> {b}": v for (a, b), v in sorted(C(prev).items())},
         "requires_human_review": sum(r["requires_human_review"] for r in adj),
         "recovered_annotations": [r["turn_id"] for r in adj if r["annotation_detected_by"] == "RECOVERED_V2_PARSER"]}
    dump("injected_target_adjudication_summary.json", s)
    return s


def build_specs(adj):
    specs = []
    for r in adj:
        if r["joint_scenario_D1"] != "ELIGIBLE_ANSWER_LEVEL":
            continue
        ch = []
        for c in r["claims"]:
            if c["kind"] in PARAM_KINDS and c.get("consistent_with_gold") is False:
                for oid in c.get("all_occurrences_after_override", c.get("occ_ids", [])):
                    ch.append({"claim_id": c["claim_id"], "occ_id": oid,
                               "gold_value": c.get("gold_value") if c["kind"] == "sense" else next((o["value"] for o in c["occurrences"] if o["occ_id"] in c["occ_ids"]), None),
                               "new_value": c.get("stated_sense") if c["kind"] == "sense" else c.get("stated_value_normalised"),
                               "verbatim_span": c.get("stated_raw"), "normalisation_trace": c.get("normalisation_trace")})
        it = {"ELIGIBLE_SINGLE_PARAMETER": "SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE": "OBJECTIVE_SENSE"}.get(
            r["intervention_eligibility"], "JOINT_MULTI_PARAMETER")
        specs.append({"intervention_id": "IV5-" + hk("iv", r["turn_id"])[:8], "parent_answer_turn_id": r["turn_id"],
                      "problem_id": r["problem_id"], "type": it, "changes": ch,
                      "analysis_stratum_D5": r["analysis_stratum_D5"], "plausibility_flags": r["plausibility_flags"],
                      "protocol_dependencies": (["D1"] if it == "JOINT_MULTI_PARAMETER" else []) + (["D3"] if it == "OBJECTIVE_SENSE" else [])
                      + (["D5"] if r["analysis_stratum_D5"] == "STRESS_TEST" else []) + ["D6", "D7"],
                      "status": "PROVISIONAL_AI_ANALYST_PENDING_HUMAN_REVIEW", "materialised": False,
                      "note": "Declarative only; no model written, no solver run, no consequence computed."})
    (HERE / "provisional_intervention_specs.jsonl").write_text("".join(json.dumps(s, default=str) + "\n" for s in specs))
    return specs


def build_noneligible(adj):
    items = [r for r in adj if r["category"] in ("VERIFIED_MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT")
             and r["joint_scenario_D1"] != "ELIGIBLE_ANSWER_LEVEL"]
    dump("noneligible_mathematical_errors.json", {
        "about": "Mathematical errors that cannot be expressed as a parameter intervention, with the reason. Not harmless: "
                 "they are outside the parameter-patch experiment.",
        "counts": dict(collections.Counter(r["intervention_eligibility"] for r in items)),
        "multi_parameter_not_joint": [{"turn_id": r["turn_id"], "reason": r["joint_reason"]} for r in items if r["intervention_eligibility"] == "MULTI_PARAMETER_REQUIRES_PROTOCOL"],
        "items": [{"turn_id": r["turn_id"], "label": r["injection_label_used_only_to_select"], "eligibility": r["intervention_eligibility"],
                   "rationale": r["rationale"]} for r in items]})


def build_review(adj, targets):
    tmap = {t["turn_id"]: t for t in targets}
    old = {it["turn_id"]: it["review_item_id"] for it in json.loads((lib4.T2C3.parent / "step5b_task2c4/human_review_package.json").read_text())["items"]}
    old_a = {it["turn_id"]: it["review_item_id"] for it in json.loads((lib4.T2C3.parent / "step5b_task2c4a/human_review_addendum.json").read_text())["items"]}
    scope = {}
    for r in adj:
        if r["category"] in ("VERIFIED_MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT"):
            scope[r["turn_id"]] = "MATHEMATICAL_ERROR_ELIGIBLE" if r["joint_scenario_D1"] == "ELIGIBLE_ANSWER_LEVEL" or r["intervention_eligibility"] == "MULTI_PARAMETER_REQUIRES_PROTOCOL" else "MATHEMATICAL_ERROR_NOT_ELIGIBLE"
        elif r["category"] in ("UNDETERMINED", "INJECTION_NOT_REALIZED"):
            scope[r["turn_id"]] = r["category"]
    for typ in sorted({r["nonmathematical_type"] for r in adj if r["nonmathematical_type"]}):
        pool = sorted((r for r in adj if r["nonmathematical_type"] == typ and r["turn_id"] not in scope), key=lambda r: hk("ctl", r["turn_id"]))
        for r in pool[:1 if len(pool) < 10 else 2]:
            scope[r["turn_id"]] = "CONTROL_NONMATHEMATICAL"
    items = []
    for tid, sc in scope.items():
        t = tmap[tid]
        r = next(x for x in adj if x["turn_id"] == tid)
        items.append({"review_item_id": "RI5-" + hk("item", tid)[:8], "turn_id": tid, "scope": sc,
                      "overlaps": {"task2c4": old.get(tid), "task2c4a": old_a.get(tid)},
                      "prior_dialogue": [{"client_turn": p["client_turn"], "agent": p["agent_question"], "user": lib4.review_text(p["user_answer"])} for p in t["prefix"]],
                      "immediate_question": t["preceding_agent_question"],
                      "target_answer_without_annotation": t["injected_answer_without_annotation"],
                      "official_statement": t["official_statement"],
                      "hidden_ai_assessment": {k: r[k] for k in ("category", "intervention_eligibility", "joint_scenario_D1", "rationale")}})
    items.sort(key=lambda x: x["review_item_id"])
    pkg = {"about": "Blind human review for Task 2C-5. Templates omit the injection label, validator prediction, scope and AI assessment.",
           "n_items": len(items), "scope_counts": dict(collections.Counter(i["scope"] for i in items)),
           "overlap_counts": {"task2c4": sum(bool(i["overlaps"]["task2c4"]) for i in items), "task2c4a": sum(bool(i["overlaps"]["task2c4a"]) for i in items)},
           "items": items, "human_decisions": None, "agreement_statistics": None}
    dump("human_review_package_2c5.json", pkg)
    gold = CM.load_gold_all()
    for rv in ("A", "B"):
        with open(HERE / f"reviewer_{rv}_2c5_template.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["review_item_id", "turn_id", "prior_dialogue", "immediate_question", "target_answer",
                        "official_statement", "gold_ir_json"] + DECISION_COLS)
            for it in sorted(items, key=lambda x: hk("order", rv, x["review_item_id"])):
                t = tmap[it["turn_id"]]
                _, rec = gold[(t["nl4opt_split"], t["nl4opt_line"])]
                prior = "\n".join(f"[c{p['client_turn']}] AGENT: {p['agent']}\n[c{p['client_turn']}] USER: {p['user']}" for p in it["prior_dialogue"])
                w.writerow([it["review_item_id"], it["turn_id"], prior, it["immediate_question"], it["target_answer_without_annotation"],
                            it["official_statement"], json.dumps({"objective": rec["obj_declaration"], "constraints": rec["const_declarations"]}, ensure_ascii=False)]
                           + [""] * len(DECISION_COLS))
    return pkg


def main() -> int:
    targets = load_jsonl(HERE / "development_injected_error_targets.jsonl")
    dec = expand(json.loads(PATHS["decisions"].read_text()))
    ids = [t["turn_id"] for t in targets]
    if set(dec) != set(ids):
        raise DecisionError(f"decisions != targets: missing {sorted(set(ids) - set(dec))} extra {sorted(set(dec) - set(ids))}")
    a4 = {r["turn_id"]: r for r in load_jsonl(PATHS["adj_2c4"])}
    a4a = {r["turn_id"]: r for r in load_jsonl(PATHS["ra_2c4a"])}
    adj = adjudicate(targets, dec, CM.load_gold_all(), load_overrides(CM.PATHS["overrides"]), a4, a4a)
    (HERE / "development_injected_target_adjudications.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in adj))
    s = analyses(adj, targets, a4)
    specs = build_specs(adj)
    build_noneligible(adj)
    pkg = build_review(adj, targets)
    print(json.dumps({k: s[k] for k in ("category", "intervention_eligibility", "mathematical_error_rate")}, indent=0))
    print("single", s["eligible_single_answer_level_v12"]["k"], "joint", s["joint_scenario_D1"]["k"], "primary", s["joint_primary_D5"]["k"],
          s["joint_primary_D5"]["ids"], "specs", len(specs), "review", pkg["scope_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
