#!/usr/bin/env python3
"""Step 5B Task 2C-4A builder: contextual audit of the 77 Task 2C-4 UNDETERMINED DEVELOPMENT answers.

Run: python3 -I -B build_task2c4a.py

Reads only. Writes only into this directory. Never reads dialogue turns after the target answer (only counts them),
never opens EVALUATION candidates, runs no solver and no classifier, and never overwrites a Task 2C-4 label.
"""

from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib4a import (CHANGE_CAUSES, CM, NEW_CORRECTNESS, NEW_ELIGIBILITY, NONELIGIBLE_CATEGORIES, PATHS, PROVENANCE,  # noqa: E402
                   REASONS, SEED4A, BA, DecisionError, check_context_evidence, evaluate, features, lib4, load_jsonl,
                   prefix)

N_CONTROLS = 5
REVIEW_DECISION_COLUMNS = ["reviewer_code", "review_date", "decision_interpretation", "decision_earlier_turns_used",
                           "decision_mapped_occurrence_ids", "decision_stated_value", "decision_correctness",
                           "decision_intervention_eligibility", "decision_hedge_contradiction_or_none",
                           "decision_notes", "decision_confidence"]


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def hk(*p):
    import hashlib
    return hashlib.sha256("|".join([SEED4A, *map(str, p)]).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- 1. cohort
def build_cohort(adj, plan):
    dev = plan["selected"]["DEVELOPMENT"]
    ev = set(plan["selected"]["EVALUATION"])
    und = [r for r in adj if r["correctness_status"] == "UNDETERMINED"]
    ids = [r["turn_id"] for r in und]
    checks = {"exactly_77": len(ids) == 77, "distinct": len(set(ids)) == len(ids),
              "subset_of_110_development": set(ids) <= set(dev) and len(adj) == 110,
              "no_evaluation": not (set(ids) & ev),
              "order_is_task2c4_order": ids == [t for t in dev if t in set(ids)]}
    recs = [{"turn_id": r["turn_id"], "source": r["source"], "gold_problem_id": r["gold_problem_id"],
             "conversation_id": r["conversation_id"], "nl4opt_split": r["nl4opt_split"], "nl4opt_line": r["nl4opt_line"],
             "gold_hash_id": r["gold_hash_id"], "answer_sha256": lib4.sha256_text(r["user_answer"]),
             "original_task2c4_labels": {k: r[k] for k in ("content_type", "mapping_status", "correctness_status",
                                                           "intervention_eligibility", "rationale")}} for r in und]
    dump("undetermined_cohort_manifest.json", {
        "about": "Frozen cohort: every Task 2C-4 DEVELOPMENT answer whose correctness_status is UNDETERMINED. No "
                 "resampling or replacement; original labels are copied verbatim and never modified.",
        "source_file": str(PATHS["adjudications"]), "source_sha256": lib4.sha256_file(PATHS["adjudications"]),
        "n": len(recs), "checks": checks, "turn_ids_sha256": lib4.sha256_text("\n".join(ids)), "records": recs})
    return und, checks


# --------------------------------------------------------------------------------------------- 2. context
def build_context(und, cands, ctxs):
    gem, _, gpt = BA.load_dialogues()
    out, pre_by = [], {}
    for r in und:
        c = cands[r["turn_id"]]
        pre, n_later = prefix(c, gem, gpt)
        pre_by[r["turn_id"]] = pre
        ctx = ctxs[r["turn_id"]]
        tgt = pre[-1]
        if tgt["answer"] != c["user_answer"]:
            raise DecisionError(f"{r['turn_id']}: canonical target text differs from inventory")
        out.append({
            "turn_id": r["turn_id"], "target_client_turn": tgt["k"], "target_message_index": tgt["message_index"],
            "prefix": [{"client_turn": t["k"], "message_index": t["message_index"], "agent_question": t["question"],
                        "user_answer": t["answer"],
                        "provenance_only": {"injection_tag": t["injection_tag"], "validator_verdict": t["validator_verdict"]}}
                       for t in pre],
            "prefix_ends_at_target": pre[-1]["message_index"] == c["message_index"],
            "n_later_client_turns_not_used": n_later,
            "immediate_question": tgt["question"], "target_answer": tgt["answer"],
            "official_statement": ctx["rec"]["document"],
            "gold_ir": {"vars": ctx["rec"].get("vars"), "objective": ctx["rec"]["obj_declaration"],
                        "constraints": ctx["rec"]["const_declarations"]},
            "gold_occurrence_index": [{"occ_id": o.occ_id, "raw": o.raw} for o in ctx["occ"]],
            "existing_annotations_provenance_only": r["existing_annotations_not_used_as_truth"],
            "deterministic_features": features(tgt["answer"], tgt["question"]),
            "earlier_turn_count": len(pre) - 1})
    (HERE / "full_context_reconstruction.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    return {x["turn_id"]: x for x in out}, pre_by


# --------------------------------------------------------------------------------------------- 3. readjudication
DEFAULTS = {"secondary_reasons": [], "context_evidence": [], "context_decisive": False, "claims": [],
            "new_correctness": "REMAINS_UNDETERMINED", "new_eligibility": "NOT_ELIGIBLE", "change_cause": "NONE",
            "potential_error_present": False, "noneligible_category": None, "gold_conflict": None,
            "requires_human_review": False, "review_reasons": [], "source_note": None,
            "math_content": {"explicit_claim": False, "context_recoverable": False, "elements": [], "relevant": False}}


def readjudicate(und, decisions, cands, ctxs, pre_by):
    by = {d["turn_id"]: d for d in decisions}
    ids = [r["turn_id"] for r in und]
    if set(by) != set(ids) or len(by) != len(decisions):
        raise DecisionError(f"decision set != cohort: missing {sorted(set(ids) - set(by))} extra {sorted(set(by) - set(ids))}")
    out = []
    for r in und:
        tid = r["turn_id"]
        d = {**DEFAULTS, **by[tid]}
        d.setdefault("original_reason", d["primary_reason"])
        for code in [d["primary_reason"], d["original_reason"], *d["secondary_reasons"]]:
            if code not in REASONS:
                raise DecisionError(f"{tid}: bad reason code {code}")
        if d["new_correctness"] not in NEW_CORRECTNESS or d["new_eligibility"] not in NEW_ELIGIBILITY \
                or d["change_cause"] not in CHANGE_CAUSES:
            raise DecisionError(f"{tid}: label outside vocabulary")
        pre = pre_by[tid]
        check_context_evidence(d["context_evidence"], pre, pre[-1]["k"])
        ev = []
        for cl in d["claims"]:
            try:
                ev.append(evaluate(cl, r["user_answer"], pre[-1]["question"] or "", ctxs[tid], pre))
            except DecisionError as e:
                raise DecisionError(f"{tid} {cl['claim_id']}: {e}") from None
        comp = [x["consistent_with_gold"] for x in ev if x.get("consistent_with_gold") is not None]
        nc = d["new_correctness"]
        ok = {"CONTEXT_VERIFIED_CORRECT": bool(comp) and all(comp),
              "CONTEXT_VERIFIED_INCORRECT": bool(comp) and not any(comp),
              "CONTEXT_PARTIALLY_INCORRECT": any(comp) and not all(comp),
              "REMAINS_UNDETERMINED": True}[nc]
        if not ok:
            raise DecisionError(f"{tid}: {nc} disagrees with mechanical claim checks {comp}")
        if (nc == "REMAINS_UNDETERMINED") != (d["change_cause"] == "NONE"):
            raise DecisionError(f"{tid}: change_cause must be NONE iff the label is unchanged")
        if (d["change_cause"] == "EARLIER_CONTEXT") != bool(d["context_decisive"]):
            raise DecisionError(f"{tid}: EARLIER_CONTEXT attribution requires (and is required by) decisive context")
        if d["context_decisive"] and not d["context_evidence"]:
            raise DecisionError(f"{tid}: decisive context without cited earlier turns")
        incorrect = nc in ("CONTEXT_VERIFIED_INCORRECT", "CONTEXT_PARTIALLY_INCORRECT")
        el = d["new_eligibility"]
        if el in ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL",
                  "POTENTIALLY_ELIGIBLE_NEEDS_HUMAN_REVIEW"):
            bad = [x for x in ev if x["kind"] in ("value", "number_word", "sense") and x["consistent_with_gold"] is False]
            if not incorrect or not bad or any(x.get("stated_hedged") or not x.get("cites_all_occurrences") for x in bad) \
                    or any(x.get("internally_contradictory") for x in ev) or d["noneligible_category"] is not None:
                raise DecisionError(f"{tid}: intervention eligibility needs an unhedged, all-occurrence incorrect value/sense claim")
            if el == "ELIGIBLE_SINGLE_PARAMETER" and len(bad) != 1:
                raise DecisionError(f"{tid}: single-parameter eligibility needs exactly one incorrect claim")
        if incorrect and el == "NOT_ELIGIBLE" and d["noneligible_category"] not in NONELIGIBLE_CATEGORIES:
            raise DecisionError(f"{tid}: newly incorrect but not eligible needs a non-eligibility category")
        if not incorrect and d["noneligible_category"] is not None:
            raise DecisionError(f"{tid}: non-eligibility category only for incorrect answers")
        if el == "UNRESOLVED" and nc != "REMAINS_UNDETERMINED":
            raise DecisionError(f"{tid}: UNRESOLVED eligibility only for undetermined answers")
        changed = nc != "REMAINS_UNDETERMINED"   # correctness classification changed (eligibility vocabularies differ)
        review = bool(d["requires_human_review"]) or nc != "REMAINS_UNDETERMINED" or el != "NOT_ELIGIBLE"
        out.append({
            "turn_id": tid, "original_task2c4": {k: r[k] for k in ("content_type", "mapping_status", "correctness_status",
                                                                  "intervention_eligibility", "rationale")},
            "original_reason_immediate_context": d["original_reason"],
            "full_context_primary_reason": d["primary_reason"], "full_context_secondary_reasons": d["secondary_reasons"],
            "context_evidence": d["context_evidence"], "earlier_context_decisive": d["context_decisive"],
            "math_content": d["math_content"], "claims": ev,
            "potential_error_present": d["potential_error_present"] or incorrect,
            "new_correctness_provisional": nc, "new_intervention_eligibility_provisional": el,
            "classification_changed": changed, "change_cause": d["change_cause"],
            "noneligible_category": d["noneligible_category"],
            "noneligible_category_label": NONELIGIBLE_CATEGORIES.get(d["noneligible_category"]),
            "gold_ir_conflict": d["gold_conflict"], "source_note": d["source_note"],
            "rationale": d["rationale"], "requires_human_review": review, "review_reasons": d["review_reasons"],
            "provenance": PROVENANCE, "human_review_status": "NOT_REVIEWED", "protocol_d1_d7": "PENDING; not applied"})
    return out


# --------------------------------------------------------------------------------------------- 4. analyses
def pct(k, n):
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None}


def build_analyses(ra, adj, ctxr, cands, plan):
    n = len(ra)
    C = collections.Counter
    reasons = {
        "taxonomy": REASONS,
        "original_primary_immediate_context": dict(sorted(C(x["original_reason_immediate_context"] for x in ra).items())),
        "full_context_primary": dict(sorted(C(x["full_context_primary_reason"] for x in ra).items())),
        "full_context_secondary_mentions": dict(sorted(C(s for x in ra for s in x["full_context_secondary_reasons"]).items())),
        "primary_by_potential_error": {k: dict(C(str(x["potential_error_present"]) for x in ra if x["full_context_primary_reason"] == k))
                                       for k in sorted({x["full_context_primary_reason"] for x in ra})},
        "note": "Reason codes are provisional AI-analyst assignments made after reading each answer in full context, "
                "with mechanical support (deterministic features in full_context_reconstruction.jsonl). Reason for "
                "uncertainty is recorded separately from potential_error_present."}
    dump("uncertainty_reason_analysis.json", reasons)

    nc = C(x["new_correctness_provisional"] for x in ra)
    ne = C(x["new_intervention_eligibility_provisional"] for x in ra)
    ctx_resolved = [x["turn_id"] for x in ra if x["change_cause"] == "EARLIER_CONTEXT"]
    summary = {
        "about": "Provisional AI-analyst contextual re-adjudication of the 77 UNDETERMINED answers (denominator 77). "
                 "Original Task 2C-4 labels are untouched. No extrapolation beyond this cohort.",
        "n": n,
        "M1_remaining_undetermined": pct(nc["REMAINS_UNDETERMINED"], n),
        "M2_newly_correct": pct(nc["CONTEXT_VERIFIED_CORRECT"], n),
        "M3_newly_incorrect": pct(nc["CONTEXT_VERIFIED_INCORRECT"], n),
        "M4_newly_partially_incorrect": pct(nc["CONTEXT_PARTIALLY_INCORRECT"], n),
        "M5_genuinely_context_resolved": {**pct(len(ctx_resolved), n), "ids": ctx_resolved},
        "M6_new_eligible_single_parameter": ne["ELIGIBLE_SINGLE_PARAMETER"],
        "M7_new_objective_sense": ne["ELIGIBLE_OBJECTIVE_SENSE"],
        "M8_new_multi_parameter": ne["MULTI_PARAMETER_REQUIRES_PROTOCOL"],
        "M9_requires_human_review": pct(sum(x["requires_human_review"] for x in ra), n),
        "M10_gold_ir_or_source_alignment_problems": pct(sum(x["change_cause"] == "GOLD_IR_OR_SOURCE_INCONSISTENCY"
                                                            or x["gold_ir_conflict"] is not None
                                                            or "U10" in [x["full_context_primary_reason"], *x["full_context_secondary_reasons"]]
                                                            for x in ra), n),
        "change_cause": dict(C(x["change_cause"] for x in ra)),
        "new_correctness": dict(nc), "new_eligibility": dict(ne),
        "potential_error_present": pct(sum(x["potential_error_present"] for x in ra), n),
        "unresolved_with_recoverable_math": [x["turn_id"] for x in ra if x["new_intervention_eligibility_provisional"] == "UNRESOLVED"],
        "source_notes": {x["turn_id"]: x["source_note"] for x in ra if x["source_note"]},
        "development_110_after_audit_scenario": {
            "note": "Descriptive only: combines untouched Task 2C-4 labels for the other 33 with this audit layer for the 77.",
            "determinate": 33 + (n - nc["REMAINS_UNDETERMINED"]), "undetermined": nc["REMAINS_UNDETERMINED"], "of": 110,
            "intervention_eligible_unchanged": sum(r["intervention_eligibility"] in ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE") for r in adj)},
    }
    dump("contextual_readjudication_summary.json", summary)

    trans = C((x["original_task2c4"]["content_type"], x["new_correctness_provisional"]) for x in ra)
    dump("context_effect_comparison.json", {
        "about": "Immediate-context (Task 2C-4) vs full-context (Task 2C-4A) adjudication, per answer.",
        "transitions_content_type_to_new_correctness": {f"{a} -> {b}": v for (a, b), v in sorted(trans.items())},
        "reason_changed": sum(x["original_reason_immediate_context"] != x["full_context_primary_reason"] for x in ra),
        "earlier_turns_decisive": ctx_resolved,
        "earlier_turns_cited_not_decisive": [x["turn_id"] for x in ra if x["context_evidence"] and not x["earlier_context_decisive"]],
        "changed_by_rule_refinement": [x["turn_id"] for x in ra if x["change_cause"] == "RULE_REFINEMENT"],
        "changed_by_gold_or_source_issue": [x["turn_id"] for x in ra if x["change_cause"] == "GOLD_IR_OR_SOURCE_INCONSISTENCY"],
        "rows": [{"turn_id": x["turn_id"], "original_label": x["original_task2c4"]["correctness_status"],
                  "original_reason": x["original_reason_immediate_context"],
                  "full_context_reason": x["full_context_primary_reason"],
                  "earlier_turns_decisive": x["earlier_context_decisive"],
                  "cited_earlier_turns": [e["turn"] for e in x["context_evidence"]],
                  "new_correctness": x["new_correctness_provisional"],
                  "new_eligibility": x["new_intervention_eligibility_provisional"],
                  "changed_because_of_context": x["change_cause"] == "EARLIER_CONTEXT",
                  "changed_because_of_rule_refinement": x["change_cause"] == "RULE_REFINEMENT",
                  "changed_because_of_gold_or_source": x["change_cause"] == "GOLD_IR_OR_SOURCE_INCONSISTENCY"} for x in ra]})

    # ---- sampling diagnostics (77 vs 33), descriptive
    und = {x["turn_id"] for x in ra}
    gem, _, gpt = BA.load_dialogues()
    rows = []
    for r in adj:
        c = cands[r["turn_id"]]
        f = features(c["user_answer"], c["agent_question"])
        rows.append({"group": "UNDETERMINED_77" if r["turn_id"] in und else "OTHER_33",
                     "discovery": "+".join(sorted(c["discovery_signals"])),
                     "injection_tag": str(c["annotation_provenance"]["injection_tag"]),
                     "validator": str(c["annotation_provenance"]["validator_verdict"]),
                     "source": c["source"], "split": c["gold_record"]["split"], "model_type": c["model_type"],
                     "screen_class": r["mechanical_screen"]["mappability_estimate"],
                     "question_type": f["question_type"], "content_type": r["content_type"],
                     "explicit_digits": f["has_digits"], "number_words": bool(f["number_words"]),
                     "verbal_negative": f["verbal_negative"], "reference_words": bool(f["reference_words"]),
                     "words": f["n_words"], "turn_id": r["turn_id"]})

    def tab(key):
        t = collections.defaultdict(C)
        for x in rows:
            t[x[key]][x["group"]] += 1
        return {k: {"UNDETERMINED_77": v["UNDETERMINED_77"], "OTHER_33": v["OTHER_33"]} for k, v in sorted(t.items())}

    def med(g):
        w = sorted(x["words"] for x in rows if x["group"] == g)
        return w[len(w) // 2]

    digit_free_numberword = [x["turn_id"] for x in rows if x["number_words"] and not x["explicit_digits"]]
    diag = {"about": "Descriptive comparison of the 77 UNDETERMINED vs the other 33 DEVELOPMENT answers on frozen "
                     "Task 2C-3 metadata and deterministic text features. Injection tags and validator verdicts are "
                     "descriptive variables only. No resampling or redesign.",
            **{f"by_{k}": tab(k) for k in ("discovery", "injection_tag", "validator", "source", "split", "model_type",
                                           "screen_class", "question_type", "content_type", "explicit_digits",
                                           "number_words", "verbal_negative", "reference_words")},
            "answer_words_median": {"UNDETERMINED_77": med("UNDETERMINED_77"), "OTHER_33": med("OTHER_33")},
            "strata_design": _strata_design(plan),
            "digit_free_number_word_answers_all_110": digit_free_numberword,
            "verbal_negative_answers_all_110": [x["turn_id"] for x in rows if x["verbal_negative"]],
            "context_dependent_reference_in_77": [x for x in (y["turn_id"] for y in ra if y["context_evidence"])]}
    dump("sampling_diagnostics.json", diag)
    return summary, diag


def _strata_design(plan):
    s = plan["strata"]["DEVELOPMENT"]
    by_class = collections.Counter()
    sel_class = collections.Counter()
    for k, v in s.items():
        cls = k.split("|")[3]
        by_class[cls] += v["frame"]
        sel_class[cls] += v["selected"]
    return {"frame_by_mechanical_class": dict(by_class), "selected_by_mechanical_class": dict(sel_class),
            "note": "Quota min 2 per stratum and the NO_MODEL_CONTENT cap of 2 mean small strata are sampled at high rates."}


def build_noneligible(ra):
    items = [x for x in ra if x["new_correctness_provisional"] in ("CONTEXT_VERIFIED_INCORRECT", "CONTEXT_PARTIALLY_INCORRECT")]
    dump("noneligible_error_analysis.json", {
        "about": "Newly incorrect / partially incorrect answers that are not intervention-eligible, with the precise "
                 "reason. A non-mappable error is not thereby harmless; it is outside the parameter-patch experiment.",
        "categories": NONELIGIBLE_CATEGORIES,
        "counts": {str(k): sum(x["noneligible_category"] == k for x in items) for k in NONELIGIBLE_CATEGORIES},
        "items": [{"turn_id": x["turn_id"], "new_correctness": x["new_correctness_provisional"],
                   "category": x["noneligible_category"], "category_label": x["noneligible_category_label"],
                   "why_not_eligible": x["rationale"],
                   "claims": [{k: c.get(k) for k in ("claim_id", "kind", "stated_raw", "consistent_with_gold")} for c in x["claims"]]}
                  for x in items]})
    (HERE / "new_intervention_candidates.jsonl").write_text("".join(
        json.dumps({"turn_id": x["turn_id"], "eligibility": x["new_intervention_eligibility_provisional"],
                    "claims": x["claims"]}, ensure_ascii=False, default=str) + "\n"
        for x in ra if x["new_intervention_eligibility_provisional"] in
        ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL",
         "POTENTIALLY_ELIGIBLE_NEEDS_HUMAN_REVIEW")))
    return items


# --------------------------------------------------------------------------------------------- 5. review
def build_review(ra, ctxr):
    old = json.loads(PATHS["package_2c4"].read_text())
    old_ids = {it["turn_id"]: it["review_item_id"] for it in old["items"]}
    scope = {}
    for x in ra:
        nc, el = x["new_correctness_provisional"], x["new_intervention_eligibility_provisional"]
        if nc in ("CONTEXT_VERIFIED_INCORRECT", "CONTEXT_PARTIALLY_INCORRECT"):
            scope[x["turn_id"]] = "NEW_INCORRECT_OR_PARTIAL"
        elif el not in ("NOT_ELIGIBLE", "UNRESOLVED"):
            scope[x["turn_id"]] = "NEW_ELIGIBLE"
        elif x["classification_changed"]:
            scope[x["turn_id"]] = "CLASSIFICATION_CHANGED"
        elif el == "UNRESOLVED":
            scope[x["turn_id"]] = "UNRESOLVED_RECOVERABLE_MATH"
    nonpar = sorted((x for x in ra if x["turn_id"] not in scope and x["full_context_primary_reason"] in ("U1", "U2", "U3")),
                    key=lambda x: hk("control", x["turn_id"]))[:N_CONTROLS]
    for x in nonpar:
        scope[x["turn_id"]] = "CONTROL_NON_PARAMETRIC"
    items = []
    for tid, sc in scope.items():
        c = ctxr[tid]
        items.append({"review_item_id": "RC-" + hk("item", tid)[:8], "turn_id": tid, "scope": sc,
                      "overlaps_task2c4_review_item": old_ids.get(tid),
                      "prior_dialogue_for_review": [{"client_turn": p["client_turn"], "agent": p["agent_question"],
                                                     "user": lib4.review_text(p["user_answer"])} for p in c["prefix"][:-1]],
                      "immediate_question": c["immediate_question"], "target_answer_for_review": lib4.review_text(c["target_answer"]),
                      "official_statement": c["official_statement"], "gold_ir": c["gold_ir"],
                      "gold_occurrence_index": c["gold_occurrence_index"],
                      "hidden_ai_assessment": next({k: x[k] for k in ("new_correctness_provisional", "new_intervention_eligibility_provisional",
                                                                       "full_context_primary_reason", "claims", "rationale")}
                                                   for x in ra if x["turn_id"] == tid)})
    items.sort(key=lambda it: it["review_item_id"])
    pkg = {"about": "Task 2C-4A blind human-review addendum. Templates omit hidden_ai_assessment, scope and overlap fields; "
                    "user turns are shown with trailing generator tags removed; only turns up to the target are shown.",
           "scope_counts": dict(collections.Counter(it["scope"] for it in items)), "n_items": len(items),
           "overlap_with_task2c4_package": {it["turn_id"]: it["overlaps_task2c4_review_item"] for it in items if it["overlaps_task2c4_review_item"]},
           "control_rule": f"items with primary reason U1/U2/U3 not otherwise in scope, ordered by sha256('{SEED4A}|control|<turn_id>'), first {N_CONTROLS}",
           "items": items, "human_decisions": None, "agreement_statistics": None}
    dump("human_review_addendum.json", pkg)
    for rv in ("A", "B"):
        with open(HERE / f"reviewer_{rv}_context_template.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["review_item_id", "turn_id", "prior_dialogue", "immediate_question", "target_answer",
                        "official_statement", "gold_ir_json", "gold_occurrence_index"] + REVIEW_DECISION_COLUMNS)
            for it in sorted(items, key=lambda it: hk("order", rv, it["review_item_id"])):
                prior = "\n".join(f"[c{p['client_turn']}] AGENT: {p['agent']}\n[c{p['client_turn']}] USER: {p['user']}"
                                  for p in it["prior_dialogue_for_review"])
                w.writerow([it["review_item_id"], it["turn_id"], prior, it["immediate_question"], it["target_answer_for_review"],
                            it["official_statement"], json.dumps(it["gold_ir"], ensure_ascii=False),
                            "; ".join(f"{o['occ_id']}={o['raw']}" for o in it["gold_occurrence_index"])]
                           + [""] * len(REVIEW_DECISION_COLUMNS))
    return pkg


def main() -> int:
    adj = load_jsonl(PATHS["adjudications"])
    plan = lib4.load_plan()
    cands = lib4.load_inventory()
    und, checks = build_cohort(adj, plan)
    if not all(checks.values()):
        print("COHORT CHECK FAILED", checks)
        return 1
    ctxs = lib4.contexts(cands, [r["turn_id"] for r in und])
    ctxr, pre_by = build_context(und, cands, ctxs)
    decisions = json.loads(PATHS["audit_decisions"].read_text())["decisions"]
    ra = readjudicate(und, decisions, cands, ctxs, pre_by)
    (HERE / "contextual_readjudications.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in ra))
    summary, _ = build_analyses(ra, adj, ctxr, cands, plan)
    build_noneligible(ra)
    pkg = build_review(ra, ctxr)
    print(json.dumps({k: summary[k] for k in ("M1_remaining_undetermined", "M2_newly_correct", "M3_newly_incorrect",
                                              "M4_newly_partially_incorrect", "M5_genuinely_context_resolved",
                                              "M9_requires_human_review")}, default=str))
    print("review items", pkg["scope_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
