#!/usr/bin/env python3
"""Task 2C-6 builder: partition integrity (metadata only), development error re-assessment layer, intervention
funnel, and the consolidated blind human-review set. Reads only authorised DEVELOPMENT/PILOT content.

Run: python3 -I -B build_detector_validation.py && python3 -I -B build_task2c6.py
"""

from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import injection_detector_v3 as D  # noqa: E402
from lib6 import (CM, IJCAI, ML, T2C5, authorised_conversations, hk, inventory, lib4, lib5, load_authorised_turns,  # noqa: E402
                  load_jsonl, sha, turn_id)
from domain_overrides import load_overrides  # noqa: E402

CORR = ["MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT", "NONMATHEMATICAL_ERROR", "INJECTION_NOT_REALIZED", "UNDETERMINED"]
ELIG = ["SINGLE_PARAMETER", "OBJECTIVE_SENSE", "MULTI_PARAMETER_PENDING_PROTOCOL", "STRUCTURAL_PENDING_PROTOCOL", "NOT_ELIGIBLE", "UNRESOLVED"]
STRATA = ["PRIMARY", "STRESS_TEST", "EXCLUDED", "PENDING_HUMAN_REVIEW"]
CORR_MAP = {"VERIFIED_MATHEMATICAL_ERROR": "MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT": "PARTIALLY_INCORRECT",
            "VERIFIED_NONMATHEMATICAL_ERROR": "NONMATHEMATICAL_ERROR", "INJECTION_NOT_REALIZED": "INJECTION_NOT_REALIZED",
            "UNDETERMINED": "UNDETERMINED"}
ELIG_MAP = {"ELIGIBLE_SINGLE_PARAMETER": "SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE": "OBJECTIVE_SENSE",
            "MULTI_PARAMETER_REQUIRES_PROTOCOL": "MULTI_PARAMETER_PENDING_PROTOCOL", "NOT_ELIGIBLE_STRUCTURAL": "STRUCTURAL_PENDING_PROTOCOL",
            "NOT_ELIGIBLE_GOLD_IR_UNAVAILABLE": "UNRESOLVED"}
LABELS = ["INCONSISTENT", "EXAGGERATED", "CONFUSION", "NON-SEQUITUR", "INCOMPLETE", "TOO MUCH INFORMATION", "DISTRACTION"]
DECISION_COLS = ["reviewer_code", "review_date", "decision_correctness", "decision_error_type", "decision_mapped_occurrence_ids",
                 "decision_stated_value", "decision_intervention_eligibility", "decision_hedge_contradiction_extreme_or_none",
                 "decision_notes", "decision_confidence"]


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------------------------------------------ partition integrity
def partition_integrity(inv):
    convs = inv["conversations"]
    pilot = set(ML.PILOT)
    mism, probs = [], collections.defaultdict(set)
    for c in convs:
        g = c["gold_problem"]
        if g:
            is_pilot = g["split"] == "train" and g["line"] in pilot
            exp = lib5.frozen_partition(g["split"], g["hash_id"], is_pilot)
            if exp != c["partition"]:
                mism.append({"conversation_id": c["conversation_id"], "recorded": c["partition"], "recomputed": exp})
            probs[(g["split"], g["hash_id"])].add("DEVELOPMENT" if c["partition"] == "PILOT_DEVELOPMENT" else c["partition"])
        elif c["partition"] != "UNALIGNED":
            mism.append({"conversation_id": c["conversation_id"], "recorded": c["partition"], "recomputed": "UNALIGNED"})
    overlap = {f"{a}:{b}": sorted(v) for (a, b), v in probs.items() if len(v) > 1}
    auth = {c["conversation_id"] for c in convs if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    prior = {"task2c3_human_review_cases": [c["turn_id"] for c in json.loads((lib4.T2C3 / "human_review_cases.json").read_text())["cases"]],
             "task2c4_development_110": json.loads((lib4.T2C3 / "sampling_plan.json").read_text())["selected"]["DEVELOPMENT"],
             "task2c4a_cohort_77": [r["turn_id"] for r in load_jsonl(IJCAI / "internal/step5b_task2c4a/contextual_readjudications.jsonl")],
             "task2c5_targets_281": [r["turn_id"] for r in load_jsonl(T2C5 / "development_injected_error_targets.jsonl")]}
    outside = {k: sorted(t for t in v if t.rsplit(":", 1)[0] not in auth) for k, v in prior.items()}
    ev = [c for c in convs if c["partition"] == "EVALUATION"]
    un = [c for c in convs if c["partition"] == "UNALIGNED"]
    seal = json.loads((T2C5 / "evaluation_seal_manifest.json").read_text())
    ev188 = {r["turn_id"] for r in seal["records"]}
    out = {
        "about": "Metadata-only partition integrity check (Task 2C-6). No EVALUATION or UNALIGNED answer text was opened.",
        "partition_definition": "frozen Task 2C-3 rule: sha256('step5b-task2c3-v1|partition|split|hash_id')[:8]/0xFFFFFFFF < 0.25 -> DEVELOPMENT; 13 pilot problems -> PILOT_DEVELOPMENT; no aligned problem -> UNALIGNED",
        "recomputed_vs_recorded_mismatches": mism,
        "problem_level_overlap": overlap,
        "conversations_by_partition": dict(collections.Counter(c["partition"] for c in convs)),
        "content_access": {"authorised": len(auth), "sealed": len(convs) - len(auth)},
        "prior_content_level_work_outside_authorised_set": outside,
        "evaluation": {"n_conversations": len(ev),
                       "annotated_targets_v1": sum(len(c["injection_annotations"]) for c in ev),
                       "in_frozen_188": sum(a["turn_id"] in ev188 for c in ev for a in c["injection_annotations"]),
                       "outside_188": sum(a["turn_id"] not in ev188 for c in ev for a in c["injection_annotations"]),
                       "frozen_188_not_injection_annotated": sum(not r["is_injection_annotated"] for r in seal["records"]),
                       "zero_annotation_conversations_v1": sum(c["annotation_status"] == "NO_IDENTIFIABLE_TARGET" for c in ev),
                       "multiple_annotation_conversations_v1": [c["conversation_id"] for c in ev if c["annotation_status"] == "MULTIPLE"],
                       "conversation_ids": [c["conversation_id"] for c in ev]},
        "unaligned": {"n_conversations": len(un), "annotated_targets_v1": sum(len(c["injection_annotations"]) for c in un),
                      "records": [{"conversation_id": c["conversation_id"], "alignment_tier": c["alignment_tier"],
                                   "n_annotations_v1": len(c["injection_annotations"]), "file_sha256": c["file_sha256"]} for c in un]},
        "hashes": {"archives": {k: v for k, v in CM.EXPECTED_SHA.items()},
                   "per_conversation_file_sha256": {c["conversation_id"]: c["file_sha256"] for c in convs},
                   "frozen_188_turn_ids_sha256": seal["turn_ids_sha256"]},
        "access_disclosures": [
            "Task 2C-3 error_candidate_inventory.jsonl (protected, created before the sealing policy) stores answer text for all 1,383 discovery candidates, including EVALUATION ones. Tasks 2C-5/2C-6 read only metadata fields and SHA-256 hashes from it.",
            "Task 2C-3/2C-5 loaders parsed every archive member into memory to build turn lists; no sealed text was printed, stored or inspected. Task 2C-6 uses an authorised-only loader (lib6.load_authorised_turns).",
            "Task 2C-5 read the GPT inject-meta lines (metadata, not answer text) for all 20 GPT files, including 15 sealed ones."],
    }
    dump("partition_integrity_v3.json", out)
    return out


# ------------------------------------------------------------------------------------------------ re-assessment
def reassess():
    adj = {r["turn_id"]: r for r in load_jsonl(T2C5 / "development_injected_target_adjudications.jsonl")}
    tg = {t["turn_id"]: t for t in load_jsonl(T2C5 / "development_injected_error_targets.jsonl")}
    dec = json.loads((HERE / "reassessment_decisions.json").read_text())
    inv = inventory()
    convs = {c["conversation_id"]: c for c in authorised_conversations(inv)}
    gold, ov = CM.load_gold_all(), load_overrides(CM.PATHS["overrides"])
    out = []
    for tid, r in adj.items():
        if r["category"] not in ("VERIFIED_MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT"):
            continue
        t = tg[tid]
        turns, gtext = load_authorised_turns(convs[r["conversation_id"]])
        tt = next(x for x in turns if x["k"] == t["target_client_turn"])
        anns = D.detect_in_answer(tt["answer"])
        meta = D.detect_gpt_metadata(gtext) if gtext else None
        ctx = lib5.target_context(t, gold, ov)
        params = [c for c in r["claims"] if c["kind"] in lib5.PARAM_KINDS]
        wrong = [c for c in params if c.get("consistent_with_gold") is False]
        nonnum = [c for c in r["claims"] if c["kind"] == "nonnumeric"]
        corr = CORR_MAP[r["category"]]
        if r["intervention_eligibility"] in ELIG_MAP:
            el = ELIG_MAP[r["intervention_eligibility"]]
        else:
            el = "NOT_ELIGIBLE"
        if r["joint_scenario_D1"] == "ELIGIBLE_ANSWER_LEVEL":
            stratum = r["analysis_stratum_D5"]
        else:
            stratum = "EXCLUDED"
        change = dec["proposed_changes"].get(tid)
        new = {"correctness": change.get("correctness", corr), "eligibility": change.get("eligibility", el),
               "stratum": change.get("stratum", stratum)} if change else {"correctness": corr, "eligibility": el, "stratum": stratum}
        if el == "STRUCTURAL_PENDING_PROTOCOL":
            mapping_unique = "NOT_APPLICABLE_STRUCTURAL"
        elif wrong and not nonnum and all(c.get("occurrences") or c["kind"] == "sense" for c in wrong):
            mapping_unique = True
        elif not params:
            mapping_unique = False
        else:
            mapping_unique = False
        flags = set(r["plausibility_flags"])
        magnitude = "EXTREME" if {"EXTREME_MAGNITUDE", "NEGATIVE_FOR_NONNEGATIVE", "UNREPRESENTABLE_VALUE"} & flags else ("REALISTIC" if wrong else "NO_VALUE")
        rec = {
            "turn_id": tid, "conversation_id": r["conversation_id"], "problem_id": r["problem_id"],
            "injection_label_selection_only": r["injection_label_used_only_to_select"],
            "checks": {"answer_text_matches_canonical": tt["answer"] == t["injected_answer_verbatim"],
                       "answer_sha256": sha(tt["answer"]),
                       "annotation_located_by_v3": [{"raw": a["raw"], "label": a["label"], "position": a["position"], "span": a["span"]} for a in anns],
                       "gpt_metadata_turns": (meta or {}).get("inject_meta") and [m["turn"] for m in meta["inject_meta"]],
                       "prefix_turns_before_target": t["target_client_turn"] - 1,
                       "later_turns_used": False,
                       "gold_alignment_tier": t["alignment_tier"], "gold_hash_id": t["gold_hash_id"],
                       "gold_ir_usable": ctx is not None},
            "claims_summary": [{k: c.get(k) for k in ("claim_id", "kind", "stated_raw", "consistent_with_gold", "stated_value_normalised",
                                                     "stated_sense", "occ_ids", "stated_hedged", "analyst_hedge", "internally_contradictory",
                                                     "representable", "cites_all_occurrences")} for c in r["claims"]],
            "error_claim_false": bool(wrong) or any(c.get("internally_contradictory") for c in r["claims"]) or None,
            "representable_mathematically": (bool(wrong) and all(c.get("representable", True) is not False for c in wrong)) if wrong else False,
            "mapping_unique": mapping_unique, "magnitude": magnitude,
            "task2c5": {"category": r["category"], "intervention_eligibility": r["intervention_eligibility"],
                        "joint_scenario_D1": r["joint_scenario_D1"], "analysis_stratum_D5": r["analysis_stratum_D5"]},
            "task2c6_proposed": new,
            "proposed_change": change is not None, "change_reason": (change or {}).get("reason"),
            "review_note": dec["review_notes"].get(tid),
            "status": "PROPOSED_AI_ANALYST_REASSESSMENT_NOT_APPLIED_TO_TASK2C5",
            "human_review_status": "NOT_REVIEWED"}
        for f in ("correctness", "eligibility", "stratum"):
            if new[f] not in {"correctness": CORR, "eligibility": ELIG, "stratum": STRATA}[f]:
                raise ValueError(f"{tid}: bad {f}")
        out.append(rec)
    (HERE / "development_error_reassessment.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in out))
    return out


# ------------------------------------------------------------------------------------------------ funnel
def funnel(reass, val):
    adj = load_jsonl(T2C5 / "development_injected_target_adjudications.jsonl")
    ra = {x["turn_id"]: x for x in reass}
    convs_auth = val["n_conversations"]
    with_target = sum(1 for r in val["per_conversation"] if r["status"] != "ZERO")

    def stage_counts(rows):
        math = [r for r in rows if r["turn_id"] in ra and ra[r["turn_id"]]["task2c6_proposed"]["correctness"] in ("MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT")]
        uniq = [r for r in math if ra[r["turn_id"]]["mapping_unique"] is True]
        v12 = [r for r in math if ra[r["turn_id"]]["task2c6_proposed"]["eligibility"] in ("SINGLE_PARAMETER", "OBJECTIVE_SENSE")]
        joint = [r for r in math if ra[r["turn_id"]]["task2c6_proposed"]["stratum"] in ("PRIMARY", "STRESS_TEST")]
        prim = [r for r in joint if ra[r["turn_id"]]["task2c6_proposed"]["stratum"] == "PRIMARY"]
        stress = [r for r in joint if ra[r["turn_id"]]["task2c6_proposed"]["stratum"] == "STRESS_TEST"]
        return {"inspected": len(rows),
                "nonmathematical_error": sum(r["category"] == "VERIFIED_NONMATHEMATICAL_ERROR" for r in rows),
                "injection_not_realized": sum(r["category"] == "INJECTION_NOT_REALIZED" for r in rows),
                "undetermined": sum(r["category"] == "UNDETERMINED" for r in rows) + sum(1 for r in rows if r["turn_id"] in ra and ra[r["turn_id"]]["task2c6_proposed"]["correctness"] == "UNDETERMINED"),
                "mathematical_or_partial": len(math), "unique_mapping": len(uniq), "v12_eligible": len(v12),
                "joint_D1_eligible": len(joint), "primary": len(prim), "stress_test": len(stress), "human_confirmed": 0}

    overall = stage_counts(adj)
    steps = [
        {"step": 1, "name": "authorised DEVELOPMENT/PILOT conversations", "n": convs_auth, "denominator": "authorised conversations"},
        {"step": 2, "name": "conversations with >=1 identified injection target (detector v3)", "n": with_target, "denominator": convs_auth},
        {"step": 3, "name": "injected answers inspected", "n": overall["inspected"], "denominator": f"{with_target} conversations (1 has 2 targets)"},
        {"step": 4, "name": "genuine mathematical errors (incl. partial; Task 2C-6 proposed layer)", "n": overall["mathematical_or_partial"], "denominator": overall["inspected"]},
        {"step": 5, "name": "errors with a unique mathematical mapping to Gold-IR occurrences", "n": overall["unique_mapping"], "denominator": overall["mathematical_or_partial"]},
        {"step": 6, "name": "v1.2-eligible single answer-level interventions", "n": overall["v12_eligible"], "denominator": overall["unique_mapping"]},
        {"step": 7, "name": "joint D1-scenario eligible interventions (pending D1)", "n": overall["joint_D1_eligible"], "denominator": overall["unique_mapping"]},
        {"step": 8, "name": "PRIMARY (pending D5)", "n": overall["primary"], "denominator": overall["joint_D1_eligible"]},
        {"step": 9, "name": "STRESS_TEST (pending D5)", "n": overall["stress_test"], "denominator": overall["joint_D1_eligible"]},
        {"step": 10, "name": "human-confirmed interventions", "n": 0, "denominator": overall["joint_D1_eligible"]},
    ]
    losses = collections.Counter()
    for x in reass:
        p = x["task2c6_proposed"]
        if p["correctness"] == "UNDETERMINED":
            losses["downgraded to UNDETERMINED in Task 2C-6"] += 1
        elif p["stratum"] in ("PRIMARY", "STRESS_TEST"):
            continue
        elif p["eligibility"] == "STRUCTURAL_PENDING_PROTOCOL":
            losses["structural change (no parameter patch; pending a structural class)"] += 1
        elif p["eligibility"] == "UNRESOLVED":
            losses["unresolved (unit conversion / Gold IR unavailable)"] += 1
        elif p["stratum"] == "PENDING_HUMAN_REVIEW":
            losses["pending human review (hedge question)"] += 1
        else:
            t5 = x["task2c5"]["intervention_eligibility"]
            losses[{"NOT_ELIGIBLE_CONTRADICTORY": "internally contradictory values (A1-4g)",
                     "NOT_ELIGIBLE_AMBIGUOUS": "hedged / ambiguous referent or unit (A1-4a/f)",
                     "NOT_ELIGIBLE_NO_VALUE": "no meaningful parameter value",
                     "MULTI_PARAMETER_REQUIRES_PROTOCOL": "multi-parameter with an unrepresentable or hedged component"}.get(t5, t5)] += 1
    by_label = {}
    for lab in sorted({r["injection_label_used_only_to_select"] for r in adj}):
        by_label[lab] = stage_counts([r for r in adj if r["injection_label_used_only_to_select"] == lab])
    out = {"about": "Evidence-based DEVELOPMENT funnel (authorised data only). Non-mathematical errors are reported as their own "
                    "outcome, not as failed interventions. Not representative of the corpus; no extrapolation.",
           "steps": steps, "overall": overall, "losses_among_mathematical_errors": dict(losses),
           "by_injection_label": by_label,
           "labels_observed": sorted(by_label),
           "zero_target_authorised_conversations": [r["conversation_id"] for r in val["per_conversation"] if r["status"] == "ZERO"],
           "note_untagged_apparent_injection": {"gemini:train:434": "c6 reads like a too-much-information injection but carries no annotation; NOT used as a target"}}
    dump("development_intervention_funnel.json", out)
    return out


# ------------------------------------------------------------------------------------------------ human review master
def review_master():
    pk = {
        "task2c3_pilot_cases": [(c["turn_id"], c["case_id"]) for c in json.loads((lib4.T2C3 / "human_review_cases.json").read_text())["cases"]],
        "task2c4_package": [(i["turn_id"], i["review_item_id"]) for i in json.loads((IJCAI / "internal/step5b_task2c4/human_review_package.json").read_text())["items"]],
        "task2c4a_addendum": [(i["turn_id"], i["review_item_id"]) for i in json.loads((IJCAI / "internal/step5b_task2c4a/human_review_addendum.json").read_text())["items"]],
        "task2c5_package": [(i["turn_id"], i["review_item_id"]) for i in json.loads((T2C5 / "human_review_package_2c5.json").read_text())["items"]],
    }
    targets5 = {t["turn_id"] for t in load_jsonl(T2C5 / "development_injected_error_targets.jsonl")}
    adj5 = {r["turn_id"]: r for r in load_jsonl(T2C5 / "development_injected_target_adjudications.jsonl")}
    union = collections.defaultdict(dict)
    for pkg, items in pk.items():
        for tid, rid in items:
            union[tid][pkg] = rid
    inv = inventory()
    convs = {c["conversation_id"]: c for c in authorised_conversations(inv)}
    gold = CM.load_gold_all()
    ov = load_overrides(CM.PATHS["overrides"])
    items, rows = [], []
    for tid in sorted(union):
        conv = tid.rsplit(":", 1)[0]
        c = convs[conv]                       # raises if a review item were sealed
        turns, _ = load_authorised_turns(c)
        tgt = next(t for t in turns if turn_id(conv, t) == tid)
        prior = [t for t in turns if t["k"] < tgt["k"]]
        g = c["gold_problem"]
        h, rec = gold[(g["split"], g["line"])]
        ctx = CM.record_context(g["split"], g["line"], h, rec, ov)
        rid = "RV6-" + hk("item", tid)[:8]
        items.append({"review_item_id": rid, "turn_id": tid, "in_packages": union[tid],
                      "is_injection_target": tid in targets5,
                      "priority": "P1_INJECTION_TARGET" if tid in targets5 else "P2_SCREEN_AUDIT_NON_TARGET",
                      "task2c5_category": adj5.get(tid, {}).get("category"), "duplicate_across_packages": len(union[tid]) > 1})

        def clean(text):
            return D.strip_annotations(text, D.detect_in_answer(text))
        rows.append([rid, tid,
                     "\n".join(f"[c{t['k']}] AGENT: {t['question']}\n[c{t['k']}] USER: {clean(t['answer'])}" for t in prior),
                     tgt["question"], clean(tgt["answer"]), rec["document"],
                     json.dumps({"objective": rec["obj_declaration"], "constraints": rec["const_declarations"]}, ensure_ascii=False),
                     "; ".join(f"{o.occ_id}={o.raw}" for o in ctx.get("occ", []))])
    header = ["review_item_id", "turn_id", "prior_dialogue_up_to_target", "immediate_agent_question", "target_answer",
              "official_problem_statement", "gold_ir_REFERENCE_ONLY_not_available_to_dialogue_agent",
              "gold_ir_occurrence_ids_REFERENCE_ONLY"]
    for rv in ("A", "B"):
        with open(HERE / f"consolidated_reviewer_{rv}_template.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header + DECISION_COLS)
            for row in sorted(rows, key=lambda r: hk("order", rv, r[0])):
                w.writerow(row + [""] * len(DECISION_COLS))
    with open(HERE / "adjudication_form_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_item_id", "turn_id", "merge_status_from_merge_script", "adjudicator_code", "adjudication_date",
                    "final_correctness", "final_error_type", "final_mapped_occurrence_ids", "final_stated_value",
                    "final_intervention_eligibility", "final_hedge_contradiction_extreme_or_none", "adjudicator_rationale"])
        for it in sorted(items, key=lambda x: x["review_item_id"]):
            w.writerow([it["review_item_id"], it["turn_id"]] + [""] * 10)
    # readiness audit of the Task 2C-5 package (does not modify it)
    t5 = list(csv.DictReader(open(T2C5 / "reviewer_A_2c5_template.csv", newline="")))
    t5b = list(csv.DictReader(open(T2C5 / "reviewer_B_2c5_template.csv", newline="")))
    pkg5 = json.loads((T2C5 / "human_review_package_2c5.json").read_text())
    math_ids = {tid for tid, r in adj5.items() if r["category"] in ("VERIFIED_MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT")}
    amb_ids = {tid for tid, r in adj5.items() if r["category"] == "UNDETERMINED" or r["intervention_eligibility"] in ("NOT_ELIGIBLE_AMBIGUOUS", "MULTI_PARAMETER_REQUIRES_PROTOCOL")}
    in5 = {i["turn_id"] for i in pkg5["items"]}

    def annotations_in(rows_, fields):
        return [(r["turn_id"], f) for r in rows_ for f in fields if D.detect_in_answer(r.get(f) or "")]
    readiness = {
        "every_math_candidate_included": math_ids <= in5,
        "every_ambiguous_mapping_included": amb_ids <= in5,
        "annotations_hidden_task2c5_templates": not annotations_in(t5 + t5b, ["prior_dialogue", "target_answer"]),
        "annotation_hits_task2c5": annotations_in(t5 + t5b, ["prior_dialogue", "target_answer"]),
        "validator_predictions_hidden": not any("validator" in json.dumps(r).lower() for r in t5),
        "ai_labels_hidden": not any(tok in json.dumps(t5) for tok in ("VERIFIED_", "ELIGIBLE_", "INJECTION_NOT_REALIZED")),
        "prior_dialogue_present": all("prior_dialogue" in r for r in t5),
        "statement_present": all(r.get("official_statement") for r in t5),
        "gold_ir_labelled_reference_only": False,
        "reviewer_forms_independent": [r["review_item_id"] for r in t5] != [r["review_item_id"] for r in t5b],
        "adjudication_form_exists": False,
        "cross_referenced_with_task2c4_and_2c4a": True, "cross_referenced_with_task2c3_pilot": False,
    }
    cons = list(csv.DictReader(open(HERE / "consolidated_reviewer_A_template.csv", newline="")))
    cons_b = list(csv.DictReader(open(HERE / "consolidated_reviewer_B_template.csv", newline="")))
    cons_check = {"annotations_hidden": not annotations_in(cons + cons_b, ["prior_dialogue_up_to_target", "target_answer"]),
                  "annotation_hits": annotations_in(cons + cons_b, ["prior_dialogue_up_to_target", "target_answer"]),
                  "no_ai_labels_or_validator": not any(tok in json.dumps(cons) for tok in ("VERIFIED_", "ELIGIBLE_", "INJECTION_NOT_REALIZED", "validator", "P1_", "P2_")),
                  "decision_cells_blank": all(not (r.get(c) or "").strip() for r in cons + cons_b for c in DECISION_COLS),
                  "independent_orders": [r["review_item_id"] for r in cons] != [r["review_item_id"] for r in cons_b]}
    man = {"about": "Master manifest of all human-review items prepared in Tasks 2C-3, 2C-4, 2C-4A and 2C-5, deduplicated by "
                    "turn. The consolidated templates in this directory replace per-package review to avoid duplicate work. "
                    "No human decision exists.",
           "n_package_items": {k: len(v) for k, v in pk.items()}, "n_unique_items": len(items),
           "n_duplicates_removed": sum(len(v) for v in pk.values()) - len(items),
           "priority_counts": dict(collections.Counter(i["priority"] for i in items)),
           "task2c5_readiness_audit": readiness, "consolidated_templates_check": cons_check,
           "items": items, "human_decisions": None, "agreement_statistics": None}
    dump("human_review_master_manifest.json", man)
    return man


def main():
    inv = inventory()
    pi = partition_integrity(inv)
    reass = reassess()
    val = json.loads((HERE / "injection_detector_validation.json").read_text())
    fun = funnel(reass, val)
    man = review_master()
    print(json.dumps({"mismatch": len(pi["recomputed_vs_recorded_mismatches"]), "overlap": len(pi["problem_level_overlap"]),
                      "outside_auth": {k: len(v) for k, v in pi["prior_content_level_work_outside_authorised_set"].items()},
                      "eval": {k: v for k, v in pi["evaluation"].items() if k != "conversation_ids"},
                      "unaligned": {k: v for k, v in pi["unaligned"].items() if k != "records"},
                      "reass": len(reass), "changes": sum(x["proposed_change"] for x in reass),
                      "funnel": fun["steps"], "losses": fun["losses_among_mathematical_errors"],
                      "review": {k: man[k] for k in ("n_package_items", "n_unique_items", "n_duplicates_removed", "priority_counts")},
                      "readiness": man["task2c5_readiness_audit"], "cons": man["consolidated_templates_check"]}, indent=0, default=str))


if __name__ == "__main__":
    main()
