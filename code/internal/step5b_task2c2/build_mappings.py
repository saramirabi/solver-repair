#!/usr/bin/env python3
"""Step 5B Task 2C-2 — build verified answer-to-Gold-IR mapping records (read-only on all sources).

Inputs : canonical zips (sha-verified), official train.jsonl, Step 4 converter + approved overrides (read-only),
         Task 2C-1 candidate_answer_turns.jsonl (historical, unchanged), adjudication_decisions.json (analyst).
Outputs: answer_parameter_mappings.jsonl, injected_error_adjudication.json, mapping_controls.json,
         manual_review_queue.json, mapping_validation_results.json (written by validate_mappings.py).

  python3 -I internal/step5b_task2c2/build_mappings.py && python3 -I internal/step5b_task2c2/validate_mappings.py
"""

from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mapping_lib import (DEFAULT_PATHS, PILOT, extract_quantities, frac, load_turns, problem_context,  # noqa: E402
                         sha256, source_answer_text, stated_sense, verify_sources)
from select_controls import PER_STRATUM, STRATA, select  # noqa: E402

ANALYST_NOTE = ("Provisional analyst judgment by the AI analyst (Claude) in this session. Not independent human "
                "annotation, not expert validation; no inter-annotator agreement. Mechanical checks re-verify every "
                "cited occurrence and value against the Gold IR.")


class DecisionError(Exception):
    pass


def evaluate_claim(claim, answer, c):
    occ = {o.occ_id: o for o in c["occ"]}
    out = dict(claim)
    missing = [oid for oid in claim.get("occ_ids", []) if oid not in occ]
    if missing:
        raise DecisionError(f"unknown occurrence(s) {missing}")
    out["occurrences"] = []
    for oid in claim["occ_ids"]:
        o = occ[oid]
        out["occurrences"].append({"occ_id": oid, "path": o.path, "kind": o.kind, "raw": o.raw, "value": o.value,
                                   "var": o.var, "const_index": o.const_index, "operator": o.operator,
                                   "param_group": o.param_group,
                                   "unit_evidence": c["units"].get(oid)})
    groups = {occ[oid].param_group for oid in claim["occ_ids"]}
    all_in_groups = sorted(o.occ_id for o in c["occ"] if o.param_group in groups)
    out["all_occurrences_of_parameter"] = all_in_groups
    out["cites_all_occurrences"] = sorted(claim["occ_ids"]) == all_in_groups
    out["repeated_parameter"] = len(all_in_groups) > len(groups)
    kind = claim["kind"]
    if kind == "value":
        qs = [q for q in extract_quantities(answer) if q.raw == claim["stated_raw"]]
        if not qs:
            raise DecisionError(f"stated_raw {claim['stated_raw']!r} not found verbatim among extracted quantities")
        q = qs[0]
        rule = claim["normalisation"]
        if rule == "identity":
            if q.percent:
                raise DecisionError("percent quantity requires percent->fraction")
            norm = q.value
            trace = "identity"
        elif rule == "percent->fraction":
            if not q.percent:
                raise DecisionError("percent->fraction on a non-percent quantity")
            norm = q.value / 100
            trace = "N% -> N/100 (Step 4 converter parses IR 'N%' as N/100)"
        elif rule == "absolute->millions":
            ev = [c["units"].get(oid) for oid in claim["occ_ids"]]
            if not all(ev):
                raise DecisionError("absolute->millions without IR unit evidence for every occurrence")
            norm = q.value / 10**6
            trace = f"absolute / 1e6; evidence: statement span(s) {[e['evidence'] for e in ev]}"
        else:
            raise DecisionError(f"unknown normalisation {rule}")
        out.update(stated_value_raw=str(q.value), stated_value_normalised=str(norm), normalisation_trace=trace,
                   stated_hedged=q.hedged, gold_values=[o["value"] for o in out["occurrences"]])
        out["consistent_with_gold"] = all(norm == frac(o["value"]) for o in out["occurrences"])
    elif kind == "sense":
        out["gold_value"] = c["gold_sense"]
        auto = stated_sense(answer)
        out["deterministic_sense_extraction"] = auto
        if auto != claim["stated_sense"]:
            raise DecisionError(f"stated_sense {claim['stated_sense']} != deterministic extraction {auto}")
        out["consistent_with_gold"] = claim["stated_sense"] == c["gold_sense"]
    elif kind == "relation":
        o = occ[claim["occ_ids"][0]]
        rec = c["rec"]["const_declarations"][o.const_index]
        gold_rel = {"x": rec["x_var"], "op": rec["operator"], "y": rec["y_var"]}
        out["gold_value"] = gold_rel
        out["consistent_with_gold"] = claim["stated_relation"] == gold_rel
    else:
        raise DecisionError(f"unknown claim kind {kind}")
    return out


def check_label(dec, claims):
    """Analyst correctness label must agree with the mechanical comparison."""
    cs = dec["correctness_status"]
    by_interp = {}
    for cl in claims:
        by_interp.setdefault(cl.get("interpretation"), []).append(cl["consistent_with_gold"])
    if cs == "VERIFIED_CORRECT":
        return bool(claims) and all(all(v) for v in by_interp.values())
    if cs == "VERIFIED_INCORRECT":
        return bool(claims) and all(not all(v) for v in by_interp.values())
    if cs == "PARTIALLY_INCORRECT":
        return bool(claims) and any(not all(v) for v in by_interp.values()) and any(any(v) for v in by_interp.values())
    return True  # UNDETERMINED: allowed with or without claims


def main() -> int:
    paths = DEFAULT_PATHS
    src = verify_sources(paths)
    if not all(v["ok"] for v in src.values()):
        print("SOURCE HASH MISMATCH", src)
        return 2
    ctx = problem_context(paths)
    turns = {t["turn_id"]: t for t in load_turns(paths["turns_2c1"])}
    decisions = json.loads((HERE / "adjudication_decisions.json").read_text())["decisions"]
    gem, gpt = zipfile.ZipFile(paths["gemini_zip"]), zipfile.ZipFile(paths["gpt_zip"])
    pool, sig, chosen, coverage = select(paths)

    records, errors = [], []
    for dec in decisions:
        t = turns[dec["turn_id"]]
        c = ctx[t["nl4opt_line"]]
        rec = {
            "turn_id": t["turn_id"], "role": dec["role"], "source": t["source"], "nl4opt_split": "train",
            "nl4opt_line": t["nl4opt_line"], "hash_id": c["hash"], "dialogue_id": t["dialogue_id"],
            "gold_record": {"file": "external/nl4opt-competition/generation_data/train.jsonl", "line": t["nl4opt_line"],
                            "hash_id": c["hash"], "file_sha256": src["gold_train"]["sha256"]},
            "system_question": t["system_question"], "user_answer": t["user_answer"],
            "preceding_context": t["preceding_context"],
            "existing_annotations": t["annotations"], "task2c1_category": t["preliminary_category"],
            "task2c1_correctness_annotation": t["correctness_annotation_status"],
        }
        src_text = source_answer_text(t, gem, gpt)
        rec["answer_matches_canonical_source"] = src_text == t["user_answer"]
        try:
            claims = [evaluate_claim(cl, t["user_answer"], c) for cl in dec["claims"]]
            label_ok = check_label(dec, claims)
        except DecisionError as e:
            errors.append({"turn_id": t["turn_id"], "error": str(e)})
            claims, label_ok = [], False
        rec.update({
            "interpretations_considered": dec["interpretations_considered"], "claims": claims,
            "mapping_status": dec["mapping_status"], "correctness_status": dec["correctness_status"],
            "intervention_eligibility": dec["intervention_eligibility"], "gold_relation": dec.get("gold_relation"),
            "rationale": dec["rationale"], "unresolved_ambiguity": dec.get("unresolved_ambiguity"),
            "confidence": dec["confidence"], "requires_human_confirmation": dec["requires_human_confirmation"],
            "review_questions": dec.get("review_questions", []),
            "correctness_label_consistent_with_mechanical_check": label_ok,
            "adjudicator": ANALYST_NOTE, "independently_human_verified": False,
            "multiple_ir_occurrences": any(cl["repeated_parameter"] for cl in claims),
            "control_strata": chosen.get(t["turn_id"], []) if dec["role"] == "control" else [],
        })
        records.append(rec)

    with open(HERE / "answer_parameter_mappings.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    inj = [r for r in records if r["role"] == "injected"]
    injected_doc = {
        "about": "One record per injected-error turn of the 13-problem pilot (generator injection tag present). "
                 "The injection tag is the generator's intent, not proof of a mathematical error; the validator verdict "
                 "is model-predicted. Correctness here is judged against the official statement + Gold IR. " + ANALYST_NOTE,
        "n_injected_turns": len(inj),
        "summary": {
            "correctness": dict(Counter(r["correctness_status"] for r in inj)),
            "mapping": dict(Counter(r["mapping_status"] for r in inj)),
            "eligibility": dict(Counter(r["intervention_eligibility"] for r in inj)),
            "by_injection_type": {tp: dict(Counter(r["correctness_status"] for r in inj
                                                   if r["existing_annotations"]["injection_tag"] == tp))
                                  for tp in sorted({r["existing_annotations"]["injection_tag"] for r in inj})},
        },
        "records": inj,
        "annotation_disagreement_and_validator_only_cases": [
            {"turn_id": r["turn_id"], "task2c1_status": r["task2c1_correctness_annotation"],
             "gold_relation": r["gold_relation"], "correctness_status": r["correctness_status"], "rationale": r["rationale"]}
            for r in records if r["task2c1_correctness_annotation"] in
            ("INCORRECT_INJECTED_VALIDATOR_DISAGREES", "UNCERTAIN_VALIDATOR_ONLY_INCORRECT")],
    }
    (HERE / "injected_error_adjudication.json").write_text(json.dumps(injected_doc, indent=1, ensure_ascii=False, default=str) + "\n")

    # ---- controls: mechanical matcher statistics over the FULL pool (unverified) + adjudicated selection ----
    auto_stats = Counter()
    for t in pool:
        hits = sig[t["turn_id"]]["hits"]
        qs = extract_quantities(t["user_answer"])
        if not qs:
            auto_stats["no_numeric_quantity"] += 1
            continue
        from mapping_lib import match_quantity
        groups_by_q = [{h["param_group"] for h in match_quantity(q, ctx[t["nl4opt_line"]]["occ"], ctx[t["nl4opt_line"]]["units"])}
                       for q in qs]
        if all(len(g) == 1 for g in groups_by_q):
            auto_stats["all_quantities_match_exactly_one_parameter"] += 1
        elif all(len(g) >= 1 for g in groups_by_q):
            auto_stats["some_quantity_matches_several_parameters"] += 1
        else:
            auto_stats["some_quantity_matches_no_parameter"] += 1
    ctrl_records = [r for r in records if r["role"] == "control"]
    covered_types = Counter()
    for r in ctrl_records:
        for cl in r["claims"]:
            covered_types[cl["parameter_type"]] += 1
    gold_types = Counter(o.kind for c in ctx.values() for o in c["occ"])
    controls_doc = {
        "sampling_rule": {"pool": "Task 2C-1 CANDIDATE_MODEL_ANSWER turns without injection tag, excluding the 2 validator-only cases",
                          "order": "pilot order then turn order", "per_stratum": PER_STRATUM,
                          "strata": [s for s, _ in STRATA],
                          "note": "Rule fixed in select_controls.py before adjudication; stratum signals are mechanical and never decide correctness."},
        "pool_size": len(pool),
        "strata_selection": coverage,
        "selected_turns": len(chosen),
        "adjudicated_controls": len(ctrl_records),
        "results": {"correctness": dict(Counter(r["correctness_status"] for r in ctrl_records)),
                    "mapping": dict(Counter(r["mapping_status"] for r in ctrl_records)),
                    "label_checks_passed": sum(r["correctness_label_consistent_with_mechanical_check"] for r in ctrl_records)},
        "parameter_types_covered_by_controls": dict(covered_types),
        "gold_ir_parameter_kinds_in_pilot": dict(gold_types),
        "coverage_gaps": sorted(set([s for s, v in coverage.items() if not v] +
                         (["objective_sense:minimize (both sense controls are 'maximize')"]
                          if all(cl.get("stated_sense") == "maximize" for r in ctrl_records for cl in r["claims"]
                                 if cl["kind"] == "sense") else []) +
                         [k for k in gold_types if k not in {"constraint_operator"} and not any(
                             k in cl["parameter_type"] or (k == "sum_rhs" and cl["occurrences"][0]["kind"] == "sum_rhs")
                             for r in ctrl_records for cl in r["claims"])])),
        "full_pool_mechanical_matching_unverified": dict(auto_stats),
        "validator_independence": "Controls are verified against the Gold IR by value equality + analyst association; "
                                  "the Gemini validator verdict is recorded but never used to set correctness.",
        "records": ctrl_records,
    }
    (HERE / "mapping_controls.json").write_text(json.dumps(controls_doc, indent=1, ensure_ascii=False, default=str) + "\n")

    queue = [{"turn_id": r["turn_id"], "role": r["role"], "nl4opt_line": r["nl4opt_line"],
              "system_question": r["system_question"], "user_answer": r["user_answer"],
              "preceding_context": r["preceding_context"],
              "interpretations_considered": r["interpretations_considered"],
              "provisional_outcome": {k: r[k] for k in ("mapping_status", "correctness_status", "intervention_eligibility", "gold_relation")},
              "unresolved_ambiguity": r["unresolved_ambiguity"], "questions_for_reviewer": r["review_questions"],
              "evidence": {"gold_document": ctx[r["nl4opt_line"]]["rec"]["document"],
                           "cited_occurrences": [o for cl in r["claims"] for o in cl["occurrences"]],
                           "existing_annotations": r["existing_annotations"]}}
             for r in records if r["requires_human_confirmation"]]
    (HERE / "manual_review_queue.json").write_text(json.dumps(
        {"about": "Interpretations requiring human confirmation. Nothing here has been confirmed by a human. " + ANALYST_NOTE,
         "n_items": len(queue), "items": queue}, indent=1, ensure_ascii=False, default=str) + "\n")

    (HERE / "build_errors.json").write_text(json.dumps(errors, indent=1) + "\n")
    print(f"records={len(records)} injected={len(inj)} controls={len(ctrl_records)} queue={len(queue)} decision_errors={len(errors)}")
    for e in errors:
        print("  ERROR", e)
    print("injected summary:", json.dumps(injected_doc["summary"]["correctness"]), json.dumps(injected_doc["summary"]["eligibility"]))
    print("controls:", controls_doc["results"], "gaps:", controls_doc["coverage_gaps"], "auto:", dict(auto_stats))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
