#!/usr/bin/env python3
"""Step 5B Task 2C-4 builder: decision register, frozen DEVELOPMENT manifest, source integrity, mechanically
re-verified provisional adjudications, human-review package, provisional intervention specs, yield summary.

Run: python3 -I build_task2c4.py

Reads only. Writes only into this directory. No LLM / trained classifier, no solver, no consequence computation,
no synthetic perturbation, no EVALUATION-partition adjudication (EVALUATION records are only counted, never read for
content).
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
from lib4 import (ANALYST_PROVENANCE, CONTENT_TYPES, CORRECTNESS, ELIGIBILITY, ELIGIBLE_SET, JOINT, MAPPING, ML,  # noqa: E402
                  PATHS, PROFILE_DEFAULTS, C1, CM, DecisionError, answer_body, contexts, correctness_check,
                  evaluate_claim, gold_ir_hash, hkey4, review_text, load_inventory, load_plan, plausibility_flags, sha256_file,
                  sha256_text)

sys.path.insert(0, str(PATHS["t2c3"]))
import build_audit as BA  # noqa: E402  (Task 2C-3 dialogue loaders; import only, main() is not run)

EXPECTED = {"candidates": 1383, "aligned_with_features": 1333, "potentially_mappable": 274, "pm_single": 149,
            "pm_multi": 125, "ambiguous": 169, "development_selected": 110, "evaluation_selected": 188,
            "pilot_review_cases": 7, "human_confirmed": 0}
CONTROL_SEED = "controls"
N_CONTROLS_PER_GROUP = 5


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


# ======================================================================================================
# 1. Protocol decision register (D1-D7) — recommendations only, all pending
# ======================================================================================================
REGISTER = [
    {"decision_id": "D1", "topic": "Multi-parameter answers",
     "proposed_rule": "A1-2a: an answer that changes several Gold-IR parameters is one answer-level joint intervention (all stated changes applied together); requires amending v1.2 A2 (single-parameter scope).",
     "recommendation": "Approve joint answer-level treatment as the PRIMARY unit of analysis.",
     "rationale": "The dialogue turn is the unit a clarification policy acts on; splitting it invents interventions no user produced.",
     "alternatives": ["Exclude multi-parameter answers entirely", "Use only isolated single-parameter decompositions"],
     "risks": ["Joint changes confound which parameter drives a consequence", "Requires a v1.2 amendment and re-validation of A2 assumptions"]},
    {"decision_id": "D2", "topic": "Per-parameter decomposition",
     "proposed_rule": "A1-2b: isolated single-parameter children of a multi-parameter answer, labelled CONTROLLED_DECOMPOSITION with parent_answer_id; never pooled with natural interventions; counted per parent answer.",
     "recommendation": "Approve as a SECONDARY ablation only, labelled CONTROLLED_DECOMPOSITION.",
     "rationale": "Attributes consequences to components without pretending the children are independent natural errors.",
     "alternatives": ["No decomposition", "Decomposition as primary unit"],
     "risks": ["Children are correlated (same parent, same problem)", "Accidental pooling would inflate n"]},
    {"decision_id": "D3", "topic": "Exaggerated or confused objective-sense statements",
     "proposed_rule": "A1-3: an explicit direction statement for the same objective quantity is taken literally; exaggeration/confusion markers are recorded as flags, not exclusions; objective replacement is excluded.",
     "recommendation": "Literal sense reversal with an exaggeration flag carried for stratified analysis.",
     "rationale": "Whether a deployed agent should take the statement literally is the policy question under study; excluding it would remove the cases the policy must handle.",
     "alternatives": ["Exclude flagged sense reversals from the primary analysis"],
     "risks": ["Some reversals are conversational slips a human would never act on"]},
    {"decision_id": "D4", "topic": "Structural and ambiguous answers",
     "proposed_rule": "A1-4: ambiguous referents, question/answer mismatch, no Gold-IR counterpart, new constraints, objective replacement, hedged values, internal contradictions -> never eligible without a human decision; no structural-change class.",
     "recommendation": "Conservative exclusions; no structural intervention class in this study.",
     "rationale": "Keeps every intervention a parameter patch of the Gold IR, which v1.2 can evaluate.",
     "alternatives": ["Approve a structural-addition class (new constraints)", "Approve an objective-replacement class"],
     "risks": ["Loses realistic error types (new constraints, objective changes)"]},
    {"decision_id": "D5", "topic": "Extreme and physically impossible values",
     "proposed_rule": "A1-5: flags NEGATIVE_FOR_NONNEGATIVE, EXTREME_MAGNITUDE (>1000x max |gold|), never clipped; flagged interventions form a separate STRESS_TEST stratum.",
     "recommendation": "Separate stress-test stratum; not pooled with the primary analysis.",
     "rationale": "Absurd values dominate regret/feasibility outcomes and would swamp effects from plausible errors.",
     "alternatives": ["Pool with primary", "Exclude entirely"],
     "risks": ["The factor 1000 is a convention", "The primary stratum may become small"]},
    {"decision_id": "D6", "topic": "Units, normalisation and repeated occurrences",
     "proposed_rule": "A1-6: normalisations only with textual evidence (percent->fraction, absolute->millions with 'N million' in the statement, list-dash and verbal sign readings); every occurrence of a parameter is changed together.",
     "recommendation": "Evidence-based normalisation and all-occurrence replacement.",
     "rationale": "Prevents silent rescaling and partial patches that create spurious inconsistency.",
     "alternatives": ["Change only the occurrence nearest the question"],
     "risks": ["The group rule (same name and raw value) can over-merge; overrides need human confirmation"]},
    {"decision_id": "D7", "topic": "Partitioning, outcome blindness and review process",
     "proposed_rule": "A1-8: problem-level partition; DEVELOPMENT for rule development; EVALUATION adjudicated under frozen rules; no outcome may influence inclusion; two blind human reviewers plus adjudication.",
     "recommendation": "Problem-level partitioning and an outcome-blind, frozen adjudication plan before EVALUATION.",
     "rationale": "Avoids leakage and outcome-driven rule tuning.",
     "alternatives": ["Single reviewer", "Turn-level partition"],
     "risks": ["Small DEVELOPMENT yield limits rule calibration"]},
]


def build_register():
    items = []
    for d in REGISTER:
        items.append({**d, "approval_status": "PENDING_USER_APPROVAL", "final_user_decision": None,
                      "approval_date": None, "applied_as": "PROVISIONAL_ELIGIBILITY_SCENARIO_ONLY"})
    reg = {"about": "Protocol decision register for the Task 2C-3 addendum (A1). Recommendations are the analyst's; "
                    "nothing here is approved. Protocol v1.2 is unchanged and A1 is NOT effective. Recommendations are "
                    "applied in Task 2C-4 only as a provisional eligibility scenario (joint_protocol_eligibility, "
                    "analysis_stratum).",
           "protocol_version_in_force": "v1.2 (unchanged)", "addendum_status": "PROPOSED (not effective)",
           "decisions": items}
    dump("protocol_decision_register.json", reg)
    lines = ["# Protocol decision register (D1–D7)", "",
             "**Status:** every decision is `PENDING_USER_APPROVAL`. Protocol v1.2 is unchanged and addendum A1 is **not** in force. "
             "Task 2C-4 applies the recommendations only as a *provisional eligibility scenario*.", ""]
    for d in items:
        lines += [f"## {d['decision_id']} — {d['topic']}", "",
                  f"- **Proposed rule:** {d['proposed_rule']}", f"- **Recommendation:** {d['recommendation']}",
                  f"- **Rationale:** {d['rationale']}", "- **Alternatives:**"] + [f"  - {a}" for a in d["alternatives"]] + \
                 ["- **Risks:**"] + [f"  - {r}" for r in d["risks"]] + \
                 [f"- **approval_status:** `{d['approval_status']}` · **final_user_decision:** `null` · **approval_date:** `null`", ""]
    (HERE / "protocol_decision_register.md").write_text("\n".join(lines))
    return reg


# ======================================================================================================
# 2. Reconciliation, frozen manifest, source integrity
# ======================================================================================================
def reconcile(cands, plan):
    feat = [c for c in cands.values() if c["mechanical_evidence"]]
    pm = [c for c in feat if c["mechanical_evidence"]["mappability_estimate"] == "POTENTIALLY_MAPPABLE"]
    cases = json.loads(PATHS["t2c3_review_cases"].read_text())["cases"]
    got = {"candidates": len(cands), "aligned_with_features": len(feat), "potentially_mappable": len(pm),
           "pm_single": sum(c["mechanical_evidence"]["parameter_count_estimate"] == "SINGLE" for c in pm),
           "pm_multi": sum(c["mechanical_evidence"]["parameter_count_estimate"] == "MULTI" for c in pm),
           "ambiguous": sum(c["mechanical_evidence"]["mappability_estimate"] == "AMBIGUOUS" for c in feat),
           "development_selected": len(plan["selected"]["DEVELOPMENT"]),
           "evaluation_selected": len(plan["selected"]["EVALUATION"]), "pilot_review_cases": len(cases),
           "human_confirmed": sum(bool(any(v not in (None, "", [], {}) for v in (c.get("human_decision") or {}).values()))
                                  for c in cases)}
    v3 = json.loads(PATHS["t2c3_validation"].read_text())
    return {"expected": EXPECTED, "observed": got,
            "discrepancies": {k: [EXPECTED[k], got[k]] for k in EXPECTED if EXPECTED[k] != got[k]},
            "task2c3_validation": {"n_pass": v3["n_pass"], "n_fail": v3["n_fail"]}}


def source_turn(gem, gpt, c):
    """Re-extract the answer and question from the canonical archive for one candidate."""
    if c["source"] == "gemini":
        _, split, num = c["dialogue_key"].split(":")
        rec = gem[(split, int(num))]["dialogues"]["obj"]
        turns = BA.gemini_turns({"dialogues": {"obj": rec}, "validation": gem[(split, int(num))].get("validation")})
    else:
        turns = BA.gpt_turns(gpt[int(c["dialogue_key"].split(":")[1])])
    t = [t for t in turns if t["message_index"] == c["message_index"]]
    return t[0] if len(t) == 1 else None


def build_manifest(cands, plan, gold, ctxs, reconciliation):
    dev_ids = plan["selected"]["DEVELOPMENT"]
    eval_ids = set(plan["selected"]["EVALUATION"])
    strata = plan["strata"]["DEVELOPMENT"]
    gem, _, gpt = BA.load_dialogues()
    records, integrity = [], []
    for tid in dev_ids:
        c = cands[tid]
        g = c["gold_record"]
        h, rec = gold[(g["split"], g["line"])]
        st = c["sampling"]["stratum"]
        sinfo = strata[st]
        src = source_turn(gem, gpt, c)
        text_ok = bool(src) and src["answer"] == c["user_answer"] and (src["question"] or "") == (c["agent_question"] or "")
        integrity.append({"turn_id": tid, "source_answer_found": bool(src), "answer_text_matches_canonical": text_ok,
                          "answer_sha256": sha256_text(c["user_answer"]),
                          "gold_hash_matches": h == g["hash_id"], "gold_ir_sha256": gold_ir_hash(rec)})
        me = c["mechanical_evidence"]
        records.append({
            "candidate_id": c["candidate_id"], "turn_id": tid, "source": c["source"], "partition": c["partition"],
            "nl4opt_split": g["split"], "nl4opt_line": g["line"], "gold_problem_id": c["cluster_problem"],
            "gold_hash_id": g["hash_id"], "conversation_id": c["cluster_conversation"],
            "dialogue_file": c["dialogue_file"], "message_index": c["message_index"],
            "client_turn_index": c["client_turn_index"],
            "archive_sha256": CM.EXPECTED_SHA["gemini_zip" if c["source"] == "gemini" else "gpt_zip"],
            "gold_ir_sha256": gold_ir_hash(rec), "answer_sha256": sha256_text(c["user_answer"]),
            "alignment_tier": c["alignment_tier"], "discovery_signals": c["discovery_signals"],
            "annotation_provenance": c["annotation_provenance"],
            "mechanical_class": me["mechanical_class"], "mappability_estimate": me["mappability_estimate"],
            "parameter_count_estimate": me["parameter_count_estimate"], "model_type": c["model_type"],
            "stratum": st, "inclusion": {"stratum_frame_size": sinfo["frame"], "stratum_quota": sinfo["quota"],
                                         "stratum_selected": sinfo["selected"],
                                         "inclusion_probability_approx": sinfo["selected"] / sinfo["frame"],
                                         "note": "selected/frame within stratum; approximate because selection also "
                                                 "enforced one turn per conversation"},
            "is_pilot_problem": c["is_pilot_problem"]})
    problems = collections.defaultdict(set)
    for c in cands.values():
        if c["gold_record"]:
            problems[c["cluster_problem"]].add(c["partition"])
    dev_problems = {r["gold_problem_id"] for r in records}
    checks = {
        "exactly_110": len(records) == 110,
        "no_duplicates": len(set(dev_ids)) == len(dev_ids),
        "no_evaluation_records": not (set(dev_ids) & eval_ids) and all(r["partition"] == "DEVELOPMENT" for r in records),
        "no_pilot_overlap": not any(r["is_pilot_problem"] or r["nl4opt_line"] in ML.PILOT and r["nl4opt_split"] == "train"
                                    for r in records),
        "no_problem_leakage": all(problems[p] == {"DEVELOPMENT"} for p in dev_problems),
        "text_matches_canonical_source": all(i["answer_text_matches_canonical"] for i in integrity),
        "gold_hashes_match": all(i["gold_hash_matches"] for i in integrity),
    }
    manifest = {"about": "Frozen DEVELOPMENT adjudication sample (exact Task 2C-3 sampling_plan selection, in plan order).",
                "frozen_from": {"sampling_plan": str(PATHS["sampling_plan"]), "sampling_plan_sha256": sha256_file(PATHS["sampling_plan"]),
                                "inventory_sha256": sha256_file(PATHS["inventory"])},
                "n_records": len(records), "manifest_checks": checks,
                "turn_ids_sha256": sha256_text("\n".join(dev_ids)), "records": records}
    dump("development_sample_manifest.json", manifest)
    report = {"sources": CM.verify_sources(), "reconciliation": reconciliation, "manifest_checks": checks,
              "per_record": integrity,
              "evaluation_partition_access": "EVALUATION turn ids are read only to test disjointness; no EVALUATION "
                                             "answer text or Gold IR was opened or adjudicated."}
    dump("source_integrity_report.json", report)
    return manifest


# ======================================================================================================
# 3. Adjudication (mechanical re-verification of analyst decisions)
# ======================================================================================================
def adjudicate(cands, dev_ids, ctxs, decisions):
    by_id = {d["turn_id"]: d for d in decisions}
    if set(by_id) != set(dev_ids) or len(by_id) != len(decisions):
        raise DecisionError(f"decision set != development set: missing {sorted(set(dev_ids) - set(by_id))}, "
                            f"extra {sorted(set(by_id) - set(dev_ids))}, n={len(decisions)}")
    out = []
    for tid in dev_ids:
        d, c, ctx = by_id[tid], cands[tid], ctxs[tid]
        ct = d["content_type"]
        if ct not in CONTENT_TYPES:
            raise DecisionError(f"{tid}: bad content_type")
        dm, dc, de = PROFILE_DEFAULTS.get(ct, (None, None, None))
        mapping = d.get("mapping_status", dm)
        corr = d.get("correctness_status", dc)
        elig = d.get("eligibility", de)
        if mapping not in MAPPING or corr not in CORRECTNESS or elig not in ELIGIBILITY:
            raise DecisionError(f"{tid}: label outside vocabulary ({mapping}, {corr}, {elig})")
        claims = []
        for cl in d.get("claims", []):
            try:
                ev = evaluate_claim(cl, c["user_answer"], ctx)
            except DecisionError as e:
                raise DecisionError(f"{tid} {cl['claim_id']}: {e}") from None
            ev["plausibility_flags"] = plausibility_flags(ev, ctx)
            ev.pop("_value", None)
            claims.append(ev)
        nmc = d.get("non_model_content", [])
        if not correctness_check(corr, [x for x in claims if x["kind"] != "internal_arithmetic"], bool(nmc)):
            raise DecisionError(f"{tid}: correctness {corr} disagrees with mechanical comparison")
        # eligibility rules (documented in adjudication_guidelines.md)
        flags = sorted({f for x in claims for f in x["plausibility_flags"]})
        param_claims = [x for x in claims if x["kind"] in ("value", "number_word", "sense")]
        incorrect = [x for x in param_claims if x["consistent_with_gold"] is False]
        contradiction = any(x.get("internally_contradictory") for x in claims)
        hedged = any(x.get("stated_hedged") for x in param_claims)
        if elig in ELIGIBLE_SET:
            if len(incorrect) != 1 or contradiction or hedged:
                raise DecisionError(f"{tid}: eligible requires exactly one incorrect, unhedged, non-contradictory claim")
            if not incorrect[0]["cites_all_occurrences"]:
                raise DecisionError(f"{tid}: eligible claim does not cite all occurrences of its parameter")
            if (elig == "ELIGIBLE_OBJECTIVE_SENSE") != (incorrect[0]["kind"] == "sense") or incorrect[0].get("negated"):
                raise DecisionError(f"{tid}: eligibility type does not match claim kind")
            if mapping not in ("MAPPED_UNAMBIGUOUS", "MAPPED_MULTIPLE_PARAMETERS"):
                raise DecisionError(f"{tid}: eligible requires a mapped status")
        if elig == "MULTI_PARAMETER_REQUIRES_PROTOCOL" and (len(incorrect) < 2 or mapping != "MAPPED_MULTIPLE_PARAMETERS"):
            raise DecisionError(f"{tid}: multi-parameter eligibility requires >=2 incorrect mapped claims")
        if contradiction and elig in ELIGIBLE_SET | {"MULTI_PARAMETER_REQUIRES_PROTOCOL"}:
            raise DecisionError(f"{tid}: internally contradictory answer cannot be eligible (A1-4g)")
        if elig == "NOT_ELIGIBLE_CORRECT" and corr != "VERIFIED_CORRECT":
            raise DecisionError(f"{tid}: NOT_ELIGIBLE_CORRECT requires VERIFIED_CORRECT")
        if corr == "VERIFIED_CORRECT" and elig != "NOT_ELIGIBLE_CORRECT":
            raise DecisionError(f"{tid}: VERIFIED_CORRECT must be NOT_ELIGIBLE_CORRECT")
        me = c["mechanical_evidence"]
        if me["mappability_estimate"] == "AMBIGUOUS" and elig in ELIGIBLE_SET | {"MULTI_PARAMETER_REQUIRES_PROTOCOL"} \
                and not d.get("requires_human_review"):
            raise DecisionError(f"{tid}: screen-AMBIGUOUS promoted without human-review flag")
        # provisional joint-protocol scenario (D1 recommendation) and analysis stratum (D5 recommendation)
        if elig in ELIGIBLE_SET:
            joint, jreason = "ELIGIBLE_ANSWER_LEVEL", "single answer-level change"
        elif elig == "MULTI_PARAMETER_REQUIRES_PROTOCOL" or "joint_protocol_eligibility" in d:
            joint, jreason = d["joint_protocol_eligibility"], d["joint_reason"]
            if joint == "ELIGIBLE_ANSWER_LEVEL" and (contradiction or hedged or any(x.get("representable") is False for x in param_claims)):
                raise DecisionError(f"{tid}: joint eligibility violates A1-4f/g or representability")
        else:
            joint, jreason = "NOT_ELIGIBLE", f"base eligibility {elig}"
        if joint not in JOINT:
            raise DecisionError(f"{tid}: bad joint label")
        stratum = None
        if joint == "ELIGIBLE_ANSWER_LEVEL":
            stress = bool({"NEGATIVE_FOR_NONNEGATIVE", "EXTREME_MAGNITUDE"} & set(flags))
            stratum = "STRESS_TEST" if stress else "PRIMARY"
            if d.get("analysis_stratum", stratum) != stratum:
                raise DecisionError(f"{tid}: analysis_stratum disagrees with plausibility flags")
        review = bool(d.get("requires_human_review")) or elig in ELIGIBLE_SET or elig == "MULTI_PARAMETER_REQUIRES_PROTOCOL" \
            or any(x.get("group_rule_overridden") for x in claims) or d.get("confidence") == "LOW"
        reasons = list(d.get("review_reasons", []))
        if any(x.get("group_rule_overridden") for x in claims) and "group-rule override" not in reasons:
            reasons.append("group-rule override")
        if d.get("confidence") == "LOW" and "low analyst confidence" not in reasons:
            reasons.append("low analyst confidence")
        ap = c["annotation_provenance"]
        out.append({
            "turn_id": tid, "source": c["source"], "gold_problem_id": c["cluster_problem"],
            "conversation_id": c["cluster_conversation"], "nl4opt_split": c["gold_record"]["split"],
            "nl4opt_line": c["gold_record"]["line"], "gold_hash_id": c["gold_record"]["hash_id"],
            "stratum": c["sampling"]["stratum"], "mechanical_screen": {
                "mechanical_class": me["mechanical_class"], "mappability_estimate": me["mappability_estimate"],
                "parameter_count_estimate": me["parameter_count_estimate"], "note": d.get("mechanical_screen_note")},
            "existing_annotations_not_used_as_truth": {"injection_tag": ap["injection_tag"],
                                                      "validator_verdict": ap["validator_verdict"]},
            "agent_question": c["agent_question"], "user_answer": c["user_answer"],
            "content_type": ct, "claims": claims, "non_model_content": nmc,
            "interpretations_considered": d.get("interpretations", []),
            "exclusion_rules_applied": d.get("exclusion_rules", []),
            "mapping_status": mapping, "correctness_status": corr, "intervention_eligibility": elig,
            "joint_protocol_provisional_eligibility": joint, "joint_protocol_reason": jreason,
            "analysis_stratum_provisional": stratum, "plausibility_flags": flags,
            "rationale": d["rationale"], "analyst_confidence": d.get("confidence"),
            "requires_human_review": review, "review_reasons": reasons,
            "judgment_provenance": ANALYST_PROVENANCE,
            "independent_review_status": {"reviewer_A": "NOT_REVIEWED", "reviewer_B": "NOT_REVIEWED",
                                          "adjudicated_human_decision": None},
            "label_scope": "All labels are provisional AI-analyst judgments; correctness concerns Gold-IR-checkable "
                           "claims only (see adjudication_guidelines.md)."})
    return out


# ======================================================================================================
# 4. Summary, ambiguous cases, review package, intervention specs, decomposition plan
# ======================================================================================================
def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def build_summary(adj, manifest, plan):
    incl = {r["turn_id"]: r["inclusion"]["inclusion_probability_approx"] for r in manifest["records"]}
    C = collections.Counter

    def dist(key, rows=adj):
        return dict(sorted(C(r[key] for r in rows).items()))

    elig_any = [r for r in adj if r["intervention_eligibility"] in ELIGIBLE_SET]
    joint_ok = [r for r in adj if r["joint_protocol_provisional_eligibility"] == "ELIGIBLE_ANSWER_LEVEL"]
    primary = [r for r in joint_ok if r["analysis_stratum_provisional"] == "PRIMARY"]
    n = len(adj)
    problems = {r["gold_problem_id"] for r in adj}

    def ht(rows):  # Horvitz–Thompson total over the DEVELOPMENT frame (approximate pi)
        return round(sum(1 / incl[r["turn_id"]] for r in rows), 2)

    frame_dev = sum(v["frame"] for v in plan["strata"]["DEVELOPMENT"].values())
    uncovered = {k: v["frame"] for k, v in plan["strata"]["DEVELOPMENT"].items() if v["selected"] == 0}
    by_screen = collections.defaultdict(C)
    for r in adj:
        by_screen[r["mechanical_screen"]["mappability_estimate"]][r["intervention_eligibility"]] += 1
    s = {
        "about": "Distributions of provisional AI-analyst labels over the 110 DEVELOPMENT candidates. No human "
                 "decisions exist; no pilot extrapolation is made.",
        "n": n, "distinct_problems": len(problems), "distinct_conversations": len({r["conversation_id"] for r in adj}),
        "content_type": dist("content_type"), "mapping_status": dist("mapping_status"),
        "correctness_status": dist("correctness_status"), "intervention_eligibility": dist("intervention_eligibility"),
        "joint_protocol_provisional_eligibility": dist("joint_protocol_provisional_eligibility"),
        "analysis_stratum_provisional": dict(C(r["analysis_stratum_provisional"] for r in joint_ok)),
        "requires_human_review": sum(r["requires_human_review"] for r in adj),
        "by_mechanical_screen": {k: dict(v) for k, v in sorted(by_screen.items())},
        "by_source": {s_: dict(C(r["intervention_eligibility"] for r in adj if r["source"] == s_)) for s_ in ("gemini", "gpt")},
        "by_injection_tag": {str(t): dict(C(r["intervention_eligibility"] for r in adj
                                            if str(r["existing_annotations_not_used_as_truth"]["injection_tag"]) == t))
                             for t in sorted({str(r["existing_annotations_not_used_as_truth"]["injection_tag"]) for r in adj})},
        "screen_misses": [r["turn_id"] for r in adj if (r["mechanical_screen"]["note"] or "").startswith("MISSED_BY_SCREEN")],
        "screen_false_positives": [r["turn_id"] for r in adj if (r["mechanical_screen"]["note"] or "").startswith("SCREEN_FALSE_POSITIVE")],
        "yield": {
            "unit": "answer turn (one turn per conversation; 110 conversations over 108 problems, so analyses must cluster by problem)",
            "single_answer_level_eligible_v12_scope": {"k": len(elig_any), "n": n, "wilson95": wilson(len(elig_any), n),
                                                       "ids": [r["turn_id"] for r in elig_any]},
            "joint_scenario_eligible_all_strata": {"k": len(joint_ok), "n": n, "wilson95": wilson(len(joint_ok), n),
                                                   "ids": [r["turn_id"] for r in joint_ok]},
            "joint_scenario_eligible_primary_stratum": {"k": len(primary), "n": n, "wilson95": wilson(len(primary), n),
                                                        "ids": [r["turn_id"] for r in primary]},
            "verified_incorrect_or_partial": sum(r["correctness_status"] in ("VERIFIED_INCORRECT", "PARTIALLY_INCORRECT") for r in adj),
        },
        "weighted_estimates_development_frame": {
            "method": "Horvitz–Thompson with pi = selected/frame per stratum (approximate: one-turn-per-conversation "
                      "constraint not modelled). Estimates the number of such items in the DEVELOPMENT frame only.",
            "development_frame_size": frame_dev,
            "strata_with_zero_selected": uncovered,
            "est_eligible_single_answer_level": ht(elig_any),
            "est_joint_scenario_eligible": ht(joint_ok),
            "est_joint_scenario_primary": ht(primary),
            "caveat": "Provisional AI labels; small k; strata with zero selections are not represented; no extrapolation "
                      "to EVALUATION or to the full corpus is made here."},
    }
    dump("development_adjudication_summary.json", s)
    return s


def build_ambiguous(adj):
    amb = [r for r in adj if r["mapping_status"] in ("AMBIGUOUS_MAPPING", "INSUFFICIENT_CONTEXT")
           or r["intervention_eligibility"] == "NOT_ELIGIBLE_AMBIGUOUS" or r["analyst_confidence"] == "LOW"]
    dump("ambiguous_cases.json", {"about": "DEVELOPMENT cases left ambiguous or uncertain; no interpretation was forced.",
                                  "n": len(amb), "cases": [{k: r[k] for k in (
                                      "turn_id", "agent_question", "user_answer", "mapping_status", "correctness_status",
                                      "intervention_eligibility", "interpretations_considered", "exclusion_rules_applied",
                                      "non_model_content", "rationale", "requires_human_review", "review_reasons")} for r in amb]})
    return amb


def gold_summary(rec):
    return {"objective": {"direction": rec["obj_declaration"].get("direction"), "terms": rec["obj_declaration"].get("terms")},
            "constraints": [{k: v for k, v in cd.items() if k in ("type", "direction", "operator", "limit", "terms",
                                                                   "var", "x_var", "y_var", "param")}
                            for cd in rec["const_declarations"]]}


def build_review_package(adj, ctxs, gold, cands):
    pilot = json.loads(PATHS["t2c3_review_cases"].read_text())["cases"]
    pctx = contexts(cands, [pc["turn_id"] for pc in pilot])
    uncertain = [r for r in adj if r["requires_human_review"] and r["intervention_eligibility"] not in ELIGIBLE_SET
                 and r["intervention_eligibility"] != "MULTI_PARAMETER_REQUIRES_PROTOCOL"]
    eligible = [r for r in adj if r["intervention_eligibility"] in ELIGIBLE_SET
                or r["intervention_eligibility"] == "MULTI_PARAMETER_REQUIRES_PROTOCOL"]
    taken = {r["turn_id"] for r in uncertain + eligible}
    # prespecified controls: hash order (seed fixed in lib4.SEED4) within two groups, excluding items already in scope
    groups = {"CONTROL_APPARENTLY_CORRECT": [r for r in adj if r["correctness_status"] == "VERIFIED_CORRECT"],
              "CONTROL_UNMAPPABLE": [r for r in adj if r["intervention_eligibility"] in ("NOT_ELIGIBLE_UNMAPPABLE", "NOT_ELIGIBLE_OTHER")]}
    controls = []
    for g, rows in groups.items():
        rows = sorted((r for r in rows if r["turn_id"] not in taken), key=lambda r: hkey4(CONTROL_SEED, g, r["turn_id"]))
        controls += [(g, r) for r in rows[:N_CONTROLS_PER_GROUP]]
    items = []
    for pc in pilot:
        items.append({"review_item_id": None, "scope": "PILOT_CASE", "turn_id": pc["turn_id"], "source_case_id": pc["case_id"],
                      "agent_question": pc["agent_question"], "user_answer_for_review": review_text(pc["user_answer"]),
                      "official_problem_statement": pc["official_problem_statement"],
                      "gold_ir": {"objective": pc["gold_ir_objective"], "constraints": pc["gold_ir_constraints"]},
                      "gold_occurrence_index": [{"occ_id": o.occ_id, "raw": o.raw} for o in pctx[pc["turn_id"]]["occ"]],
                      "post_blind_adjudication_questions": [q["question"] for q in pc["questions_for_reviewer"]],
                      "hidden_ai_judgment": pc["provisional_ai_analyst_judgment"]})
    for scope, rows in (("UNCERTAIN_DEVELOPMENT", uncertain), ("PROVISIONALLY_ELIGIBLE_DEVELOPMENT", eligible)):
        for r in rows:
            items.append(_dev_item(scope, r, ctxs, gold))
    for g, r in controls:
        items.append(_dev_item(g, r, ctxs, gold))
    for it in items:
        it["review_item_id"] = "RV-" + hkey4("item", it["turn_id"])[:8]
    if len({it["review_item_id"] for it in items}) != len(items):
        raise DecisionError("review item id collision")
    pkg = {"about": "Human-review package for Task 2C-4. Reviewer templates are generated from this file WITHOUT the "
                    "hidden_ai_judgment and post_blind_adjudication_questions fields (both reveal the AI view); answers are shown with the trailing generator tag removed. No human "
                    "decision exists yet.",
           "scope_counts": dict(collections.Counter(it["scope"] for it in items)),
           "control_selection_rule": f"within each control group, items not otherwise in scope ordered by "
                                     f"sha256('step5b-task2c4-v1|controls|<group>|<turn_id>'); first {N_CONTROLS_PER_GROUP} taken",
           "n_items": len(items), "items": items, "human_decisions": None, "agreement_statistics": None}
    dump("human_review_package.json", pkg)
    return pkg


def _dev_item(scope, r, ctxs, gold):
    ctx = ctxs[r["turn_id"]]
    return {"review_item_id": None, "scope": scope, "turn_id": r["turn_id"],
            "agent_question": r["agent_question"], "user_answer_for_review": review_text(r["user_answer"]),
            "official_problem_statement": ctx["rec"]["document"], "gold_ir": gold_summary(ctx["rec"]),
            "gold_occurrence_index": [{"occ_id": o.occ_id, "raw": o.raw} for o in ctx["occ"]],
            "post_blind_adjudication_questions": r["review_reasons"],
            "hidden_ai_judgment": {k: r[k] for k in ("mapping_status", "correctness_status", "intervention_eligibility",
                                                     "joint_protocol_provisional_eligibility", "claims", "rationale")}}


REVIEW_COLUMNS = ["review_item_id", "turn_id", "agent_question", "user_answer", "official_problem_statement",
                  "gold_ir_json", "gold_occurrence_index"]
DECISION_COLUMNS = ["reviewer_code", "review_date", "decision_interpretation", "decision_mapped_occurrence_ids",
                    "decision_stated_value", "decision_mapping_status", "decision_correctness_status",
                    "decision_intervention_eligibility", "decision_hedge_or_exaggeration", "decision_notes",
                    "decision_confidence"]


def write_templates(pkg):
    for rv in ("A", "B"):
        items = sorted(pkg["items"], key=lambda it: hkey4("order", rv, it["review_item_id"]))
        with open(HERE / f"reviewer_{rv}_template.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(REVIEW_COLUMNS + DECISION_COLUMNS)
            for it in items:
                w.writerow([it["review_item_id"], it["turn_id"], it["agent_question"], it["user_answer_for_review"],
                            it["official_problem_statement"], json.dumps(it["gold_ir"], ensure_ascii=False),
                            "; ".join(f"{o['occ_id']}={o['raw']}" for o in it["gold_occurrence_index"])] + [""] * len(DECISION_COLUMNS))


def build_specs(adj):
    specs = []
    for r in adj:
        if r["joint_protocol_provisional_eligibility"] != "ELIGIBLE_ANSWER_LEVEL":
            continue
        changes = []
        for x in r["claims"]:
            if x["kind"] in ("value", "number_word", "sense") and x["consistent_with_gold"] is False:
                for oid in x["all_occurrences_after_override"]:
                    o = next(o for o in x["occurrences"] if o["occ_id"] in x["occ_ids"])
                    changes.append({"claim_id": x["claim_id"], "occ_id": oid, "gold_raw": o["raw"],
                                    "gold_value": o["value"] if x["kind"] != "sense" else x["gold_value"],
                                    "new_value": x.get("stated_value_normalised") if x["kind"] != "sense" else x["stated_sense"],
                                    "normalisation_trace": x.get("normalisation_trace"),
                                    "verbatim_answer_span": x.get("stated_raw")})
        if r["intervention_eligibility"] == "ELIGIBLE_OBJECTIVE_SENSE":
            itype = "OBJECTIVE_SENSE"
        elif r["intervention_eligibility"] == "ELIGIBLE_SINGLE_PARAMETER":
            itype = "SINGLE_PARAMETER"
        else:
            itype = "JOINT_MULTI_PARAMETER"
        specs.append({"intervention_id": "IV-" + hkey4("iv", r["turn_id"])[:8], "parent_answer_turn_id": r["turn_id"],
                      "gold_problem_id": r["gold_problem_id"], "gold_hash_id": r["gold_hash_id"],
                      "intervention_type": itype, "changes": changes,
                      "everything_else": "all other Gold-IR elements unchanged (variables, domains, other coefficients, "
                                         "limits, operators, objective terms)",
                      "plausibility_flags": r["plausibility_flags"],
                      "analysis_stratum_provisional": r["analysis_stratum_provisional"],
                      "protocol_dependencies": (["D1"] if itype == "JOINT_MULTI_PARAMETER" else []) +
                                               (["D3"] if itype == "OBJECTIVE_SENSE" else []) +
                                               (["D5"] if r["analysis_stratum_provisional"] == "STRESS_TEST" else []) + ["D6", "D7"],
                      "status": "PROVISIONAL_AI_ANALYST_PENDING_HUMAN_REVIEW",
                      "materialised": False,
                      "note": "Declarative only. No corrupted model was written, no solver was run, no consequence was computed."})
    (HERE / "provisional_intervention_specs.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False, default=str) + "\n" for s in specs))
    return specs


def build_decomposition(adj):
    parents = []
    for r in adj:
        inc = [x for x in r["claims"] if x["kind"] in ("value", "number_word") and x["consistent_with_gold"] is False]
        if len(inc) < 2:
            continue
        kids = []
        for x in inc:
            ok = x.get("representable") is not False and not x.get("stated_hedged")
            kids.append({"child_id": f"{r['turn_id']}#{x['claim_id']}", "label": "CONTROLLED_DECOMPOSITION",
                         "parent_answer_id": r["turn_id"], "occ_ids": x["all_occurrences_after_override"],
                         "new_value": x.get("stated_value_normalised"),
                         "child_status": "CANDIDATE" if ok else "NOT_MATERIALISABLE",
                         "reason": None if ok else ("unrepresentable value" if x.get("representable") is False else "hedged value")})
        parents.append({"parent_answer_id": r["turn_id"], "parent_eligibility": r["intervention_eligibility"],
                        "parent_joint_provisional": r["joint_protocol_provisional_eligibility"],
                        "parent_exclusion_rules": r["exclusion_rules_applied"], "children": kids})
    plan = {"about": "PROPOSED secondary ablation (D2, pending). Children are labelled CONTROLLED_DECOMPOSITION, keep "
                     "their parent_answer_id, are never pooled with natural answer-level interventions, and are counted "
                     "per parent. Nothing is materialised.",
            "approval_status": "PENDING_USER_APPROVAL (D2)", "n_parents": len(parents),
            "n_children": sum(len(p["children"]) for p in parents),
            "n_children_candidate": sum(k["child_status"] == "CANDIDATE" for p in parents for k in p["children"]),
            "rules": ["one child per incorrect component, all occurrences of that component changed",
                      "children of an excluded parent (A1-4) remain secondary and require the parent's exclusion to be "
                      "reviewed before use", "analysis clusters children by parent answer and problem"],
            "parents": parents}
    dump("proposed_decomposition_plan.json", plan)
    return plan


def main() -> int:
    cands = load_inventory()
    plan = load_plan()
    gold = CM.load_gold_all()
    build_register()
    rec = reconcile(cands, plan)
    if rec["discrepancies"]:
        print("RECONCILIATION DISCREPANCY", rec["discrepancies"])
        return 1
    dev_ids = plan["selected"]["DEVELOPMENT"]
    ctxs = contexts(cands, dev_ids)
    manifest = build_manifest(cands, plan, gold, ctxs, rec)
    if not all(manifest["manifest_checks"].values()):
        print("MANIFEST CHECK FAILED", manifest["manifest_checks"])
        return 1
    decisions = json.loads(PATHS["decisions"].read_text())["decisions"]
    adj = adjudicate(cands, dev_ids, ctxs, decisions)
    (HERE / "development_answer_adjudications.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in adj))
    s = build_summary(adj, manifest, plan)
    build_ambiguous(adj)
    pkg = build_review_package(adj, ctxs, gold, cands)
    write_templates(pkg)
    specs = build_specs(adj)
    dec = build_decomposition(adj)
    print(json.dumps({"eligibility": s["intervention_eligibility"], "correctness": s["correctness_status"],
                      "joint": s["joint_protocol_provisional_eligibility"], "review_items": pkg["n_items"],
                      "specs": len(specs), "decomposition_children": dec["n_children"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
