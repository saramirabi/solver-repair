#!/usr/bin/env python3
"""Step 5B Task 2C-2 — read-only consistency checks on the mapping deliverables.

Writes mapping_validation_results.json. Exit code 0 iff every check passes.
  python3 -I internal/step5b_task2c2/validate_mappings.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
sys.path.insert(0, str(HERE))
from mapping_lib import DEFAULT_PATHS, PILOT, frac, load_turns, problem_context, sha256, verify_sources  # noqa: E402

ELIGIBLE = {"ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE"}
# Protected artifacts whose integrity is asserted (hashes recorded when Task 2C-2 started; see report §13)
PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*",
                   "internal/step5a_task7a/**/*", "internal/step5b/**/*", "internal/step5b_task2b/**/*",
                   "internal/step5b_task2c1/**/*", "external/nl4opt-competition/generation_data/*.jsonl",
                   "step*.md", "step*.json", "README.md"]


def protected_hashes():
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = sha256(p)
    return out


def run_checks(records, injected_doc, controls_doc, queue_doc, turns_2c1, ctx, baseline=None):
    checks = []

    def add(cid, desc, ok, detail=None):
        checks.append({"id": cid, "check": desc, "result": "PASS" if ok else "FAIL", "detail": detail})

    by_id = {r["turn_id"]: r for r in records}
    inj_2c1 = [t["turn_id"] for t in turns_2c1 if t["annotations"].get("injection_tag")]
    val_only = [t["turn_id"] for t in turns_2c1 if t["correctness_annotation_status"] == "UNCERTAIN_VALIDATOR_ONLY_INCORRECT"]
    six = [t["turn_id"] for t in turns_2c1 if t["correctness_annotation_status"] in
           ("INCORRECT_INJECTED_VALIDATOR_DISAGREES", "UNCERTAIN_VALIDATOR_ONLY_INCORRECT")]
    inj_records = {r["turn_id"] for r in injected_doc["records"]}
    add("V1", "All 14 injected turns represented (mapping records and injected_error_adjudication)",
        len(inj_2c1) == 14 and set(inj_2c1) <= set(by_id) and set(inj_2c1) == inj_records,
        {"expected": inj_2c1, "missing": sorted(set(inj_2c1) - set(by_id))})
    add("V2", "Both validator-only incorrect turns represented", len(val_only) == 2 and set(val_only) <= set(by_id), val_only)
    six_ok = [t for t in six if t in by_id and by_id[t]["gold_relation"] in ("SUPPORTS", "CONTRADICTS", "CANNOT_RESOLVE")
              and by_id[t]["rationale"]]
    add("V3", "All six annotation-disagreement / validator-only cases have an explicit gold-relation review",
        len(six) == 6 and len(six_ok) == 6, {t: by_id[t]["gold_relation"] for t in six if t in by_id})

    bad_param, bad_occ, bad_units, incomplete = [], [], [], []
    for r in records:
        c = ctx[r["nl4opt_line"]]
        occ = {o.occ_id: o for o in c["occ"]}
        if r["hash_id"] != c["hash"]:
            bad_param.append((r["turn_id"], "hash"))
        for cl in r["claims"]:
            for o in cl["occurrences"]:
                if o["occ_id"] not in occ:
                    bad_param.append((r["turn_id"], o["occ_id"]))
                    continue
                g = occ[o["occ_id"]]
                if g.path != o["path"] or g.raw != o["raw"] or (g.value is not None and frac(g.value) != frac(o["value"])):
                    bad_occ.append((r["turn_id"], o["occ_id"]))
            if not cl.get("cites_all_occurrences", False):
                incomplete.append((r["turn_id"], cl["claim_id"], cl.get("all_occurrences_of_parameter")))
            if cl["kind"] == "value":
                rule = cl["normalisation"]
                if rule == "absolute->millions" and not all(o["unit_evidence"] for o in cl["occurrences"]):
                    bad_units.append((r["turn_id"], cl["claim_id"]))
                if rule == "absolute->millions":
                    if Fraction(cl["stated_value_raw"]) / 10**6 != Fraction(cl["stated_value_normalised"]):
                        bad_units.append((r["turn_id"], cl["claim_id"], "arithmetic"))
                if rule == "percent->fraction" and Fraction(cl["stated_value_raw"]) / 100 != Fraction(cl["stated_value_normalised"]):
                    bad_units.append((r["turn_id"], cl["claim_id"], "percent arithmetic"))
                if cl["stated_raw"] not in r["user_answer"]:
                    bad_units.append((r["turn_id"], cl["claim_id"], "raw not verbatim in answer"))
    add("V4", "Every mapped parameter exists in the referenced Gold IR (hash and occurrence ids)", not bad_param, bad_param)
    add("V5", "Every reported occurrence exists and matches the Gold IR path / raw token / converter value; "
              "every claim cites ALL occurrences of its parameter", not bad_occ and not incomplete,
        {"mismatched": bad_occ, "incomplete_occurrence_sets": incomplete})
    add("V6", "All unit conversions are traceable (evidence span + reproducible arithmetic + verbatim raw value)",
        not bad_units, bad_units)

    leaks = [r["turn_id"] for r in records if r["intervention_eligibility"] in ELIGIBLE and
             (r["mapping_status"] not in ("MAPPED_UNAMBIGUOUS",) or r["correctness_status"] != "VERIFIED_INCORRECT"
              or not r["correctness_label_consistent_with_mechanical_check"])]
    leaks += [r["turn_id"] for r in records if r["mapping_status"] in ("AMBIGUOUS_MAPPING", "UNMAPPABLE_ANSWER", "INSUFFICIENT_CONTEXT")
              and r["intervention_eligibility"] not in ("NOT_ELIGIBLE_AMBIGUOUS", "NOT_ELIGIBLE_UNMAPPABLE", "NOT_ELIGIBLE_OTHER")]
    add("V7", "No ambiguous / unmappable / unverified mapping is treated as eligible; eligible items are unambiguous verified errors",
        not leaks, leaks)

    validator_as_truth = []
    for r in records:
        if not r["correctness_label_consistent_with_mechanical_check"]:
            validator_as_truth.append((r["turn_id"], "label disagrees with Gold IR comparison"))
        if r["correctness_status"] in ("VERIFIED_CORRECT", "VERIFIED_INCORRECT", "PARTIALLY_INCORRECT") and not r["claims"]:
            validator_as_truth.append((r["turn_id"], "verified status without a Gold-IR-checked claim"))
        if r.get("independently_human_verified"):
            validator_as_truth.append((r["turn_id"], "claims human verification"))
    disagreements = [r["turn_id"] for r in records if r["existing_annotations"].get("validator_verdict") and
                     ((r["existing_annotations"]["validator_verdict"] == "Correct") != (r["correctness_status"] == "VERIFIED_CORRECT"))
                     and r["correctness_status"] in ("VERIFIED_CORRECT", "VERIFIED_INCORRECT")]
    add("V8", "No unverified validator prediction is treated as ground truth (every VERIFIED_* status rests on a Gold-IR-checked "
              "claim; no human verification claimed)", not validator_as_truth,
        {"violations": validator_as_truth, "records_where_gold_overrides_validator": disagreements})

    n_prob = len({r["nl4opt_line"] for r in records})
    n_conv = len({r["dialogue_id"] for r in records})
    add("V9", "Problem, conversation and answer-turn counts kept separate and reconciled with Task 2C-1",
        len(turns_2c1) == 141 and len({t["nl4opt_line"] for t in turns_2c1}) == 13 and len({t["dialogue_id"] for t in turns_2c1}) == 14
        and len({r["turn_id"] for r in records}) == len(records),
        {"task2c1": {"problems": len({t['nl4opt_line'] for t in turns_2c1}), "conversations": len({t['dialogue_id'] for t in turns_2c1}),
                     "answer_turns": len(turns_2c1),
                     "candidate_model_answers": sum(t["preliminary_category"] == "CANDIDATE_MODEL_ANSWER" for t in turns_2c1),
                     "injected": len(inj_2c1)},
         "task2c2_records": {"problems_touched": n_prob, "conversations_touched": n_conv, "answer_turns": len(records),
                             "by_role": dict(Counter(r["role"] for r in records))}})

    src = verify_sources(DEFAULT_PATHS)
    now = protected_hashes()
    changed = sorted(k for k in (baseline or {}) if baseline.get(k) != now.get(k))
    add("V10", "No source archive, Gold IR record, evaluator or historical report modified (canonical sha256 + protected-file "
               "baseline)", all(v["ok"] for v in src.values()) and baseline is not None and not changed
        and all(r["answer_matches_canonical_source"] for r in records),
        {"sources": src, "protected_files_compared": len(baseline or {}), "changed": changed,
         "answers_matching_canonical_archive": sum(r["answer_matches_canonical_source"] for r in records)})

    q_ids = {i["turn_id"] for i in queue_doc["items"]}
    add("X1", "Every record requiring human confirmation is queued", q_ids == {r["turn_id"] for r in records if r["requires_human_confirmation"]},
        sorted(q_ids))
    add("X2", "Every analyst correctness label agrees with the mechanical Gold-IR comparison",
        all(r["correctness_label_consistent_with_mechanical_check"] for r in records))
    return checks


def main() -> int:
    ctx = problem_context(DEFAULT_PATHS)
    records = [json.loads(l) for l in (HERE / "answer_parameter_mappings.jsonl").read_text().splitlines() if l.strip()]
    injected_doc = json.loads((HERE / "injected_error_adjudication.json").read_text())
    controls_doc = json.loads((HERE / "mapping_controls.json").read_text())
    queue_doc = json.loads((HERE / "manual_review_queue.json").read_text())
    turns = load_turns(DEFAULT_PATHS["turns_2c1"])
    base_path = HERE / "protected_baseline_sha256.json"
    if not base_path.exists():
        print("missing protected_baseline_sha256.json (created by record_baseline.py before building)")
        return 2
    baseline = json.loads(base_path.read_text())["files"]
    checks = run_checks(records, injected_doc, controls_doc, queue_doc, turns, ctx, baseline)
    build_errors = json.loads((HERE / "build_errors.json").read_text())
    out = {"checks": checks, "n_pass": sum(c["result"] == "PASS" for c in checks),
           "n_fail": sum(c["result"] == "FAIL" for c in checks), "build_errors": build_errors}
    (HERE / "mapping_validation_results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for c in checks:
        print(f"{c['result']:4} {c['id']:4} {c['check']}")
    return 0 if out["n_fail"] == 0 and not build_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
