#!/usr/bin/env python3
"""Task 2C-4 validation: 20 checks over the built outputs (read-only), plus a byte-identical determinism rerun.

Run: python3 -I -B validate_task2c4.py
"""

from __future__ import annotations

import collections
import copy
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib4 import (ANALYST_PROVENANCE, CORRECTNESS, ELIGIBILITY, ELIGIBLE_SET, IJCAI, JOINT, MAPPING, ML, PATHS,  # noqa: E402
                  sha256_file)

PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*",
                   "internal/step5a_task7a/**/*", "internal/step5b/**/*", "internal/step5b_task2b/**/*",
                   "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*", "internal/step5b_task2c3/**/*",
                   "external/nl4opt-competition/generation_data/*.jsonl", "step*.md", "step*.json", "README.md"]
OUTPUTS = ["protocol_decision_register.json", "protocol_decision_register.md", "development_sample_manifest.json",
           "source_integrity_report.json", "development_answer_adjudications.jsonl",
           "development_adjudication_summary.json", "ambiguous_cases.json", "human_review_package.json",
           "reviewer_A_template.csv", "reviewer_B_template.csv", "provisional_intervention_specs.jsonl",
           "proposed_decomposition_plan.json"]
DECISION_COLS = ["reviewer_code", "review_date", "decision_interpretation", "decision_mapped_occurrence_ids",
                 "decision_stated_value", "decision_mapping_status", "decision_correctness_status",
                 "decision_intervention_eligibility", "decision_hedge_or_exaggeration", "decision_notes",
                 "decision_confidence"]
LEAK_TOKENS = ["ELIGIBLE", "VERIFIED_", "MAPPED_", "UNMAPPABLE", "AMBIGUOUS", "STRESS_TEST", "PROVISIONAL",
               "validator", "Exaggerated)", "Confusion)", "Non-sequitur)", "Inconsistent)", "Incomplete)"]
FORBIDDEN_CODE = re.compile(r"\b(highspy|linprog|milp\(|scipy\.optimize|from consequence|import consequence|"
                            r"openai|anthropic|transformers|roberta|google\.generativeai)\b", re.I)
FORBIDDEN_KEYS = {"regret", "feasibility_change", "optimal_solution", "consequence", "x_star", "objective_value"}


def protected_hashes():
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = sha256_file(p)
    return out


def load_outputs():
    j = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    jl = lambda n: [json.loads(l) for l in (HERE / n).read_text().splitlines() if l.strip()]  # noqa: E731
    return {"register": j("protocol_decision_register.json"), "manifest": j("development_sample_manifest.json"),
            "integrity": j("source_integrity_report.json"), "adj": jl("development_answer_adjudications.jsonl"),
            "summary": j("development_adjudication_summary.json"), "ambiguous": j("ambiguous_cases.json"),
            "package": j("human_review_package.json"),
            "csvA": list(csv.DictReader(open(HERE / "reviewer_A_template.csv", newline=""))),
            "csvB": list(csv.DictReader(open(HERE / "reviewer_B_template.csv", newline=""))),
            "specs": jl("provisional_intervention_specs.jsonl"), "decomp": j("proposed_decomposition_plan.json"),
            "plan": json.loads(PATHS["sampling_plan"].read_text()),
            "decisions": json.loads(PATHS["decisions"].read_text())["decisions"]}


def _walk_keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk_keys(v)


def run_checks(o, baseline):
    R = []

    def add(cid, name, ok, detail=""):
        R.append({"id": cid, "name": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    plan_dev = o["plan"]["selected"]["DEVELOPMENT"]
    plan_eval = set(o["plan"]["selected"]["EVALUATION"])
    man = o["manifest"]
    mids = [r["turn_id"] for r in man["records"]]
    adj = o["adj"]
    aids = [r["turn_id"] for r in adj]
    rec = o["integrity"]["reconciliation"]

    add("T1", "Reconciliation with Task 2C-3 expected counts; 2C-3 validation 15/15",
        not rec["discrepancies"] and rec["observed"] == rec["expected"] and rec["task2c3_validation"] == {"n_pass": 15, "n_fail": 0},
        json.dumps(rec["discrepancies"]))
    add("T2", "Manifest = exact 110 DEVELOPMENT selection in plan order",
        mids == plan_dev and len(mids) == 110 and man["n_records"] == 110, f"n={len(mids)}")
    add("T3", "No duplicate candidates in manifest or adjudications",
        len(set(mids)) == len(mids) and len(set(aids)) == len(aids))
    all_ids_in_outputs = set(aids) | {it["turn_id"] for it in o["package"]["items"]} | \
        {s["parent_answer_turn_id"] for s in o["specs"]} | {r["turn_id"] for r in o["csvA"]}
    add("T4", "No EVALUATION record in manifest or any output",
        not (all_ids_in_outputs & plan_eval) and all(r["partition"] == "DEVELOPMENT" for r in man["records"]),
        f"overlap={sorted(all_ids_in_outputs & plan_eval)[:3]}")
    add("T5", "No pilot-problem overlap in the DEVELOPMENT sample",
        not any(r["is_pilot_problem"] for r in man["records"])
        and not any(r["nl4opt_split"] == "train" and r["nl4opt_line"] in ML.PILOT for r in man["records"]))
    add("T6", "No problem-level leakage (manifest checks)", man["manifest_checks"].get("no_problem_leakage") is True
        and all(man["manifest_checks"].values()), json.dumps(man["manifest_checks"]))
    add("T7", "Canonical sources verified; every answer text equals the canonical archive text; gold hashes match",
        all(v["ok"] for v in o["integrity"]["sources"].values())
        and all(p["answer_text_matches_canonical"] and p["gold_hash_matches"] for p in o["integrity"]["per_record"])
        and [p["turn_id"] for p in o["integrity"]["per_record"]] == plan_dev)
    vocab_ok = all(r["mapping_status"] in MAPPING and r["correctness_status"] in CORRECTNESS
                   and r["intervention_eligibility"] in ELIGIBILITY
                   and r["joint_protocol_provisional_eligibility"] in JOINT for r in adj)
    add("T8", "All 110 adjudicated exactly once with in-vocabulary labels", aids == plan_dev and vocab_ok)

    # T9: every claim re-verified mechanically (stored evidence is internally consistent)
    bad9 = []
    for r in adj:
        for x in r["claims"]:
            if x.get("stated_raw") and x["kind"] != "sense" and x.get("verbatim_span") is None:
                bad9.append((r["turn_id"], x["claim_id"], "no span"))
            if x["kind"] in ("value", "number_word", "sense", "ordinal") and not x.get("occurrences"):
                bad9.append((r["turn_id"], x["claim_id"], "no occurrences"))
            if x["kind"] in ("value", "number_word") and x.get("representable") and x["consistent_with_gold"] != all(
                    ML.frac(o_["value"]) == _frac(x["stated_value_normalised"]) for o_ in x["occurrences"]):
                bad9.append((r["turn_id"], x["claim_id"], "consistency"))
    add("T9", "Claim evidence: verbatim spans, cited occurrences and value comparisons re-check", not bad9, str(bad9[:3]))

    bad10 = []
    for r in adj:
        if r["intervention_eligibility"] in ELIGIBLE_SET:
            inc = [x for x in r["claims"] if x["kind"] in ("value", "number_word", "sense") and x["consistent_with_gold"] is False]
            if len(inc) != 1 or not inc[0]["cites_all_occurrences"] or inc[0].get("stated_hedged") or inc[0].get("negated") \
                    or any(x.get("internally_contradictory") for x in r["claims"]) or not r["requires_human_review"]:
                bad10.append(r["turn_id"])
    add("T10", "Every eligible item: one incorrect, unhedged, all-occurrence claim; flagged for human review", not bad10, str(bad10))

    bad11 = [r["turn_id"] for r in adj if r["judgment_provenance"] != ANALYST_PROVENANCE
             or r["independent_review_status"] != {"reviewer_A": "NOT_REVIEWED", "reviewer_B": "NOT_REVIEWED",
                                                   "adjudicated_human_decision": None}]
    add("T11", "All judgments labelled provisional AI-analyst; no independent review claimed", not bad11, str(bad11[:3]))

    bad12 = [r["turn_id"] for r in adj if r["correctness_status"] == "VERIFIED_CORRECT" and r["intervention_eligibility"] != "NOT_ELIGIBLE_CORRECT"]
    bad12 += [r["turn_id"] for r in adj if r["mechanical_screen"]["mappability_estimate"] == "AMBIGUOUS"
              and r["intervention_eligibility"] in ELIGIBLE_SET | {"MULTI_PARAMETER_REQUIRES_PROTOCOL"} and not r["requires_human_review"]]
    bad12 += [r["turn_id"] for r in adj if any(x.get("internally_contradictory") for x in r["claims"])
              and r["intervention_eligibility"] in ELIGIBLE_SET | {"MULTI_PARAMETER_REQUIRES_PROTOCOL"}]
    add("T12", "Label consistency: correct->NOT_ELIGIBLE_CORRECT; screen-AMBIGUOUS promotions flagged; contradictions excluded",
        not bad12, str(bad12[:3]))

    amb_needed = {r["turn_id"] for r in adj if r["mapping_status"] in ("AMBIGUOUS_MAPPING", "INSUFFICIENT_CONTEXT")
                  or r["intervention_eligibility"] == "NOT_ELIGIBLE_AMBIGUOUS"}
    add("T13", "ambiguous_cases.json covers every ambiguous / insufficient-context / NOT_ELIGIBLE_AMBIGUOUS item",
        amb_needed <= {c["turn_id"] for c in o["ambiguous"]["cases"]} and o["ambiguous"]["n"] == len(o["ambiguous"]["cases"]))

    pkg = o["package"]
    pilot_ids = {c["turn_id"] for c in json.loads(PATHS["t2c3_review_cases"].read_text())["cases"]}
    need = {r["turn_id"] for r in adj if r["requires_human_review"]}
    sc = collections.Counter(it["scope"] for it in pkg["items"])
    add("T14", "Review package: 7 pilot cases, all flagged/eligible DEVELOPMENT items, 5+5 controls, no human decisions",
        pilot_ids <= {it["turn_id"] for it in pkg["items"]} and need <= {it["turn_id"] for it in pkg["items"]}
        and sc["PILOT_CASE"] == 7 and sc["CONTROL_APPARENTLY_CORRECT"] == 5 and sc["CONTROL_UNMAPPABLE"] == 5
        and pkg["human_decisions"] is None and pkg["agreement_statistics"] is None
        and len({it["review_item_id"] for it in pkg["items"]}) == len(pkg["items"]), json.dumps(sc))

    txt = json.dumps(o["csvA"]) + json.dumps(o["csvB"])
    leaks = [t for t in LEAK_TOKENS if t in txt]
    filled = [(r["review_item_id"], c) for r in o["csvA"] + o["csvB"] for c in DECISION_COLS if (r.get(c) or "").strip()]
    same_set = sorted(r["review_item_id"] for r in o["csvA"]) == sorted(r["review_item_id"] for r in o["csvB"]) \
        == sorted(it["review_item_id"] for it in pkg["items"])
    diff_order = [r["review_item_id"] for r in o["csvA"]] != [r["review_item_id"] for r in o["csvB"]]
    add("T15", "Reviewer templates blind (no AI labels, tags or validator), decision cells empty, same items, different order",
        not leaks and not filled and same_set and diff_order, f"leaks={leaks} filled={len(filled)}")

    joint = {r["turn_id"]: r for r in adj if r["joint_protocol_provisional_eligibility"] == "ELIGIBLE_ANSWER_LEVEL"}
    bad16 = []
    if {s["parent_answer_turn_id"] for s in o["specs"]} != set(joint) or len(o["specs"]) != len(joint):
        bad16.append("spec set != joint-eligible set")
    for s in o["specs"]:
        r = joint.get(s["parent_answer_turn_id"])
        if s["materialised"] is not False or not s["changes"] or s["status"] != "PROVISIONAL_AI_ANALYST_PENDING_HUMAN_REVIEW":
            bad16.append(s["intervention_id"])
        if r:
            want = sorted(oid for x in r["claims"] if x["kind"] in ("value", "number_word", "sense")
                          and x["consistent_with_gold"] is False for oid in x["all_occurrences_after_override"])
            if sorted(c["occ_id"] for c in s["changes"]) != want:
                bad16.append(s["intervention_id"] + ":occ")
            if any(str(c["new_value"]) == str(c["gold_value"]) for c in s["changes"]):
                bad16.append(s["intervention_id"] + ":noop")
    add("T16", "Intervention specs: one per joint-eligible answer, all occurrences, non-materialised, provisional", not bad16, str(bad16))

    d = o["decomp"]
    kids = [k for p in d["parents"] for k in p["children"]]
    add("T17", "Decomposition children labelled CONTROLLED_DECOMPOSITION with parent id, never in the spec set",
        all(k["label"] == "CONTROLLED_DECOMPOSITION" and k["parent_answer_id"] == p["parent_answer_id"]
            for p in d["parents"] for k in p["children"])
        and not ({k["child_id"] for k in kids} & {s["parent_answer_turn_id"] for s in o["specs"]})
        and d["approval_status"].startswith("PENDING"))

    reg = o["register"]["decisions"]
    add("T18", "Decision register D1–D7 all PENDING_USER_APPROVAL with null decision/date; v1.2 declared unchanged",
        [x["decision_id"] for x in reg] == [f"D{i}" for i in range(1, 8)]
        and all(x["approval_status"] == "PENDING_USER_APPROVAL" and x["final_user_decision"] is None
                and x["approval_date"] is None for x in reg)
        and o["register"]["addendum_status"].startswith("PROPOSED"))

    if baseline is None:
        add("T19", "Protected artifacts unchanged vs recorded baseline", False, "no baseline recorded")
    else:
        now = protected_hashes()
        changed = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("T19", "Protected artifacts unchanged vs recorded baseline", not changed, f"n={len(now)} changed={changed[:5]}")

    code = "\n".join((HERE / f).read_text() for f in ("lib4.py", "build_task2c4.py", "merge_reviews.py"))
    bad_keys = sorted(set(_walk_keys(adj)) & FORBIDDEN_KEYS | set(_walk_keys(o["specs"])) & FORBIDDEN_KEYS)
    stray = [p.name for p in HERE.iterdir() if p.suffix in (".lp", ".mps", ".mod")]
    add("T20", "No solver/consequence/LLM use; no consequence fields; no model files; summary counts match adjudications",
        not FORBIDDEN_CODE.search(code) and not bad_keys and not stray
        and o["summary"]["intervention_eligibility"] == dict(sorted(collections.Counter(r["intervention_eligibility"] for r in adj).items()))
        and o["summary"]["n"] == len(adj), f"keys={bad_keys} stray={stray}")
    return R


def _frac(s):
    from fractions import Fraction
    return Fraction(s)


def determinism_rerun():
    before = {n: sha256_file(HERE / n) for n in OUTPUTS}
    r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "build_task2c4.py")], capture_output=True, text=True)
    after = {n: sha256_file(HERE / n) for n in OUTPUTS}
    return {"exit_code": r.returncode, "byte_identical": before == after,
            "changed": sorted(n for n in OUTPUTS if before[n] != after[n]), "output_sha256": after}


def main() -> int:
    bpath = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bpath.read_text())["files"] if bpath.exists() else None
    det = determinism_rerun()
    checks = run_checks(load_outputs(), baseline)
    n_pass = sum(c["result"] == "PASS" for c in checks)
    res = {"n_checks": len(checks), "n_pass": n_pass, "n_fail": len(checks) - n_pass, "checks": checks,
           "determinism_rerun": det}
    (HERE / "validation_results.json").write_text(json.dumps(res, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f"  [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n_pass}/{len(checks)} PASS; determinism byte-identical={det['byte_identical']}")
    return 0 if n_pass == len(checks) and det["byte_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
