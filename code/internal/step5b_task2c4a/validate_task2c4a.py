#!/usr/bin/env python3
"""Task 2C-4A validation: 20 deterministic checks plus a byte-identical determinism rerun.

Run: python3 -I -B validate_task2c4a.py
"""

from __future__ import annotations

import collections
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib4a import (CHANGE_CAUSES, IJCAI, NEW_CORRECTNESS, NEW_ELIGIBILITY, PATHS, PROVENANCE, REASONS, lib4,  # noqa: E402
                   load_jsonl)

PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*",
                   "internal/step5a_task7a/**/*", "internal/step5b/**/*", "internal/step5b_task2b/**/*",
                   "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*", "internal/step5b_task2c3/**/*",
                   "internal/step5b_task2c4/**/*", "external/nl4opt-competition/generation_data/*.jsonl",
                   "step*.md", "step*.json", "README.md"]
OUTPUTS = ["undetermined_cohort_manifest.json", "full_context_reconstruction.jsonl", "uncertainty_reason_analysis.json",
           "contextual_readjudications.jsonl", "contextual_readjudication_summary.json", "context_effect_comparison.json",
           "sampling_diagnostics.json", "new_intervention_candidates.jsonl", "noneligible_error_analysis.json",
           "human_review_addendum.json", "reviewer_A_context_template.csv", "reviewer_B_context_template.csv"]
DECISION_COLS = ["reviewer_code", "review_date", "decision_interpretation", "decision_earlier_turns_used",
                 "decision_mapped_occurrence_ids", "decision_stated_value", "decision_correctness",
                 "decision_intervention_eligibility", "decision_hedge_contradiction_or_none", "decision_notes",
                 "decision_confidence"]
LEAK = ["CONTEXT_VERIFIED", "REMAINS_UNDETERMINED", "ELIGIBLE", "UNRESOLVED", "PROVISIONAL", "VERIFIED_",
        "Exaggerated)", "Confusion)", "Non-sequitur)", "Inconsistent)", "Incomplete)", "EXAGGERATED)", "INCONSISTENT)"]
FORBIDDEN_CODE = re.compile(r"\b(highspy|linprog|milp\(|scipy\.optimize|from consequence|import consequence|openai|"
                            r"anthropic|transformers|roberta|google\.generativeai)\b", re.I)
FORBIDDEN_KEYS = {"regret", "feasibility_change", "optimal_solution", "x_star", "objective_value", "consequence"}


def protected_hashes():
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = lib4.sha256_file(p)
    return out


def load_outputs():
    j = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    return {"cohort": j("undetermined_cohort_manifest.json"), "ctx": load_jsonl(HERE / "full_context_reconstruction.jsonl"),
            "reasons": j("uncertainty_reason_analysis.json"), "ra": load_jsonl(HERE / "contextual_readjudications.jsonl"),
            "summary": j("contextual_readjudication_summary.json"), "effect": j("context_effect_comparison.json"),
            "diag": j("sampling_diagnostics.json"), "new_iv": load_jsonl(HERE / "new_intervention_candidates.jsonl"),
            "nonelig": j("noneligible_error_analysis.json"), "review": j("human_review_addendum.json"),
            "csvA": list(csv.DictReader(open(HERE / "reviewer_A_context_template.csv", newline=""))),
            "csvB": list(csv.DictReader(open(HERE / "reviewer_B_context_template.csv", newline=""))),
            "adj": load_jsonl(PATHS["adjudications"]), "plan": lib4.load_plan()}


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


def run_checks(o, baseline):
    R = []

    def add(cid, name, ok, detail=""):
        R.append({"id": cid, "name": name, "result": "PASS" if ok else "FAIL", "detail": str(detail)[:300]})

    und = [r["turn_id"] for r in o["adj"] if r["correctness_status"] == "UNDETERMINED"]
    cids = [r["turn_id"] for r in o["cohort"]["records"]]
    raids = [x["turn_id"] for x in o["ra"]]
    dev, ev = set(o["plan"]["selected"]["DEVELOPMENT"]), set(o["plan"]["selected"]["EVALUATION"])
    add("V1", "Cohort = exactly the 77 Task 2C-4 UNDETERMINED answers", cids == und and len(cids) == 77
        and raids == cids and [x["turn_id"] for x in o["ctx"]] == cids, len(cids))
    add("V2", "No duplicate candidates", len(set(cids)) == len(cids) and len(set(raids)) == len(raids))
    every = set(cids) | set(raids) | {it["turn_id"] for it in o["review"]["items"]} | {r["turn_id"] for r in o["csvA"]} \
        | {x["turn_id"] for x in o["new_iv"]}
    add("V3", "No EVALUATION leakage; all within the 110 DEVELOPMENT answers", not (every & ev) and every <= dev)
    adjmap = {r["turn_id"]: r for r in o["adj"]}
    add("V4", "Every conversation prefix ends exactly at the target answer (no later turns used)",
        all(x["prefix_ends_at_target"] and x["prefix"][-1]["user_answer"] == adjmap[x["turn_id"]]["user_answer"]
            and x["prefix"][-1]["client_turn"] == x["target_client_turn"]
            and all(p["client_turn"] < x["target_client_turn"] for p in x["prefix"][:-1]) for x in o["ctx"]))
    ctxmap = {x["turn_id"]: x for x in o["ctx"]}
    bad5 = []
    for x in o["ra"]:
        pre = {p["client_turn"]: p for p in ctxmap[x["turn_id"]]["prefix"]}
        for e in x["context_evidence"]:
            p = pre.get(e["turn"])
            fld = (p or {}).get("user_answer" if e.get("speaker", "user") == "user" else "agent_question") or ""
            if p is None or e["turn"] >= ctxmap[x["turn_id"]]["target_client_turn"] or e["span"] not in fld:
                bad5.append((x["turn_id"], e["turn"]))
    add("V5", "Every cited earlier turn exists, precedes the target and contains the span verbatim", not bad5, bad5)
    bad6 = []
    for x in o["ra"]:
        occ = {oc["occ_id"] for oc in ctxmap[x["turn_id"]]["gold_occurrence_index"]}
        for c in x["claims"]:
            refs = list(c.get("occ_ids", [])) + [c[k] for k in ("numerator_occ", "denominator_occ", "result_occ", "total_limit_occ") if k in c]
            refs += [a for pair in c.get("stated_less_than", []) for a in pair] + [v for _, v in c.get("question_values", [])]
            refs += c.get("objective_occs", []) + [oid for d in c.get("derivations", []) for oid in d["product_of"]]
            if "context_operand" in c:
                refs.append(c["context_operand"]["occ"])
            bad6 += [(x["turn_id"], r) for r in refs if r not in occ]
    add("V6", "Every Gold-IR parameter reference exists in the occurrence index", not bad6, bad6)
    bad7 = [(x["turn_id"], c["claim_id"]) for x in o["ra"] for c in x["claims"]
            if c["kind"] == "value" and not c.get("normalisation_trace")]
    bad7 += [(x["turn_id"], c["claim_id"]) for x in o["ra"] for c in x["claims"]
             if c["kind"] == "ratio_relation" and "stated_ratio" not in c]
    add("V7", "Every numeric normalisation carries explicit evidence/trace", not bad7, bad7)
    s = o["summary"]
    nc = collections.Counter(x["new_correctness_provisional"] for x in o["ra"])
    add("V8", "Reported counts reconcile with the 77-item cohort",
        s["n"] == 77 and s["M1_remaining_undetermined"]["k"] + s["M2_newly_correct"]["k"] + s["M3_newly_incorrect"]["k"]
        + s["M4_newly_partially_incorrect"]["k"] == 77 and s["M1_remaining_undetermined"]["k"] == nc["REMAINS_UNDETERMINED"]
        and sum(o["reasons"]["full_context_primary"].values()) == 77
        and sum(o["reasons"]["original_primary_immediate_context"].values()) == 77
        and sum(o["nonelig"]["counts"].values()) == nc["CONTEXT_VERIFIED_INCORRECT"] + nc["CONTEXT_PARTIALLY_INCORRECT"]
        and len(o["effect"]["rows"]) == 77)
    elig = {x["turn_id"] for x in o["ra"] if x["new_intervention_eligibility_provisional"] in
            ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL", "POTENTIALLY_ELIGIBLE_NEEDS_HUMAN_REVIEW")}
    add("V9", "Every proposed intervention is traceable to an incorrect value/sense claim",
        {x["turn_id"] for x in o["new_iv"]} == elig and all(any(c["kind"] in ("value", "number_word", "sense")
                                                                 and c["consistent_with_gold"] is False for c in x["claims"]) for x in o["new_iv"]))
    add("V10", "Original Task 2C-4 labels preserved verbatim in cohort and re-adjudications",
        all(r["original_task2c4_labels"] == {k: adjmap[r["turn_id"]][k] for k in r["original_task2c4_labels"]}
            and r["answer_sha256"] == lib4.sha256_text(adjmap[r["turn_id"]]["user_answer"]) for r in o["cohort"]["records"])
        and all(x["original_task2c4"]["correctness_status"] == "UNDETERMINED" for x in o["ra"])
        and o["cohort"]["source_sha256"] == lib4.sha256_file(PATHS["adjudications"]))
    if baseline is None:
        add("V11", "Protected files unchanged vs recorded baseline", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V11", "Protected files unchanged vs recorded baseline", not ch, f"n={len(now)} changed={ch[:5]}")
    code = "\n".join((HERE / f).read_text() for f in ("lib4a.py", "build_task2c4a.py"))
    badk = sorted((set(_keys(o["ra"])) | set(_keys(o["new_iv"]))) & FORBIDDEN_KEYS)
    add("V12", "No solver / LLM / classifier code; no consequence fields; no model files",
        not FORBIDDEN_CODE.search(code) and not badk and not [p for p in HERE.iterdir() if p.suffix in (".lp", ".mps")], badk)
    filled = [(r["review_item_id"], c) for r in o["csvA"] + o["csvB"] for c in DECISION_COLS if (r.get(c) or "").strip()]
    add("V13", "No fabricated human judgments (templates blank; no decisions/agreement; all NOT_REVIEWED)",
        not filled and o["review"]["human_decisions"] is None and o["review"]["agreement_statistics"] is None
        and all(x["human_review_status"] == "NOT_REVIEWED" for x in o["ra"]))
    txt = json.dumps(o["csvA"]) + json.dumps(o["csvB"])
    leaks = [t for t in LEAK if t in txt]
    add("V14", "Reviewer templates blind and complete (same items, different order, full prior context)",
        not leaks and sorted(r["review_item_id"] for r in o["csvA"]) == sorted(r["review_item_id"] for r in o["csvB"])
        == sorted(it["review_item_id"] for it in o["review"]["items"])
        and [r["review_item_id"] for r in o["csvA"]] != [r["review_item_id"] for r in o["csvB"]], leaks)
    add("V15", "Every judgment carries the provisional AI-analyst provenance", all(x["provenance"] == PROVENANCE for x in o["ra"]))
    need = {x["turn_id"] for x in o["ra"] if x["new_correctness_provisional"] != "REMAINS_UNDETERMINED"
            or x["new_intervention_eligibility_provisional"] != "NOT_ELIGIBLE"}
    sc = collections.Counter(it["scope"] for it in o["review"]["items"])
    add("V16", "Review addendum covers all changed / incorrect / eligible / unresolved items plus 5 controls; overlaps flagged",
        need <= {it["turn_id"] for it in o["review"]["items"]} and sc["CONTROL_NON_PARAMETRIC"] == 5
        and all(("overlaps_task2c4_review_item" in it) for it in o["review"]["items"]), dict(sc))
    bad17 = [x["turn_id"] for x in o["ra"] if (x["change_cause"] == "EARLIER_CONTEXT") != x["earlier_context_decisive"]
             or (x["earlier_context_decisive"] and not x["context_evidence"])
             or ((x["new_correctness_provisional"] == "REMAINS_UNDETERMINED") != (x["change_cause"] == "NONE"))]
    add("V17", "Change attribution: EARLIER_CONTEXT only with decisive cited turns; unchanged iff cause NONE", not bad17, bad17)
    add("V18", "Vocabulary: reason codes, correctness, eligibility, change causes",
        all(x["full_context_primary_reason"] in REASONS and x["original_reason_immediate_context"] in REASONS
            and all(sr in REASONS for sr in x["full_context_secondary_reasons"])
            and x["new_correctness_provisional"] in NEW_CORRECTNESS and x["new_intervention_eligibility_provisional"] in NEW_ELIGIBILITY
            and x["change_cause"] in CHANGE_CAUSES for x in o["ra"]))
    bad19 = [x["turn_id"] for x in o["ra"] if x["new_correctness_provisional"] in ("CONTEXT_VERIFIED_INCORRECT", "CONTEXT_PARTIALLY_INCORRECT")
             and x["new_intervention_eligibility_provisional"] == "NOT_ELIGIBLE" and x["noneligible_category"] is None]
    add("V19", "Every newly incorrect, non-eligible answer has an explicit non-eligibility category", not bad19, bad19)
    bad20 = [x["turn_id"] for x in o["ra"] for c in x["claims"]
             if c["kind"] in ("value", "number_word") and (c.get("stated_hedged") or c.get("representable") is False)
             and x["new_intervention_eligibility_provisional"] != "NOT_ELIGIBLE" and x["new_intervention_eligibility_provisional"] != "UNRESOLVED"]
    bad20 += [x["turn_id"] for x in o["ra"] if any(c.get("internally_contradictory") for c in x["claims"])
              and x["new_intervention_eligibility_provisional"] not in ("NOT_ELIGIBLE", "UNRESOLVED")]
    add("V20", "No intervention from hedged, unrepresentable or contradictory claims", not bad20, bad20)
    return R


def determinism_rerun():
    before = {n: lib4.sha256_file(HERE / n) for n in OUTPUTS}
    r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "build_task2c4a.py")], capture_output=True, text=True)
    after = {n: lib4.sha256_file(HERE / n) for n in OUTPUTS}
    return {"exit_code": r.returncode, "byte_identical": before == after,
            "changed": sorted(n for n in OUTPUTS if before[n] != after[n]), "output_sha256": after}


def main() -> int:
    bp = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bp.read_text())["files"] if bp.exists() else None
    det = determinism_rerun()
    checks = run_checks(load_outputs(), baseline)
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps(
        {"n_checks": len(checks), "n_pass": n, "n_fail": len(checks) - n, "checks": checks, "determinism_rerun": det}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f"  [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS; determinism byte-identical={det['byte_identical']}")
    return 0 if n == len(checks) and det["byte_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
