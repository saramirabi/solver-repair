#!/usr/bin/env python3
"""Task 2C-6 validation: deterministic checks + byte-identical rerun.  Run: python3 -I -B validate_task2c6.py"""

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
import injection_detector_v3 as D  # noqa: E402
from lib6 import IJCAI, T2C5, CM, authorised_conversations, inventory, lib4, lib5, load_authorised_turns, load_jsonl  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402

PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*", "internal/step5a_task7a/**/*",
                   "internal/step5b/**/*", "internal/step5b_task2b/**/*", "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*",
                   "internal/step5b_task2c3/**/*", "internal/step5b_task2c4/**/*", "internal/step5b_task2c4a/**/*",
                   "internal/step5b_task2c5/**/*", "external/nl4opt-competition/generation_data/*.jsonl", "step*.md", "step*.json", "README.md"]
OUTPUTS = ["injection_detector_test_cases.json", "injection_detector_validation.json", "partition_integrity_v3.json",
           "development_error_reassessment.jsonl", "development_intervention_funnel.json", "human_review_master_manifest.json",
           "consolidated_reviewer_A_template.csv", "consolidated_reviewer_B_template.csv", "adjudication_form_template.csv"]
DECISION_COLS = ["reviewer_code", "review_date", "decision_correctness", "decision_error_type", "decision_mapped_occurrence_ids",
                 "decision_stated_value", "decision_intervention_eligibility", "decision_hedge_contradiction_extreme_or_none",
                 "decision_notes", "decision_confidence"]
FORBIDDEN_CODE = re.compile(r"\b(highspy|linprog|milp\(|scipy\.optimize|from consequence|import consequence|openai|anthropic|"
                            r"transformers|roberta|google\.generativeai)\b", re.I)


def protected_hashes():
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = lib4.sha256_file(p)
    return out


def load_outputs():
    j = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    return {"cases": j("injection_detector_test_cases.json"), "dval": j("injection_detector_validation.json"),
            "pi": j("partition_integrity_v3.json"), "re": load_jsonl(HERE / "development_error_reassessment.jsonl"),
            "fun": j("development_intervention_funnel.json"), "man": j("human_review_master_manifest.json"),
            "A": list(csv.DictReader(open(HERE / "consolidated_reviewer_A_template.csv", newline=""))),
            "B": list(csv.DictReader(open(HERE / "consolidated_reviewer_B_template.csv", newline=""))),
            "adjf": list(csv.DictReader(open(HERE / "adjudication_form_template.csv", newline=""))),
            "adj5": {r["turn_id"]: r for r in load_jsonl(T2C5 / "development_injected_target_adjudications.jsonl")},
            "memo": (HERE / "protocol_decision_memorandum.md").read_text(), "inv": inventory()}


def run_checks(o, baseline, deep=True):
    R = []

    def add(cid, name, ok, detail=""):
        R.append({"id": cid, "name": name, "result": "PASS" if ok else "FAIL", "detail": str(detail)[:300]})

    convs = o["inv"]["conversations"]
    auth = {c["conversation_id"] for c in convs if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    pc = o["pi"]["conversations_by_partition"]
    add("C1", "Canonical inventory reconciles (1,121 = authorised + EVALUATION + UNALIGNED; partitions recompute)",
        len(convs) == 1121 and sum(pc.values()) == 1121 and o["pi"]["content_access"] == {"authorised": 287, "sealed": 834}
        and not o["pi"]["recomputed_vs_recorded_mismatches"], pc)
    acc = o["dval"]["observed_format_accuracy"]
    add("C2", "Detector v3 correct on every observed authorised format and synthetic case; identical to 2C-5 targets",
        acc["all_pass"] and acc["false_positive"] == 0 and acc["false_negative"] == 0 and o["dval"]["synthetic_cases_all_pass"]
        and not o["dval"]["agreement_with_task2c5_v2"]["mismatches"] and o["dval"]["n_conversations"] == 287 and not o["cases"]["unlabelled_observed_contents"], acc)
    det_src = (HERE / "injection_detector_v3.py").read_text()
    add("C3", "No validator-based target selection (detector has no validator input; every reassessed target located by v3)",
        "validator" not in det_src.lower().replace("no llm, classifier or validator input", "")
        and all(r["checks"]["annotation_located_by_v3"] or r["checks"]["gpt_metadata_turns"] for r in o["re"]))
    zero = set(o["dval"]["zero"])
    add("C4", "No arbitrary substitution: ZERO conversations have no target; MULTIPLE lists every annotation",
        not ({r["conversation_id"] for r in o["re"]} & zero)
        and all(len(r["target_turn_ids"]) >= 2 for r in o["dval"]["per_conversation"] if r["status"] == "MULTIPLE")
        and all(not r["target_turn_ids"] for r in o["dval"]["per_conversation"] if r["status"] == "ZERO"))
    content_ids = [r["turn_id"] for r in o["re"]] + [r["turn_id"] for r in o["A"]] + [r["turn_id"] for r in o["adjf"]] \
        + [c["example"]["turn_id"] for c in o["cases"]["observed_cases"]] + [it["turn_id"] for it in o["man"]["items"]]
    add("C5", "No EVALUATION / UNALIGNED content in any content-bearing output",
        all(t.rsplit(":", 1)[0] in auth for t in content_ids) and {r["conversation_id"] for r in o["dval"]["per_conversation"]} <= auth)
    bad6 = []
    for r in o["A"] + o["B"]:
        k = int(r["turn_id"].rsplit(":", 1)[1][1:]) if r["turn_id"].startswith("gemini") else None
        if k is not None and any(int(x) >= k for x in re.findall(r"^\[c(\d+)\]", r["prior_dialogue_up_to_target"], re.M)):
            bad6.append(r["turn_id"])
    add("C6", "No future-turn leakage (prefixes end before the target; reassessment uses no later turn)",
        not bad6 and all(r["checks"]["later_turns_used"] is False for r in o["re"]), bad6)
    ids = [r["turn_id"] for r in o["re"]]
    mids = [i["turn_id"] for i in o["man"]["items"]]
    add("C7", "No duplicate ids (reassessment, review manifest, templates)",
        len(ids) == len(set(ids)) and len(mids) == len(set(mids)) and len(o["A"]) == len({r["review_item_id"] for r in o["A"]}))
    add("C8", "No cross-partition problem overlap", not o["pi"]["problem_level_overlap"])
    add("C9", "Original Task 2C-5 adjudications not overwritten (reassessment echoes them; changes only in new layer)",
        all(r["task2c5"]["category"] == o["adj5"][r["turn_id"]]["category"]
            and r["task2c5"]["intervention_eligibility"] == o["adj5"][r["turn_id"]]["intervention_eligibility"] for r in o["re"])
        and all(r["status"].startswith("PROPOSED") for r in o["re"]) and len(ids) == 77)
    pend = re.findall(r"\| D[1-7] \|[^\n]*\| (PENDING_USER_APPROVAL|APPROVED)[^\n]*\|", o["memo"])
    add("C10", "No unapproved protocol change (D1–D7 all PENDING_USER_APPROVAL; reassessment proposed only)",
        pend == ["PENDING_USER_APPROVAL"] * 7 and "APPROVED" not in o["memo"].replace("PENDING_USER_APPROVAL", ""), pend)
    bad11, bad13 = [], []
    if deep:
        gold, ov = CM.load_gold_all(), load_overrides(CM.PATHS["overrides"])
        tg = {t["turn_id"]: t for t in load_jsonl(T2C5 / "development_injected_error_targets.jsonl")}
        cmap = {c["conversation_id"]: c for c in authorised_conversations(o["inv"])}
        for r in o["re"]:
            turns, _ = load_authorised_turns(cmap[r["conversation_id"]])
            ans = next(t["answer"] for t in turns if t["k"] == tg[r["turn_id"]]["target_client_turn"])
            ctx = lib5.target_context(tg[r["turn_id"]], gold, ov)
            occ = {x.occ_id for x in ctx["occ"]} if ctx else set()
            for c in r["claims_summary"]:
                if c.get("stated_raw") and c["stated_raw"] not in ans:
                    bad11.append((r["turn_id"], c["claim_id"]))
                if r["mapping_unique"] is True and any(oid not in occ for oid in (c.get("occ_ids") or [])):
                    bad13.append((r["turn_id"], c["claim_id"]))
    add("C11", "No invented numerical values (every stated span verbatim in the canonical answer)", not bad11, bad11)
    filled = [r for r in o["A"] + o["B"] if any((r.get(c) or "").strip() for c in DECISION_COLS)]
    filled_adj = [r for r in o["adjf"] if any((v or "").strip() for k, v in r.items() if k not in ("review_item_id", "turn_id"))]
    add("C12", "No fabricated human annotations (templates and adjudication form blank; no decisions/agreement)",
        not filled and not filled_adj and o["man"]["human_decisions"] is None and o["man"]["agreement_statistics"] is None
        and all(r["human_review_status"] == "NOT_REVIEWED" for r in o["re"]))
    add("C13", "Every unique mapping is supported by existing Gold-IR occurrences", not bad13, bad13)
    st = {s["step"]: s["n"] for s in o["fun"]["steps"]}
    math_n = sum(r["task2c6_proposed"]["correctness"] in ("MATHEMATICAL_ERROR", "PARTIALLY_INCORRECT") for r in o["re"])
    lab = o["fun"]["by_injection_label"]
    add("C14", "Every funnel count reconciles with its denominator and the per-label breakdown",
        st[4] == math_n and st[1] >= st[2] and st[3] >= st[4] >= st[5] >= st[7] >= st[6] and st[7] == st[8] + st[9] and st[10] == 0
        and sum(v["inspected"] for v in lab.values()) == st[3] and sum(v["mathematical_or_partial"] for v in lab.values()) == st[4]
        and sum(o["fun"]["losses_among_mathematical_errors"].values()) == 77 - st[7], st)
    if baseline is None:
        add("C15", "Protected artifacts unchanged vs baseline", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("C15", "Protected artifacts unchanged vs baseline", not ch, f"n={len(now)} changed={ch[:5]}")
    code = "\n".join((HERE / f).read_text() for f in ("lib6.py", "injection_detector_v3.py", "build_detector_validation.py", "build_task2c6.py"))
    add("C16", "No solver / LLM / classifier use; templates blind (no annotation, AI label, validator or priority)",
        not FORBIDDEN_CODE.search(code) and o["man"]["consolidated_templates_check"]["annotations_hidden"]
        and o["man"]["consolidated_templates_check"]["no_ai_labels_or_validator"])
    return R


def determinism_rerun():
    before = {n: lib4.sha256_file(HERE / n) for n in OUTPUTS}
    codes = [subprocess.run([sys.executable, "-I", "-B", str(HERE / f)], capture_output=True, text=True).returncode
             for f in ("build_detector_validation.py", "build_task2c6.py")]
    after = {n: lib4.sha256_file(HERE / n) for n in OUTPUTS}
    return {"exit_codes": codes, "byte_identical": before == after, "changed": sorted(n for n in OUTPUTS if before[n] != after[n]),
            "output_sha256": after, "detector_v3_sha256": lib4.sha256_file(HERE / "injection_detector_v3.py")}


def main():
    bp = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bp.read_text())["files"] if bp.exists() else None
    det = determinism_rerun()
    checks = run_checks(load_outputs(), baseline)
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "n_fail": len(checks) - n,
                                                              "checks": checks, "determinism_rerun": det}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f"  [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS; determinism byte-identical={det['byte_identical']}")
    return 0 if n == len(checks) and det["byte_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
