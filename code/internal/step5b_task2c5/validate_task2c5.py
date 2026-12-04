#!/usr/bin/env python3
"""Task 2C-5 validation: 20 checks + byte-identical determinism rerun of both build stages.

Run: python3 -I -B validate_task2c5.py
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
from lib5 import AUTHORIZED, CATEGORIES, ELIGIBILITY, IJCAI, PARAM_KINDS, PATHS, PROVENANCE, lib4, load_jsonl  # noqa: E402

PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*",
                   "internal/step5a_task7a/**/*", "internal/step5b/**/*", "internal/step5b_task2b/**/*",
                   "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*", "internal/step5b_task2c3/**/*",
                   "internal/step5b_task2c4/**/*", "internal/step5b_task2c4a/**/*",
                   "external/nl4opt-competition/generation_data/*.jsonl", "step*.md", "step*.json", "README.md"]
OUTPUTS = ["injection_inventory.json", "evaluation_seal_manifest.json", "partition_access_accounting.json",
           "development_injected_error_targets.jsonl", "development_injected_target_adjudications.jsonl",
           "injected_target_adjudication_summary.json", "provisional_intervention_specs.jsonl",
           "noneligible_mathematical_errors.json", "human_review_package_2c5.json",
           "reviewer_A_2c5_template.csv", "reviewer_B_2c5_template.csv"]
TEXT_KEYS = {"injected_answer_verbatim", "injected_answer_without_annotation", "user_answer", "agent_question",
             "prefix", "preceding_agent_question", "official_statement"}
LEAK = ["VERIFIED_", "ELIGIBLE", "INJECTION_NOT_REALIZED", "UNDETERMINED", "PROVISIONAL", "(Exaggerated)", "(Confusion)",
        "(Non-Sequitur)", "(Non-sequitur)", "(Inconsistent)", "(Incomplete)", "(Too Much Information)", "Distract",
        "validator", "NON-SEQUITUR", "TOO MUCH INFORMATION", "EXAGGERATED", "INCONSISTENT"]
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
    return {"inv": j("injection_inventory.json"), "seal": j("evaluation_seal_manifest.json"),
            "acc": j("partition_access_accounting.json"), "targets": load_jsonl(HERE / "development_injected_error_targets.jsonl"),
            "adj": load_jsonl(HERE / "development_injected_target_adjudications.jsonl"),
            "summary": j("injected_target_adjudication_summary.json"), "specs": load_jsonl(HERE / "provisional_intervention_specs.jsonl"),
            "review": j("human_review_package_2c5.json"),
            "csvA": list(csv.DictReader(open(HERE / "reviewer_A_2c5_template.csv", newline=""))),
            "csvB": list(csv.DictReader(open(HERE / "reviewer_B_2c5_template.csv", newline=""))),
            "plan": json.loads(PATHS["plan"].read_text())}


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

    inv, convs = o["inv"], o["inv"]["conversations"]
    add("V1", "Inventory covers exactly the 1,121 canonical conversations (1,101 Gemini + 20 GPT)",
        len(convs) == 1121 and len({c["conversation_id"] for c in convs}) == 1121 and inv["by_source"] == {"gemini": 1101, "gpt": 20})
    st = collections.Counter(c["annotation_status"] for c in convs)
    add("V2", "Annotation statuses and counts reconcile (v1 recorded = 1,048 over 1,121 conversations)",
        sum(st.values()) == 1121 and inv["n_injection_annotations"] == sum(len(c["injection_annotations"]) for c in convs) == 1048
        and dict(st) == inv["annotation_status_counts"], dict(st))
    add("V3", "Content access is AUTHORIZED exactly for DEVELOPMENT / PILOT_DEVELOPMENT conversations",
        all((c["content_access"] == "AUTHORIZED_DEVELOPMENT") == (c["partition"] in AUTHORIZED) for c in convs))
    add("V4", "No problem-level DEVELOPMENT/EVALUATION overlap; no cross-partition duplicate statements",
        not o["acc"]["problem_level_partition_overlap"] and not o["acc"]["duplicate_official_statements"]["cross_partition_groups"])
    sealed_keys = set(_keys(o["seal"])) | set(_keys([{k: v for k, v in c.items() if k != "zero_tag_investigation"} for c in convs if c["content_access"] != "AUTHORIZED_DEVELOPMENT"]))
    add("V5", "Seal manifest = the 188 frozen EVALUATION ids, metadata and hashes only",
        [r["turn_id"] for r in o["seal"]["records"]] == o["plan"]["selected"]["EVALUATION"] and not (sealed_keys & TEXT_KEYS)
        and all(c.get("annotations_v2") is None and isinstance(c.get("zero_tag_investigation", ""), str) for c in convs if c["content_access"] != "AUTHORIZED_DEVELOPMENT"))
    auth = {c["conversation_id"] for c in convs if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    every = [t["conversation_id"] for t in o["targets"]] + [r["conversation_id"] for r in o["adj"]] \
        + [it["turn_id"].rsplit(":", 1)[0] for it in o["review"]["items"]] + [r["turn_id"].rsplit(":", 1)[0] for r in o["csvA"]]
    add("V6", "No sealed (EVALUATION/UNALIGNED) conversation appears in any content-bearing output",
        set(every) <= auth and not (set(r["turn_id"] for r in o["adj"]) & set(o["plan"]["selected"]["EVALUATION"])))
    v2 = [a["turn_id"] for c in convs if c["content_access"] == "AUTHORIZED_DEVELOPMENT" for a in c["annotations_v2"]]
    tids = [t["turn_id"] for t in o["targets"]]
    add("V7", "Primary candidates = exactly the injection-annotated answers of authorised conversations, once each",
        sorted(v2) == sorted(tids) and len(set(tids)) == len(tids) == 281, len(tids))
    add("V8", "Every prefix ends before the target answer; later turns only counted",
        all(all(p["client_turn"] < t["target_client_turn"] for p in t["prefix"]) and len(t["prefix"]) == t["target_client_turn"] - 1
            and isinstance(t["n_later_turns_not_used"], int) for t in o["targets"]))
    add("V9", "Every target adjudicated exactly once with in-vocabulary labels",
        [r["turn_id"] for r in o["adj"]] == tids and all(r["category"] in CATEGORIES and r["intervention_eligibility"] in ELIGIBILITY for r in o["adj"]))
    bad = []
    for r in o["adj"]:
        wrong = [c for c in r["claims"] if c["kind"] in PARAM_KINDS and c.get("consistent_with_gold") is False]
        if r["intervention_eligibility"] in ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE"):
            if len(wrong) != 1 or wrong[0].get("stated_hedged") or wrong[0].get("analyst_hedge") or not wrong[0]["cites_all_occurrences"] \
                    or any(c.get("internally_contradictory") for c in r["claims"]):
                bad.append(r["turn_id"])
        if r["category"] in ("VERIFIED_NONMATHEMATICAL_ERROR", "INJECTION_NOT_REALIZED") and (wrong or r["intervention_eligibility"] != "NOT_ELIGIBLE_NO_MATH_ERROR"):
            bad.append(r["turn_id"])
    add("V10", "Eligibility rules hold on stored claims (single = one unhedged all-occurrence incorrect claim; no-math => not eligible)", not bad, bad)
    bad11 = [r["turn_id"] for r in o["adj"] if r["joint_scenario_D1"] == "ELIGIBLE_ANSWER_LEVEL" and r["intervention_eligibility"] == "MULTI_PARAMETER_REQUIRES_PROTOCOL"
             and any(c.get("stated_hedged") or c.get("analyst_hedge") or c.get("representable") is False
                     for c in r["claims"] if c["kind"] in PARAM_KINDS and c.get("consistent_with_gold") is False)]
    add("V11", "Joint-scenario multi-parameter items contain no hedged or unrepresentable component", not bad11, bad11)
    joint = {r["turn_id"] for r in o["adj"] if r["joint_scenario_D1"] == "ELIGIBLE_ANSWER_LEVEL"}
    add("V12", "Specs = joint-scenario set; declarative, provisional, traceable to incorrect claims",
        {s["parent_answer_turn_id"] for s in o["specs"]} == joint and len(o["specs"]) == len(joint)
        and all(s["materialised"] is False and s["changes"] and s["status"].startswith("PROVISIONAL") for s in o["specs"]))
    add("V13", "Injection labels and validator predictions stored only as selection/supplementary metadata; INJECTION_NOT_REALIZED exists",
        all("injection_label_used_only_to_select" in r and "validator_prediction_supplementary" in r and "injection_category" not in r for r in o["adj"])
        and any(r["category"] == "INJECTION_NOT_REALIZED" for r in o["adj"]))
    add("V14", "All judgments provisional AI-analyst; none human-reviewed",
        all(r["provenance"] == PROVENANCE and r["human_review_status"] == "NOT_REVIEWED" for r in o["adj"]))
    need = {r["turn_id"] for r in o["adj"] if r["category"] != "VERIFIED_NONMATHEMATICAL_ERROR"}
    sc = collections.Counter(i["scope"] for i in o["review"]["items"])
    add("V15", "Review package covers every non-trivial item plus non-mathematical controls; no decisions",
        need <= {i["turn_id"] for i in o["review"]["items"]} and sc["CONTROL_NONMATHEMATICAL"] > 0
        and o["review"]["human_decisions"] is None and o["review"]["agreement_statistics"] is None, dict(sc))
    txt = json.dumps(o["csvA"]) + json.dumps(o["csvB"])
    leaks = [t for t in LEAK if t in txt]
    filled = [r for r in o["csvA"] + o["csvB"] if any((r.get(c) or "").strip() for c in ("reviewer_code", "decision_category", "decision_eligibility", "decision_notes"))]
    add("V16", "Reviewer templates blind (no labels, tags, validator, AI judgments), blank, same items, different order",
        not leaks and not filled and sorted(r["review_item_id"] for r in o["csvA"]) == sorted(r["review_item_id"] for r in o["csvB"])
        == sorted(i["review_item_id"] for i in o["review"]["items"]) and [r["review_item_id"] for r in o["csvA"]] != [r["review_item_id"] for r in o["csvB"]], leaks)
    s = o["summary"]
    add("V17", "Summary counts reconcile with adjudications",
        s["n_targets"] == len(o["adj"]) == sum(s["category"].values())
        and s["category"] == dict(collections.Counter(r["category"] for r in o["adj"]))
        and s["joint_scenario_D1"]["k"] == len(joint))
    if baseline is None:
        add("V18", "Protected files unchanged vs recorded baseline", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V18", "Protected files unchanged vs recorded baseline", not ch, f"n={len(now)} changed={ch[:5]}")
    code = "\n".join((HERE / f).read_text() for f in ("lib5.py", "build_stage1.py", "build_task2c5.py"))
    badk = sorted((set(_keys(o["adj"])) | set(_keys(o["specs"]))) & FORBIDDEN_KEYS)
    add("V19", "No solver / LLM / classifier code; no consequence fields; no model files",
        not FORBIDDEN_CODE.search(code) and not badk and not [p for p in HERE.iterdir() if p.suffix in (".lp", ".mps")], badk)
    multi = {m["conversation_id"] for m in inv["multiple_annotation_conversations"]}
    zero_auth = [c for c in convs if c.get("annotation_status_v2") == "NO_IDENTIFIABLE_TARGET"]
    add("V20", "Multiple-annotation and no-target conversations reported, never substituted",
        multi == {"gemini:dev:48", "gemini:train:565"} and all(c["conversation_id"] not in {t["conversation_id"] for t in o["targets"]} for c in zero_auth)
        and len(zero_auth) == inv["authorised_v2_status_counts"].get("NO_IDENTIFIABLE_TARGET", 0))
    return R


def determinism_rerun():
    before = {n: lib4.sha256_file(HERE / n) for n in OUTPUTS}
    codes = [subprocess.run([sys.executable, "-I", "-B", str(HERE / f)], capture_output=True, text=True).returncode
             for f in ("build_stage1.py", "build_task2c5.py")]
    after = {n: lib4.sha256_file(HERE / n) for n in OUTPUTS}
    return {"exit_codes": codes, "byte_identical": before == after, "changed": sorted(n for n in OUTPUTS if before[n] != after[n]),
            "output_sha256": after}


def main() -> int:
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
