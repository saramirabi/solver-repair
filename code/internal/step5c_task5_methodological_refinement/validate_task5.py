#!/usr/bin/env python3
"""Step 5C Task 5 validation. run_checks(o, baseline) is pure (negative tests mutate o).
Run: python3 -I -B validate_task5.py
"""

import collections
import csv
import datetime
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
I = HERE.parent
T1, T2, T3, T4 = (I / d for d in ("step5c_task1_controlled_injection_100", "step5c_task2_consequence_aware_clarification",
                                  "step5c_task3_partial_model_clarification", "step5c_task4_evidence_consequence_clarification"))
sys.path.insert(0, str(HERE))
from protected import protected_hashes, sha  # noqa: E402

POLICY_FILES = ["policy_adapter.py", "b2_frozen.py", "b6v2_policies.py", "evidence_rules_v2.py"]
LEAK = re.compile(r"consequence_labels|injection_specifications|selected_conversations|gold_context|load_gold|gold_problem|task_informed|problem_statement|"
                  r"simulated_user|private_condition_keys|import evaluator|from evaluator|open\(|read_text|jsonl")
NORM = {"ACCEPT": "ACCEPT_PROVISIONAL", "CLARIFY": "CLARIFY_ANSWER", "ABSTAIN": "ABSTAIN", "ABSTAIN_INSUFFICIENT_INFORMATION": "ABSTAIN", "DEFER": "DEFER"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def load():
    cfg = yaml.safe_load((HERE / "evaluation_config.yaml").read_text())
    run = HERE / "harness_runs/dev100"
    return {"cfg": cfg, "src": {f: (HERE / f).read_text() for f in POLICY_FILES + ["evaluation_runner.py"]},
            "t1_src": (T1 / "s5_policies.py").read_text(), "libc": (T1 / "lib_c.py").read_text(),
            "verify": json.loads((HERE / "prior_experiment_verification.json").read_text()),
            "registry": json.loads((HERE / "policy_registry.json").read_text()), "efreeze": json.loads((HERE / "evidence_freeze.json").read_text()),
            "evalid_mtime": (HERE / "evidence_validation.json").stat().st_mtime if (HERE / "evidence_validation.json").exists() else None,
            "preds": jl(run / "predictions.jsonl"), "keys": json.loads((run / "private_condition_keys.json").read_text())["keys"],
            "t1pred": {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")},
            "b4": {p["condition_id"]: p for p in jl(T2 / "b4_policy_predictions.jsonl")},
            "b5": {p["condition_id"]: p for p in jl(T3 / "b5_e1_predictions.jsonl")},
            "b6": {p["condition_id"]: p for p in jl(T4 / "b6_policy_predictions.jsonl")},
            "r1prov": [r.get("provenance") for r in jl(T2 / "dialogue_only_reconstructed_models.jsonl")],
            "t4val": json.loads((T4 / "validation_results.json").read_text()),
            "mapstatus": json.loads((HERE / "mapping_validation_status.json").read_text()),
            "ann_header": next(csv.reader(open(HERE / "mapping_annotation_sample.csv"))), "ann_text": (HERE / "mapping_annotation_sample.csv").read_text(),
            "dev_eval": json.loads((HERE / "harness_dev_evaluation.json").read_text()) if (HERE / "harness_dev_evaluation.json").exists() else None,
            "freeze_manifest": json.loads((HERE / "experiment_freeze_manifest.json").read_text()) if (HERE / "experiment_freeze_manifest.json").exists() else None}


def run_checks(o, baseline):
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:300]})
    import policy_adapter as PA
    import evaluator as EV
    from evaluation_readiness_checks import readiness
    add("V1", "All key Task 1-4 results reproduced from raw frozen artifacts", o["verify"]["all_match"], o["verify"]["discrepancies"])
    x = {"prefix": [{"client_turn": 1, "agent": "a", "user": "u"}], "question": "q", "answer": "5"}
    rejected = []
    for bad in ("gold_ir", "gold_skeleton", "clean_answer", "injection_spec", "consequence_label", "condition_id", "counterpart_answer", "later_turns", "problem_statement"):
        try:
            PA.run_policy("B2", dict(x, **{bad: "LEAK"}))
        except ValueError:
            rejected.append(bad)
    add("V2", "Policy adapter rejects Gold IR / skeleton / correct answer / spec / labels / condition id / counterpart / future turns / statement as inputs",
        len(rejected) == 9, rejected)
    add("V3", "Agent models are blind dialogue-only reconstructions (no Gold skeleton)",
        all((p or "").startswith("CLAUDE_CODE_SUBAGENT_BLIND_RECONSTRUCTION") for p in o["r1prov"]) and "partial_models" in o["cfg"]["datasets"]["dev100"]["artifacts"]["r1_models"])
    hits = {f: sorted(set(LEAK.findall(o["src"][f]))) for f in POLICY_FILES}
    add("V4", "Policy-side modules reference no labels, specifications, Gold IR, statements, simulator or evaluator; read no files", not any(hits.values()), hits)
    rsrc = o["src"]["evaluation_runner.py"]
    add("V5", "Runner never reads labels/specifications and passes opaque keys only (no condition id / identity to policies)",
        '["labels"]' not in rsrc and "consequence_labels" not in rsrc and "injection_spec" not in rsrc and "condition_key(" in rsrc
        and all(re.fullmatch(r"K[0-9a-f]{16}", p["key"]) for p in o["preds"]) and not any(":INJ" in json.dumps(p) or ":CLEAN" in json.dumps(p) for p in o["preds"]))
    t4 = {c["id"]: c["result"] for c in o["t4val"]["checks"]}
    add("V6", "No clean/injected counterpart mixing: one condition per policy call; upstream mapper batches separated (Task 4 V3) and runner keys unique",
        t4.get("V3") == "PASS" and len({(p["policy_id"], p["key"]) for p in o["preds"]}) == len(o["preds"]))
    rd = {c["id"]: c["result"] for c in readiness(o["cfg"], "dev100")}
    add("V7", "No future turns; condition files carry no spec/label/clean-answer fields (readiness R4, R5)", rd.get("R4") == "PASS" and rd.get("R5") == "PASS", rd)
    reg_ok = rd.get("R1") == "PASS"
    ef = [f for f, h in o["efreeze"]["files"].items() if sha(HERE / f) != h]
    add("V8", "No threshold / rule / prompt change after freeze (registry hashes and evidence freeze intact)", reg_ok and not ef, ef)
    fake = [{"problem_id": "p1", "condition": "INJECTED", "target": "REQUIRED", "loss": 1.0, "pred": {"P": "DEFER"}},
            {"problem_id": "p1", "condition": "CLEAN", "target": "NOT_REQUIRED", "loss": 0.0, "pred": {"P": "ASK_MISSING_INFORMATION"}},
            {"problem_id": "p2", "condition": "INJECTED", "target": "REQUIRED", "loss": 1.0, "pred": {"P": "ASK_MISSING_INFORMATION"}},
            {"problem_id": "p2", "condition": "CLEAN", "target": "NOT_REQUIRED", "loss": 0.0, "pred": {"P": "ACCEPT_PROVISIONAL"}}]
    s = EV.secondary(fake, "P", r_rec=1.0, c=0.05)
    add("V9", "DEFER is not counted as clarification; information gathering is not counted as correction", s["recall"] == 0.0 and s["clean_fcr"] == 0.0
        and EV.problem_scores(fake, "P") == {"p1": 1, "p2": 1})
    add("V10", "Unresolved answers are not silently accepted (DEFER/ABSTAIN charged a forced verification; ASK charged without correction)",
        abs(s["model_based_utility_loss"] - (0.05 + 0.05 + (1.0 + 0.05) + 0.0) / 4) < 1e-12, s["model_based_utility_loss"])
    toy_cfg = json.loads(json.dumps(o["cfg"]))
    rd_toy = {c["id"]: c["result"] for c in readiness(toy_cfg, "toy")}
    add("V11", "Development problems cannot be reused as independent test problems (readiness R7 active for non-development datasets)",
        rd_toy.get("R7") == "PASS" and "R7" in rd)
    de = o["dev_eval"]
    ok12 = de is not None and de["per_policy"]["B2"]["n_required"] == 47 and abs(de["per_policy"]["B2"]["recall"] - o["verify"]["recomputed"]["task2"]["B2_recall_strict"]) < 1e-9 \
        and abs(de["per_policy"]["B6-H"]["clean_fcr"] - o["verify"]["recomputed"]["task4"]["B6H_fcr"]) < 1e-9 and de["per_policy"]["B2"]["n_clean"] == 90
    add("V12", "Evaluator denominators and metrics agree with the independent recomputation (47 required, 90 clean; B2 recall, B6-H FCR)", ok12)
    keys, mism = o["keys"], collections.Counter()
    for p in o["preds"]:
        if p["key"] not in keys:
            mism["unknown_key"] += 1
            continue
        cid = keys[p["key"]]["condition_id"]
        exp = {"B2": lambda: NORM[o["t1pred"][cid]["decisions"]["B2_RULES"]], "CLAUDE": lambda: NORM[o["t1pred"][cid]["decisions"]["CLAUDE_SUBAGENT"]],
               "B4-S1": lambda: NORM[o["b4"][cid]["B4_S1"]["decision"]],
               "B4-S1+B2": lambda: NORM[o["t1pred"][cid]["decisions"]["B2_RULES"]] if o["b4"][cid]["B4_S1"]["decision"].startswith("ABSTAIN") else NORM[o["b4"][cid]["B4_S1"]["decision"]],
               "B5-H": lambda: NORM[o["b5"][cid]["final"]["B5-H"]["immediate"]],
               "B6-E": lambda: o["b6"][cid]["decisions"]["B6-E"]["action"], "B6-EC": lambda: o["b6"][cid]["decisions"]["B6-EC"]["action"],
               "B6-H": lambda: o["b6"][cid]["decisions"]["B6-H"]["action"]}.get(p["policy_id"])
        if exp and exp() != p["action"]:
            mism[p["policy_id"]] += 1
    n_checked = sum(p["policy_id"] in ("B2", "CLAUDE", "B4-S1", "B4-S1+B2", "B5-H", "B6-E", "B6-EC", "B6-H") for p in o["preds"])
    add("V13", "Harness reproduces every frozen Task 1-4 decision on the development conditions (8 historical policies x 200)", n_checked == 1600 and not mism, dict(mism))
    add("V14", "Complete prediction logging without duplicates or failures (13 policies x 200)",
        len(o["preds"]) == 13 * 200 and all(p["status"] == "OK" for p in o["preds"]))
    t1b2 = o["t1_src"][o["t1_src"].index("def b2(prefix, question, answer):"):o["t1_src"].index("# ------------------------------------------------------------------------------------------- B3")].rstrip()
    add("V15", "B2 adapter is a verbatim copy of the Task 1 B2 code (incl. HEDGE and NUM_NOUN)", t1b2 in o["src"]["b2_frozen.py"]
        and re.search(r"^HEDGE = .*$", o["libc"], re.M).group(0) in o["src"]["b2_frozen.py"] and re.search(r"^NUM_NOUN = .*$", o["t1_src"], re.M).group(0) in o["src"]["b2_frozen.py"])
    hdr_ok = o["ann_header"] == ["item_id", "dialogue_before_answer", "agent_question", "user_answer", "agent_partial_model", "proposed_mapping"]
    add("V16", "Mapping validation honestly pending; annotation package blinded (no condition ids, labels, injection or policy fields)",
        o["mapstatus"]["status"] == "HUMAN_VALIDATION_PENDING" and "accuracy" not in o["mapstatus"] and hdr_ok
        and not re.search(r"CI-[0-9a-f]{8}|:INJ|:CLEAN|consequence_class|CLARIFY_ANSWER|ACCEPT_PROVISIONAL", o["ann_text"]))
    fz = datetime.datetime.fromisoformat(o["efreeze"]["frozen_at_utc"]).timestamp()
    add("V17", "Evidence rules v2 and hypotheses frozen before any v2 result on development data",
        o["evalid_mtime"] is not None and fz <= o["evalid_mtime"] and "research_hypotheses.md" in o["efreeze"]["files"] and o["efreeze"]["v2_run_on_development_data_before_freeze"] is False)
    add("V18", "Primary policy and comparator registered as pre-specified", o["registry"]["primary_policy"] == "B6-E-v2" and o["registry"]["primary_comparator"] == "B2")
    fm = o["freeze_manifest"]
    add("V19", "Freeze manifest present, hashes intact, status not falsely READY",
        fm is not None and all(sha((HERE / f).resolve()) == h for f, h in fm["files"].items()) and fm["freeze_status"] in ("CONDITIONAL_FREEZE", "NOT_READY"))
    md = (de or {}).get("mean_discrimination", {})
    add("V22", "Primary outcome is the amended paired net discrimination (B0 = B1 = 0 by construction) with the superseded outcome still reported",
        de is not None and "discrimination" in de.get("primary_definition", "") and md.get("B0") == 0 and md.get("B1") == 0
        and de.get("superseded_original_H1_per_problem_accuracy") is not None and (HERE / "preregistration_amendment_A1.md").exists())
    if baseline is None:
        add("V20", "Protected artifacts unchanged", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V20", f"Protected artifacts unchanged (Tasks 1-4 and earlier; {len(baseline)} files)", not ch, ch[:5])
    return R


def main():
    bp = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bp.read_text())["files"] if bp.exists() else None
    import evaluation_runner
    try:
        sys.argv = ["evaluation_runner.py", "--dataset", "eval300"]
        evaluation_runner.main()
        sealed_ok = False
    except SystemExit as e:
        sealed_ok = "sealed" in str(e)
    checks = run_checks(load(), baseline)
    checks.append({"id": "V21", "name": "Runner refuses the sealed independent dataset without approval", "result": "PASS" if sealed_ok else "FAIL", "detail": ""})
    checks.sort(key=lambda c: int(c["id"][1:]))
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "checks": checks}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
