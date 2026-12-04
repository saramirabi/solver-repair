#!/usr/bin/env python3
"""Step 5C Task 4 — Phase J validation. Run: python3 -I -B validate_t4.py
run_checks(o, baseline) is pure (used by negative tests); main() adds the byte-identical rerun check (V19)."""

import collections
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T3 = HERE.parent / "step5c_task3_partial_model_clarification"
sys.path.insert(0, str(HERE))
from protected import protected_hashes, sha  # noqa: E402
from semantic_mapper import token_value, verbatim  # noqa: E402

POLICY = ["b6_policy.py", "semantic_mapper.py", "evidence_extractor.py", "consequence_module.py", "information_acquisition.py"]
LEAK = re.compile(r"gold_context|load_gold|gold_problem|consequence_labels|injection_specifications|selected_conversations|policy_predictions|"
                  r"new_ir_raw|task_informed|problem_statement|nominal_family|clean_control|injected_conversations|simulated_user|\.rec\[|open\(|read_text|jsonl")
OK_IMPORTS = {"__future__", "json", "re", "sys", "time", "pathlib", "d1_models", "pm5", "consequence_module", "evidence_extractor", "information_acquisition", "semantic_mapper"}
RERUN = {"f_run.py": ["b6_policy_predictions.jsonl", "semantic_mapping_results.jsonl", "evidence_results.jsonl", "consequence_estimates.jsonl",
                      "question_selection_results.jsonl", "dialogue_continuation_results.jsonl"],
         "g_evaluate.py": ["b6_evaluation_results.json", "b6_eventual_results.json", "b6_bootstrap_ci.json", "b6_statistical_comparisons.json",
                           "paired_decision_analysis.json", "evidence_pair_analysis.json", "mapping_validation.json", "b6_ablation_results.json", "b6_failure_analysis.json"],
         "h_audits.py": ["consequence_module_validation.json", "question_type_audit.json", "simulation_validation.json"]}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def load():
    j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    return {"src": {f: (HERE / f).read_text() for f in POLICY + ["f_run.py", "simulated_user.py"]},
            "lib_c": (T1 / "lib_c.py").read_text(),
            "conds": jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl"),
            "t1pred": jl(T1 / "policy_predictions.jsonl"), "labels": jl(T1 / "consequence_labels.jsonl"),
            "r1": {p["conversation_id"]: p["model"] for p in jl(T3 / "partial_models.jsonl")},
            "min": {b: j(HERE / f"semantic_mapper_io/mapper_input_batch{b}.json")["cases"] for b in (1, 2)},
            "mout": {b: j(HERE / f"semantic_mapper_io/mapper_output_batch{b}.json")["cases"] for b in (1, 2)},
            "idmap": j(HERE / "semantic_mapper_case_mapping.json")["mapping"],
            "maps": jl(HERE / "semantic_mapping_results.jsonl"), "evs": jl(HERE / "evidence_results.jsonl"), "cons": jl(HERE / "consequence_estimates.jsonl"),
            "pred": jl(HERE / "b6_policy_predictions.jsonl"), "cont": jl(HERE / "dialogue_continuation_results.jsonl"),
            "eval": j(HERE / "b6_evaluation_results.json"), "qaud": j(HERE / "question_type_audit.json"), "sim": j(HERE / "simulation_validation.json"),
            "freeze": j(HERE / "b6_freeze.json"), "mfreeze": j(HERE / "semantic_mapper_freeze.json"),
            "eval_mtime": min((HERE / f).stat().st_mtime for f in ("b6_policy_predictions.jsonl", "b6_evaluation_results.json"))}


def run_checks(o, baseline):
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:300]})

    conds = {c["condition_id"]: c for c in o["conds"]}
    text = {cid: "\n".join(f"{t['agent']}\n{t['user']}" for t in c["dialogue_prefix"]) + "\n" + c["question"] + "\n" + c["answer"] for cid, c in conds.items()}
    hits = {f: sorted(set(LEAK.findall(o["src"][f]))) for f in POLICY}
    imps = {f: set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", o["src"][f], re.M)) for f in POLICY}
    add("V1", "No Gold IR leakage: policy modules read no files, reference no evaluation/label/specification/simulator identifiers, import only agent-side tooling",
        not any(hits.values()) and all(v <= OK_IMPORTS for v in imps.values()), {"hits": hits, "bad_imports": {f: sorted(v - OK_IMPORTS) for f, v in imps.items() if v - OK_IMPORTS}})
    keys_ok = all(set(c) == {"case_id", "dialogue_so_far", "agent_question", "user_answer", "agent_partial_model"} for b in o["min"].values() for c in b)
    skel_ok = all(c["agent_partial_model"] in (None, {k: o["r1"][conds[o["idmap"][c["case_id"]]]["conversation_id"]].get(k) for k in ("variables", "objective", "constraints")})
                  for b in o["min"].values() for c in b)
    add("V2", "No Gold IR skeleton: mapper inputs carry only S1 text and the agent's own R1 partial model (blind, dialogue-only)", keys_ok and skel_ok)
    batch_of = {o["idmap"][c["case_id"]]: b for b, cs in o["min"].items() for c in cs}
    clash = [cid for cid, b in batch_of.items() if batch_of.get(cid.replace(":INJ", ":CLEAN") if cid.endswith(":INJ") else cid.replace(":CLEAN", ":INJ")) == b]
    own = [c["case_id"] for b in o["min"].values() for c in b if c["user_answer"] != conds[o["idmap"][c["case_id"]]]["answer"]]
    add("V3", "No clean/injected counterpart leakage (pair members in different mapper batches; each input holds only its own answer)", not clash and not own, clash[:3] + own[:3])
    bad4 = [cid for cid, c in conds.items() if any(t.get("client_turn", 0) >= c["site_client_turn"] for t in c["dialogue_prefix"])]
    bad4 += [c["case_id"] for b in o["min"].values() for c in b if len(c["dialogue_so_far"]) != len(conds[o["idmap"][c["case_id"]]]["dialogue_prefix"])]
    add("V4", "No future-turn leakage (prefix turns precede the target turn; mapper saw the same prefix)", not bad4, bad4[:5])
    f_run = o["src"]["f_run.py"]
    add("V5", "No original task statement in S1 (policy never references it; statement-based R2 reaches only the simulator)",
        "problem_statement" not in json.dumps(o["min"]) and "SimulatedUser(r2.get" in f_run and "B.decide(pm.get" in f_run and "r2" not in f_run.split("B.decide(")[1].split(")")[0])
    bad6 = []
    for m in o["maps"]:
        for s in m.get("source_spans") or []:
            if s and not verbatim(s, text[m["condition_id"]]):
                bad6.append((m["condition_id"], s[:40]))
    for e in o["evs"]:
        for it in e["items"]:
            if it["subtype"] in ("E3_negative", "E3_percent_over_100", "E5_hedge", "E5_self_correction") and not verbatim(it["span"], conds[e["condition_id"]]["answer"]):
                bad6.append((e["condition_id"], it["subtype"]))
            if not it.get("span") or not it.get("target_parameter") or not it.get("explanation") or it.get("indicates") not in ("POSSIBLE_INCORRECTNESS", "AMBIGUITY", "MISSING_INFORMATION"):
                bad6.append((e["condition_id"], "incomplete evidence item"))
    add("V6", "Exact source-span provenance (mapping spans verbatim in S1 text; evidence items complete with verbatim spans)", not bad6, bad6[:5])
    bad7 = []
    for m in o["maps"]:
        ans = conds[m["condition_id"]]["answer"]
        for raw in (m["detail"].get("applied") or []):
            if not str(raw).startswith("NEW") and (raw.lower() not in ans.lower() or token_value(raw) is None):
                bad7.append((m["condition_id"], raw))
        if m["mapping_stage"] == "1_deterministic":
            for a in m["detail"].get("assigned") or []:
                pass
    for b in o["mout"].values():
        for r in b:
            ans = conds[o["idmap"][r["case_id"]]]["answer"]
            for q in r.get("quantities") or []:
                tv = token_value(q.get("raw"))
                if q.get("raw") and q["raw"].lower() in ans.lower() and tv is not None and q.get("value") is not None and abs(float(q["value"]) - tv) > 1e-6 * max(1, abs(tv)):
                    if q["raw"] in json.dumps([m["detail"].get("applied") for m in o["maps"] if m["condition_id"] == o["idmap"][r["case_id"]]]):
                        bad7.append((r["case_id"], q["raw"]))
    add("V7", "No fabricated parameter values (every applied answer value is a number token written in that answer)", not bad7, bad7[:5])
    bad8 = []
    for m in o["maps"]:
        amb = {a["raw"] for a in m["detail"].get("ambiguous") or []}
        if amb & set(m["detail"].get("applied") or []):
            bad8.append((m["condition_id"], "ambiguous quantity applied"))
        if m["mapping_status"] == "AMBIGUOUS" and m["answer_slots"]:
            bad8.append((m["condition_id"], "AMBIGUOUS with slots"))
        if m["mapping_status"] == "MAPPED" and m["mapping_stage"] == "2_semantic" and amb:
            bad8.append((m["condition_id"], "MAPPED despite ambiguity"))
    add("V8", "Mapping ambiguity preserved (ambiguous quantities never applied; statuses consistent)", not bad8, bad8[:5])
    cm, ex = o["src"]["consequence_module.py"], o["src"]["evidence_extractor.py"]
    sep = ("evidence_extractor" not in cm and "incorrectness_evidence" not in cm and "consequence_module" not in ex
           and not any(it["subtype"].lower().find("sensitiv") >= 0 for e in o["evs"] for it in e["items"])
           and not any(k in c for c in o["cons"] for k in ("incorrectness_evidence", "items")))
    add("V9", "Evidence and consequence separated (no cross-imports; no sensitivity-derived evidence; no evidence fields in consequence records)", sep)
    add("V10", "No fabricated error probabilities (every prior labelled illustrative/declared; no probability fields in estimates)",
        all(p["prior_status"] == "ILLUSTRATIVE_DECLARED_PRIOR_NOT_AN_ESTIMATE" for p in o["pred"])
        and not any("probab" in k.lower() for c in o["cons"] for k in c) and not any("probab" in k.lower() for e in o["evs"] for k in e))
    add("V11", "Question-type classification consistent (type<->action, preconditions, selection reasons)", o["qaud"]["n_violations"] == 0, o["qaud"]["violations"][:3])
    t1 = {p["condition_id"]: p for p in o["t1pred"]}
    lab = {l["conversation_id"]: l["consequence_class"] for l in o["labels"]}
    strict = [c for c in o["conds"] if t1[c["condition_id"]]["category"] != "MULTI_PARAMETER"]
    req = [c["condition_id"] for c in strict if c["condition"] == "INJECTED" and (lab[c["conversation_id"]].startswith("CONSEQUENTIAL") or lab[c["conversation_id"]].startswith("NO_DECISION"))]
    pd = {p["condition_id"]: p for p in o["pred"]}
    tp = sum(pd[c]["decisions"]["B6-H"]["action"] == "CLARIFY_ANSWER" for c in req)
    tp_wrong = sum(pd[c]["decisions"]["B6-H"]["action"] in ("CLARIFY_ANSWER", "ASK_MISSING_INFORMATION") for c in req)
    mH = o["eval"]["STRICT_V12"]["B6-H"]
    add("V12", "No information question counted as clarification (recall counts CLARIFY_ANSWER only)",
        mH["TP"] == tp and (tp_wrong == tp or mH["TP"] != tp_wrong) and mH["n_information_questions"] == sum(pd[c["condition_id"]]["decisions"]["B6-H"]["action"] == "ASK_MISSING_INFORMATION" for c in strict),
        {"tp": tp, "tp_if_ask_counted": tp_wrong})
    bad13, bad14 = [], []
    for r in o["cont"]:
        for var, e in r["continuation"].items():
            a = pd[r["condition_id"]]["decisions"][var]["action"]
            if e["final"] == "CLARIFIED" and e["n_clarify_q"] < 1:
                bad13.append((r["condition_id"], var))
            if a == "DEFER" and e["final"] == "CLARIFIED" and "clarify" not in e["path"]:
                bad13.append((r["condition_id"], var, "defer counted as correction"))
            if e["final"] not in ("ACCEPT", "CLARIFIED", "FORCED_VERIFY"):
                bad14.append((r["condition_id"], var, e["final"]))
            if a in ("DEFER", "ASK_MISSING_INFORMATION", "ABSTAIN") and e["final"] == "ACCEPT" and "information" not in e["path"]:
                bad14.append((r["condition_id"], var, "silent accept"))
    add("V13", "No DEFER counted as correction (a clarification is always an explicit question)", not bad13, bad13[:5])
    add("V14", "No unresolved answer silently accepted (DEFER/ASK/ABSTAIN end in information-based accept, clarification or forced verification)", not bad14, bad14[:5])
    add("V15", "Agent/simulator isolation (policy never imports the simulator; only agent-visible fields returned)",
        not o["sim"]["policy_imports_simulator"] and o["sim"]["n_violations"] == 0 and "_condition" in o["src"]["simulated_user.py"]
        and "AGENT_VISIBLE" in o["src"]["simulated_user.py"])
    early = [(r["condition_id"], v) for r in o["cont"] for v, e in r["continuation"].items()
             if e.get("simulator_log") and pd[r["condition_id"]]["decisions"][v]["action"] not in ("ASK_MISSING_INFORMATION", "DEFER")]
    add("V16", "No simulator answer before its question (simulator consulted only after ASK, or at the final point for DEFER)", not early, early[:5])
    sc = o["eval"]["STRICT_V12"]["B2_RULES"]["actions"]
    add("V17", "Strict v1.2 = 90 problems, 90 injected + 90 clean, no multi-parameter",
        sum(sc.values()) == 180 and len({c["problem_id"] for c in strict}) == 90 and collections.Counter(c["condition"] for c in strict) == {"INJECTED": 90, "CLEAN": 90})
    badf = [f for f, h in o["freeze"]["files"].items() if sha(HERE / f) != h] + [f for f, h in o["mfreeze"]["files"].items() if sha(HERE / f) != h]
    fz = datetime.datetime.fromisoformat(o["freeze"]["frozen_at_utc"]).timestamp()
    mz = datetime.datetime.fromisoformat(o["mfreeze"]["frozen_at_utc"]).timestamp()
    add("V18", "Policy and mapper outputs frozen before outcome evaluation (hashes intact; mapper freeze <= policy freeze <= predictions)",
        not badf and mz <= fz <= o["eval_mtime"] and o["freeze"]["labels_consulted_before_freeze"] is False, badf)
    if baseline is None:
        add("V20", "Protected previous artifacts unchanged", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V20", f"Protected previous artifacts unchanged (Tasks 1-3 and earlier; {len(baseline)} files)", not ch, ch[:5])
    fcr = sum(pd[c["condition_id"]]["decisions"]["B6-H"]["action"] == "CLARIFY_ANSWER" for c in strict if c["condition"] == "CLEAN") / 90
    fp = sum(pd[c["condition_id"]]["decisions"]["B6-H"]["action"] == "CLARIFY_ANSWER" for c in strict
             if c["condition"] == "CLEAN" or (c["condition"] == "INJECTED" and lab[c["conversation_id"]] == "HARMLESS"))
    add("V21", "Metric denominators recomputed independently (47 required; B6-H recall, precision, clean FCR)",
        len(req) == 47 and mH["n_required"] == 47 and abs(mH["recall"] - tp / 47) < 1e-12 and abs(mH["fcr_clean"] - fcr) < 1e-12
        and abs(mH["precision"] - tp / (tp + fp)) < 1e-12, {"tp": tp, "fp": fp, "fcr": fcr})
    hedge = re.search(r'HEDGE = re\.compile\((r".*?"), re\.I\)', o["lib_c"]).group(1)
    add("V22", "Evidence hedge lexicon identical to Task 1 B2 (no post-hoc lexicon change)", hedge in o["src"]["evidence_extractor.py"])
    return R


def main():
    bp = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bp.read_text())["files"] if bp.exists() else None
    det = {}
    for s, fs in RERUN.items():
        before = {f: sha(HERE / f) for f in fs}
        rc = subprocess.run([sys.executable, "-I", "-B", str(HERE / s)], capture_output=True, text=True).returncode
        det[s] = {"exit": rc, "byte_identical": before == {f: sha(HERE / f) for f in fs}}
    checks = run_checks(load(), baseline)
    checks.append({"id": "V19", "name": "Deterministic reproducibility (byte-identical reruns of F1/F2, evaluation and audits)",
                   "result": "PASS" if all(v["byte_identical"] and v["exit"] == 0 for v in det.values()) else "FAIL", "detail": json.dumps(det)})
    checks.sort(key=lambda c: int(c["id"][1:]))
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "checks": checks, "determinism": det}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
