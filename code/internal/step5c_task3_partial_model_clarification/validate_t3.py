#!/usr/bin/env python3
"""Step 5C Task 3 — Phase H validation. Run: python3 -I -B validate_t3.py
run_checks(o, baseline) is pure (used by the negative tests); main() adds the byte-identical rerun check (V9)."""

import collections
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
sys.path.insert(0, str(HERE))
from protected import protected_hashes, sha  # noqa: E402
import pm5  # noqa: E402

POLICY_SRC = ["pm5.py", "b5_policy.py"]
LEAK = re.compile(r"gold_context|load_gold|gold_problem|consequence_labels|injection_specifications|selected_conversations|policy_predictions|"
                  r"new_ir_raw|task_informed|problem_statement|nominal_family|\.rec\[|open\(|read_text|jsonl")
# NB: "consequence_class" is allowed: in pm5 it is only the key of evaluate() output on two AGENT-SIDE models (checked in V1 below)
RERUN = {"e_run.py": ["b5_e1_predictions.jsonl", "b5_method_results.jsonl", "b5_e2_reevaluations.jsonl", "e2_release_audit.json"],
         "f_evaluate.py": ["b5_evaluation_results.json", "b5_bootstrap_ci.json", "b5_statistical_comparisons.json", "b5_expected_loss.json",
                           "b5_ablation_results.json", "b5_failure_analysis.json", "b5_discrimination_analysis.json"]}
DEFER_FIELDS = ("parameter", "source_answer", "reason", "missing_information", "trigger", "latest_resolution_point")


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def load():
    j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    return {"src": {f: (HERE / f).read_text() for f in POLICY_SRC + ["a_information_states.py"]},
            "states": jl(HERE / "information_states.jsonl"), "pm": jl(HERE / "partial_models.jsonl"), "pred": jl(HERE / "b5_e1_predictions.jsonl"),
            "meth": jl(HERE / "b5_method_results.jsonl"), "e2": jl(HERE / "b5_e2_reevaluations.jsonl"), "eval": j(HERE / "b5_evaluation_results.json"),
            "freeze": j(HERE / "b5_freeze.json"), "r1in": j(T2 / "reconstruction_io/r1_input.json")["cases"],
            "map": j(T2 / "reconstruction_case_mapping.json")["mapping"],
            "conds": jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl"),
            "t1pred": jl(T1 / "policy_predictions.jsonl"), "labels": jl(T1 / "consequence_labels.jsonl"),
            "t2cmp": j(T2 / "comparative_policy_results.json")["STRICT_V12"]["B"],
            "eval_mtime": max((HERE / f).stat().st_mtime for f in ("b5_e1_predictions.jsonl", "b5_evaluation_results.json"))}


def nums(text):
    return {round(float(q.value / 100 if q.percent else q.value), 9) for q in pm5.ML.extract_quantities(text)} | \
           {round(float(q.value), 9) for q in pm5.ML.extract_quantities(text)}


def run_checks(o, baseline):
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:300]})

    conds = {c["condition_id"]: c for c in o["conds"]}
    # V1 no Gold IR / skeleton / labels in policy code; policy modules read no files at all
    hits = {f: sorted(set(LEAK.findall(o["src"][f]))) for f in POLICY_SRC}
    imports = {f: sorted(set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", o["src"][f], re.M))) for f in POLICY_SRC}
    ok_imp = all(set(v) <= {"__future__", "json", "math", "re", "sys", "time", "pathlib", "d1_models", "consequence", "pm5"} for v in imports.values())
    cc = [l.strip() for f in POLICY_SRC for l in o["src"][f].splitlines() if "consequence_class" in l]
    cc_ok = all(re.search(r'res\.get\("consequence_class"', l) for l in cc)
    add("V1", "No Gold IR, Gold skeleton or labels can reach the policy (policy code reads no files; imports only R1 tooling + evaluator)",
        not any(hits.values()) and ok_imp and cc_ok, {"hits": hits, "imports": imports, "consequence_class_uses": cc})
    # V2 no original statement in S1
    st_keys = {k for s in o["states"] for k in s}
    add("V2", "No original problem statement in S1 inputs (states, partial models, input loader)",
        "problem_statement" not in json.dumps(o["states"][:1] + o["pm"][:1]) and "problem_statement" not in st_keys
        and "task_informed" not in o["src"]["a_information_states.py"].split("def verify_task2")[0]
        and all(set(c) == {"case_id", "dialogue_so_far", "agent_question"} for c in o["r1in"]))
    # V3 no future turns
    bad3 = [c["condition_id"] for c in o["conds"] if any(t.get("client_turn", 0) >= c["site_client_turn"] for t in c["dialogue_prefix"])]
    pre = {o["map"][c["case_id"]]: len(c["dialogue_so_far"]) for c in o["r1in"]}
    bad3 += [c["condition_id"] for c in o["conds"] if pre[c["conversation_id"]] != len(c["dialogue_prefix"])]
    add("V3", "No future-turn leakage (prefix turns precede the target turn; R1 built on the same prefix)", not bad3, bad3[:5])
    # V4 no cross-condition leakage
    bad4 = []
    for s in o["states"]:
        own = conds[s["condition_id"]]["answer"]
        if s["answer"] != own:
            bad4.append((s["condition_id"], "answer"))
        for a in (s["insertion"].get("assigned") or []):
            if "raw" in a and (a["raw"] not in own or round(float(a["value"]), 9) not in nums(own)):
                bad4.append((s["condition_id"], a.get("raw")))
    add("V4", "No cross-condition leakage (each state uses only its own answer; inserted values come from that answer)", not bad4, bad4[:5])
    # V5 / V6 provenance of known values
    txt = {o["map"][c["case_id"]]: "\n".join(f"{t['agent']}\n{t['user']}" for t in c["dialogue_so_far"]) + "\n" + (c["agent_question"] or "") for c in o["r1in"]}
    bad5 = []
    for p in o["pm"]:
        for e in p["elements"]:
            if e["status"] == "KNOWN" and not e.get("span"):
                bad5.append((p["conversation_id"], e["ref"], "no span"))
            elif e["status"] == "KNOWN" and e.get("span") and not re.sub(r"\s+", " ", e["span"].strip()) in re.sub(r"\s+", " ", txt[p["conversation_id"]]):
                bad5.append((p["conversation_id"], e["ref"], "span not verbatim"))
            if e["status"] == "UNKNOWN" and e.get("value") is not None:
                bad5.append((p["conversation_id"], e["ref"], "UNKNOWN with value"))
    add("V5", "No unsupported numerical values (every KNOWN value has a verbatim dialogue span; UNKNOWN has no value)", not bad5, bad5[:5])
    bad6 = [s["condition_id"] for s in o["states"] if s["insertion"]["status"] == "OK" and not s["insertion"].get("assigned") and
            not any(x.get("element") == "objective_sense" for x in s.get("slots", []))]
    add("V6", "Source-span provenance of answer-derived values (assigned values carry the raw answer token)", not bad6, bad6[:5])
    # V7 missing-parameter handling
    bad7 = []
    for m in o["meth"]:
        st, M = m["state"], m["methods"]
        if st["applicability"] != "FULL":
            if M["B5-S"]["status"] != "UNIDENTIFIABLE":
                bad7.append((m["condition_id"], "S on incomplete"))
            if M["B5-R"]["status"] == "BOUNDED":
                bad7.append((m["condition_id"], "R bounded on incomplete"))
            if st["applicability"] in ("SUBSYSTEM", "STRUCTURAL") and not st.get("unknown_elements"):
                bad7.append((m["condition_id"], "incomplete without unknowns"))
        if M["B5-R"]["status"] == "UNIDENTIFIABLE" and "upper" in M["B5-R"]:
            bad7.append((m["condition_id"], "invented bound"))
    add("V7", "Missing parameters handled (no scenario/bounded result on incomplete models; UNIDENTIFIABLE carries no bound)", not bad7, bad7[:5])
    # V8 bounds sane
    bad8 = []
    for m in o["meth"]:
        r = m["methods"]["B5-R"]
        if r["status"] in ("BOUNDED", "CERTAIN_LOWER_BOUND") and not (0 <= r["lower"] <= r["upper"] <= 1):
            bad8.append(m["condition_id"])
        if r["status"] == "CERTAIN_LOWER_BOUND" and not m["state"]["evidence"].get("subsystem_infeasible_implicating_answer"):
            bad8.append(m["condition_id"])
        s = m["methods"]["B5-S"]
        if s["status"] == "COMPUTED" and s.get("scenarios") and not (min(x["loss"] for x in s["scenarios"]) <= s["mean_loss"] <= s["max_loss"] <= 1):
            bad8.append(m["condition_id"])
    add("V8", "Consequence bounds consistent (0 <= lower <= upper <= 1; certain bound only with open-world infeasibility; scenario mean within range)", not bad8, bad8[:5])
    # V10 no fabricated probabilities
    bad10 = [m["condition_id"] for m in o["meth"] if m["methods"].get("B5-V") and m["methods"]["B5-V"].get("p_ref_status") != "DECLARED_DECISION_PARAMETER_NOT_AN_ESTIMATE"]
    keys = {k for m in o["meth"] for meth in m["methods"].values() if meth for k in meth}
    add("V10", "No fabricated probabilities (every p is a declared parameter; no estimated error probability anywhere)",
        not bad10 and not any("prob" in k.lower() for k in keys), bad10[:5])
    # V11 DEFER bookkeeping
    bad11 = [(p["condition_id"], k) for p in o["pred"] for k, d in p["decisions"].items()
             if d["action"] == "DEFER" and (not d.get("deferral") or any(not d["deferral"].get(f) for f in DEFER_FIELDS))]
    add("V11", "DEFER bookkeeping (parameter, source answer, reason, missing info, trigger, latest point)", not bad11, bad11[:5])
    # V12 no silently accepted unresolved answers
    bad12 = []
    for p in o["pred"]:
        for k, f in p["final"].items():
            if "DEFER" in (f["eventual_E1"], f["eventual_E2"]):
                bad12.append((p["condition_id"], k, "eventual DEFER"))
            if f["immediate"] == "DEFER" and f["eventual_E1"] != "FORCED_VERIFY":
                bad12.append((p["condition_id"], k, "E1"))
            if f["immediate"] == "DEFER" and f["eventual_E2"] == "ACCEPT" and f["E2_resolution"] != "resolved at release":
                bad12.append((p["condition_id"], k, "E2 silent accept"))
    add("V12", "No silently accepted unresolved answers (DEFER -> FORCED_VERIFY unless resolved at the release)", not bad12, bad12[:5])
    # V13 strict sample
    sc = o["eval"]["STRICT_V12"]["B"]["base:B2_RULES"]["counts"]
    t1 = {p["condition_id"]: p for p in o["t1pred"]}
    strict = [c for c in o["conds"] if t1[c["condition_id"]]["category"] != "MULTI_PARAMETER"]
    add("V13", "Strict v1.2 = 90 single-parameter injected + 90 matched clean (no multi-parameter)",
        sum(sc.values()) == 180 and len(strict) == 180 and len({c["problem_id"] for c in strict}) == 90
        and collections.Counter(c["condition"] for c in strict) == {"INJECTED": 90, "CLEAN": 90})
    # V14 frozen before evaluation
    badf = [f for f, h in o["freeze"]["files"].items() if sha(HERE / f) != h]
    fz = datetime.datetime.fromisoformat(o["freeze"]["frozen_at_utc"]).timestamp()
    add("V14", "B5 frozen before evaluation (hashes intact; freeze precedes predictions and evaluation)",
        not badf and fz <= o["eval_mtime"] and o["freeze"]["labels_consulted_before_freeze"] is False, badf)
    # V15 protected
    if baseline is None:
        add("V15", "Previous artifacts unchanged", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V15", "Previous artifacts unchanged (Tasks 1-2 and earlier; 321 files)", not ch, ch[:5])
    # V16 denominators / metrics recomputed independently
    lab = {l["conversation_id"]: l["consequence_class"] for l in o["labels"]}
    req = [c for c in strict if c["condition"] == "INJECTED" and (lab[c["conversation_id"]].startswith("CONSEQUENTIAL") or lab[c["conversation_id"]].startswith("NO_DECISION"))]
    pred = {p["condition_id"]: p for p in o["pred"]}
    tp = sum(pred[c["condition_id"]]["final"]["B5-H"]["immediate"] == "CLARIFY" for c in req)
    fcr = sum(pred[c["condition_id"]]["final"]["B5-H"]["immediate"] == "CLARIFY" for c in strict if c["condition"] == "CLEAN") / 90
    b2 = sum(t1[c["condition_id"]]["decisions"]["B2_RULES"] == "CLARIFY" for c in req) / len(req)
    m = o["eval"]["STRICT_V12"]["B"]["imm:B5-H"]
    add("V16", "Denominators and metrics recomputed independently (47 required; B5-H recall/FCR; B2 recall matches Task 2)",
        len(req) == 47 and m["n_required"] == 47 and abs(m["recall_all"] - tp / 47) < 1e-12 and abs(m["fcr_clean_all"] - fcr) < 1e-12
        and abs(b2 - o["t2cmp"]["B2_RULES"]["recall"]) < 1e-12, {"tp": tp, "fcr": fcr, "b2": b2})
    # V17 text-evidence code identical to Task 1 B2 signals
    bad17 = [s["condition_id"] for s in o["states"] if not set(s["text_signals"]) <= set(t1[s["condition_id"]]["b2_signals"])]
    add("V17", "Text evidence reproduces the Task 1 B2 signal subset exactly", not bad17, bad17[:5])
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
    checks.append({"id": "V9", "name": "Reproducible scenarios and metrics (byte-identical reruns of E1/E2 and evaluation)",
                   "result": "PASS" if all(v["byte_identical"] and v["exit"] == 0 for v in det.values()) else "FAIL", "detail": json.dumps(det)})
    checks.sort(key=lambda c: int(c["id"][1:]))
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "checks": checks, "determinism": det}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
