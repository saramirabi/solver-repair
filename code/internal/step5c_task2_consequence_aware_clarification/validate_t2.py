#!/usr/bin/env python3
"""Step 5C Task 2 validation. Run: python3 -I -B validate_t2.py"""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
from d1_models import insert_answer, to_linear, validate_provenance  # noqa: E402

PROTECTED = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*", "internal/step5a_task7a/**/*", "internal/step5b/**/*",
             "internal/step5b_task2b/**/*", "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*", "internal/step5b_task2c3/**/*",
             "internal/step5b_task2c4/**/*", "internal/step5b_task2c4a/**/*", "internal/step5b_task2c5/**/*", "internal/step5b_task2c6/**/*",
             "internal/step5c_task1_controlled_injection_100/**/*", "external/nl4opt-competition/generation_data/*.jsonl", "step*.md", "step*.json", "README.md"]
RERUN = {"a1_audit.py": ["recomputed_task1_metrics.json", "strict_v12_results.json", "multiparameter_exploratory_results.json", "target_label_audit.json"],
         "f1_compare_recovery.py": ["comparative_policy_results.json", "coverage_adjusted_results.json", "clarification_recovery_results.json", "clarification_cost_sensitivity.json"]}
LEAK_CODE = re.compile(r"gold_context|consequence_labels|injection_specifications|selected_conversations|load_gold|new_ir_raw|gold_raw|\.rec\[")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def protected_hashes():
    out = {}
    for g in PROTECTED:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = sha(p)
    return out


def load():
    j = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    return {"b4": jl(HERE / "b4_policy_predictions.jsonl"), "r1": jl(HERE / "dialogue_only_reconstructed_models.jsonl"),
            "r2": jl(HERE / "task_informed_reconstructed_models.jsonl"), "r1in": j("reconstruction_io/r1_input.json")["cases"],
            "r2in": j("reconstruction_io/r2_input.json")["cases"], "map": j("reconstruction_case_mapping.json")["mapping"],
            "audit": j("target_label_audit.json"), "strict": j("strict_v12_results.json"), "scen": j("clarification_recovery_scenarios.json"),
            "recres": j("clarification_recovery_results.json"), "freeze_b4": j("b4_freeze.json"), "info": jl(HERE / "information_availability_audit.jsonl"),
            "det": jl(HERE / "detectability_assessment.jsonl"), "inj": jl(T1 / "injected_conversations.jsonl"), "cln": jl(T1 / "clean_control_conversations.jsonl"),
            "sel": jl(T1 / "selected_conversations.jsonl"), "t1freeze": json.loads((T1 / "injection_dataset_freeze_manifest.json").read_text()),
            "inv": json.loads((IJCAI / "internal/step5b_task2c5/injection_inventory.json").read_text())}


def run_checks(o, baseline):
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:300]})

    ids = sorted(s["conversation_id"] for s in o["sel"])
    add("V1", "All 100 original conversation ids preserved in every case-level output",
        len(ids) == 100 and sorted({r["conversation_id"] for r in o["b4"]}) == ids and sorted(o["map"].values()) == ids
        and sorted(r["conversation_id"] for r in o["info"]) == ids and len(o["b4"]) == 200 and len(o["det"]) == 200)
    bad = [f for f, h in o["t1freeze"]["files"].items() if sha(T1 / f) != h]
    add("V2", "Task 1 frozen injection dataset unchanged", not bad, bad)
    auth = {c["conversation_id"] for c in o["inv"]["conversations"] if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    add("V3", "No EVALUATION / UNALIGNED content (all ids authorised)", set(ids) <= auth and set(o["map"].values()) <= auth)
    pre = {r["conversation_id"]: len(r["dialogue_prefix"]) for r in o["inj"]}
    add("V4", "No future dialogue turns (R1 inputs = Task 1 prefixes that end before the site; no answers in inputs)",
        all(len(c["dialogue_so_far"]) == pre[o["map"][c["case_id"]]] for c in o["r1in"])
        and all(set(c) == {"case_id", "dialogue_so_far", "agent_question"} for c in o["r1in"])
        and all(set(c) == {"case_id", "problem_statement", "agent_question"} for c in o["r2in"]))
    src = (HERE / "e1_b4.py").read_text() + (HERE / "d1_models.py").read_text()
    add("V5", "No hidden injection labels / specifications / consequence labels in B4 code or reconstruction inputs",
        not LEAK_CODE.search(src) and not any(k in json.dumps(o["r1in"] + o["r2in"]) for k in ("INJECTED", "CLEAN", "consequence", "CI-")))
    add("V6", "No Gold IR numerical values reach B4 (B4 imports only reconstruction + evaluator; reads condition text only)",
        "lib_c" not in (HERE / "e1_b4.py").read_text()
        and set(re.findall(r"^(?:from|import)\s+([\w.]+)", (HERE / "e1_b4.py").read_text(), re.M)) <= {"__future__", "json", "sys", "pathlib", "d1_models", "consequence"}
        and set(re.findall(r"^(?:from|import)\s+([\w.]+)", (HERE / "d1_models.py").read_text(), re.M)) <= {"__future__", "json", "re", "sys", "fractions", "pathlib", "lib_c"}
        and re.search(r"from lib_c import ML, LinearModel\s", (HERE / "d1_models.py").read_text()) is not None)
    add("V7", "No Gold IR skeleton in B4 model construction (models come from blind reconstructions of statement / dialogue text)",
        all(r.get("provenance", "").startswith("CLAUDE_CODE_SUBAGENT_BLIND_RECONSTRUCTION") or r["model"] is None for r in o["r1"] + o["r2"])
        and all(set(t) <= {"agent", "user"} for c in o["r1in"] for t in c["dialogue_so_far"])
        and not any(k in json.dumps(o["r1in"] + o["r2in"]) for k in ('"coefficients"', '"constraints"', '"objective"', '"variables"', "gold_ir", "Gold IR")))
    viol = 0
    for rows, inp in ((o["r1"], o["r1in"]), (o["r2"], o["r2in"])):
        txt = {c["case_id"]: (c.get("problem_statement") or "") + "\n" + "\n".join(f"{t['agent']}\n{t['user']}" for t in c.get("dialogue_so_far", [])) + "\n" + (c["agent_question"] or "") for c in inp}
        for r in rows:
            if r["model"] is not None:
                viol += len([b for b in validate_provenance(r["model"], txt[r["case_id"]]) if b != "sense_span" or r["model"]["objective"].get("sense")])
    add("V8", "Every retained reconstructed value has a verbatim source span", viol == 0, viol)
    conds = {r["condition_id"]: r for r in o["inj"] + o["cln"]}
    models = {"S1": {o["map"][r["case_id"]]: r["model"] for r in o["r1"]}, "S2": {o["map"][r["case_id"]]: r["model"] for r in o["r2"]}}
    bad9 = []
    for p in o["b4"]:
        for tr in ("S1", "S2"):
            d = p[f"B4_{tr}"]
            if d["decision"] in ("ACCEPT", "CLARIFY") and "no decision" not in d.get("reason", ""):
                base = models[tr].get(p["conversation_id"])
                m_a, ins = insert_answer(base, conds[p["condition_id"]]["answer"])
                if ins["status"] != "OK" or to_linear(m_a)[0] is None:
                    bad9.append((p["condition_id"], tr))
    add("V9", "Missing parameters stay missing (every B4 decision was made on a complete model built from permitted text)", not bad9, bad9[:5])
    add("V10", "No synthetic recovery outcome described as observed behaviour", "NOT OBSERVED" in o["scen"]["status"] and "analytical" in o["recres"]["status"])
    add("V11", "Strict v1.2 excludes multi-parameter interventions", o["strict"]["n_injections"] == 90 and o["strict"]["n_problems"] == 90)
    a = o["audit"]
    add("V12", "Target-label counts reconcile (54 consequential, 56 B-required, 27 A-required, 2 unresolved)",
        a["n_consequential_v12"] == 54 and a["target_B_counts"]["REQUIRED"] == 56 and a["target_A_counts"]["REQUIRED"] == 27
        and a["target_B_counts"]["UNRESOLVED"] == 2 and sum(a["consequence_counts"].values()) == 100)
    add("V13", "All policy predictions traceable to a Task 1 condition", {p["condition_id"] for p in o["b4"]} == set(conds))
    bad16 = [f for f, h in o["freeze_b4"]["files"].items() if sha(HERE / f) != h]
    add("V16", "B4 specification and code unchanged since freeze (frozen before any B4 run)", not bad16, bad16)
    if baseline is None:
        add("V15", "Protected files unchanged", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("V15", "Protected files unchanged (incl. Task 1)", not ch, ch[:5])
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
    checks.append({"id": "V14", "name": "Reported metrics reproducible (byte-identical reruns)", "result": "PASS" if all(v["byte_identical"] and v["exit"] == 0 for v in det.values()) else "FAIL", "detail": json.dumps(det)})
    checks.sort(key=lambda c: int(c["id"][1:]))
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "checks": checks, "determinism": det}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
