#!/usr/bin/env python3
"""Writes b4_information_access_audit.json and b4_policy_validation.json from the frozen files. Run: python3 -I -B g1_b4_audit_outputs.py"""
import collections, hashlib, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
rows = [json.loads(l) for l in (HERE / "b4_policy_predictions.jsonl").read_text().splitlines() if l.strip()]
freeze = json.loads((HERE / "b4_freeze.json").read_text())
imports = {f: sorted(set(re.findall(r"^(?:from|import)\s+([\w.]+)", (HERE / f).read_text(), re.M))) for f in ("e1_b4.py", "d1_models.py")}

audit = {
    "policy": "B4 (consequence-aware, information-realistic)",
    "inputs_used": {
        "B4_S1": ["R1 dialogue-only reconstructed model (from authorised dialogue prefix + agent question; values with verbatim spans only)",
                  "candidate answer text of the condition (injected or clean)"],
        "B4_S2": ["R2 task-informed reconstructed model (from NL4OPT problem statement + agent question; COUNTERFACTUAL: the original Gemini agent did not see the statement)",
                  "candidate answer text of the condition"],
        "solver": "Step 5B v1.2 evaluator / NumericBackend applied to reconstructed models only"},
    "never_used": ["Gold IR values", "Gold IR skeleton / variable or constraint structure", "consequence labels", "injection specifications or families",
                   "clean reference answer for injected conditions", "dialogue turns after the target turn", "condition label (INJECTED/CLEAN)",
                   "EVALUATION / UNALIGNED conversations"],
    "reconstruction_agents": "Claude Code subagents, blind: inputs restricted to reconstruction_io/r1_input.json and r2_input.json (opaque case ids, no answers, no labels); outputs archived in reconstruction_io/",
    "code_imports": imports,
    "S2_status": "COUNTERFACTUAL — statement contains the reference value in 99/100 cases (100/100 substantively); S2 results are an upper-information scenario, not a deployable estimate for the original setting",
    "S3_status": "ORACLE — Gold IR used only by the evaluator for scoring, never by B4",
    "development_status": "EXPLORATORY — the 100 conversations were inspected during Task 1; B4 parameters fixed a priori and frozen before running, but not on a held-out set"}
(HERE / "b4_information_access_audit.json").write_text(json.dumps(audit, indent=1) + "\n")

val = {"freeze_hashes_match": {f: sha(HERE / f) == h for f, h in freeze["files"].items()}, "n_predictions": len(rows), "by_track": {}}
for tr in ("B4_S1", "B4_S2"):
    val["by_track"][tr] = {
        "decision_by_condition": {c: dict(collections.Counter(r[tr]["decision"] for r in rows if r["condition"] == c)) for c in ("INJECTED", "CLEAN")},
        "abstention_reasons": dict(collections.Counter(r[tr]["insertion"]["status"] if r[tr].get("insertion") and r[tr]["insertion"].get("status") not in (None, "OK")
                                                       else r[tr]["reason"].split(":")[0][:60] for r in rows if r[tr]["decision"].startswith("ABSTAIN")).most_common()),
        "coverage": round(sum(r[tr]["decision"] != "ABSTAIN_INSUFFICIENT_INFORMATION" for r in rows) / len(rows), 3)}
val["no_gold_access_in_code"] = not any(m in ("lib_c",) for m in imports["e1_b4.py"]) and set(imports["d1_models.py"]) <= {"__future__", "json", "re", "sys", "fractions", "pathlib", "lib_c"}
val["note"] = "d1_models imports only ML (quantity extractor / sense detector) and LinearModel from lib_c; gold_context is never called (checked by validate_t2 V5/V6)."
(HERE / "b4_policy_validation.json").write_text(json.dumps(val, indent=1) + "\n")
print(json.dumps(val, indent=1))
