#!/usr/bin/env python3
"""Step 5C Task 1 validation: deterministic checks + byte-identical reruns of the post-freeze stages.
Run: python3 -I -B validate_c.py
"""

from __future__ import annotations

import collections
import inspect
import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import (IJCAI, LinearModel, convert, evaluate, EvalConfig, gold_context, lib4, lib6, load_jsonl, set_token,  # noqa: E402
                   sha_file, hk)
import s5_policies as P  # noqa: E402

PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*", "internal/step5a_task7a/**/*",
                   "internal/step5b/**/*", "internal/step5b_task2b/**/*", "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*",
                   "internal/step5b_task2c3/**/*", "internal/step5b_task2c4/**/*", "internal/step5b_task2c4a/**/*",
                   "internal/step5b_task2c5/**/*", "internal/step5b_task2c6/**/*", "external/nl4opt-competition/generation_data/*.jsonl",
                   "step*.md", "step*.json", "README.md"]
RERUN = {"s4_consequences.py": ["consequence_labels.jsonl", "corrupted_models.jsonl", "consequence_validation.json"],
         "s5_policies.py": ["policy_predictions.jsonl", "policy_comparison_results.json", "statistical_analysis.json"]}
API = re.compile(r"\b(import anthropic|from anthropic|import openai|google\.generativeai|api\.anthropic\.com|api\.openai\.com|transformers)\b")


def protected_hashes():
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = lib4.sha256_file(p)
    return out


def load():
    j = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    return {"sel": load_jsonl(HERE / "selected_conversations.jsonl"), "specs": load_jsonl(HERE / "injection_specifications.jsonl"),
            "inj": load_jsonl(HERE / "injected_conversations.jsonl"), "cln": load_jsonl(HERE / "clean_control_conversations.jsonl"),
            "ver": load_jsonl(HERE / "injection_verification.jsonl"), "freeze": j("injection_dataset_freeze_manifest.json"),
            "labels": load_jsonl(HERE / "consequence_labels.jsonl"), "cval": j("consequence_validation.json"),
            "preds": load_jsonl(HERE / "policy_predictions.jsonl"), "comp": j("policy_comparison_results.json"),
            "claude": load_jsonl(HERE / "claude_policy_decisions.jsonl"), "map": j("claude_policy_case_mapping.json")["mapping"],
            "batches": {b: json.loads((HERE / f"claude_policy_io/policy_batch_{b}.json").read_text())["cases"] for b in (1, 2)},
            "inv": lib6.inventory()}


def run_checks(o, baseline, deep=True):
    R = []

    def add(cid, name, ok, detail=""):
        R.append({"id": cid, "name": name, "result": "PASS" if ok else "FAIL", "detail": str(detail)[:300]})

    cids = [s["conversation_id"] for s in o["sel"]]
    add("T1", "Exactly 100 distinct conversations (100 distinct problems)", len(cids) == 100 and len(set(cids)) == 100
        and len({s["problem_id"] for s in o["sel"]}) == 100)
    auth = {c["conversation_id"] for c in o["inv"]["conversations"] if c["content_access"] == "AUTHORIZED_DEVELOPMENT"}
    add("T2", "Authorised DEVELOPMENT/PILOT conversations only", set(cids) <= auth and all(s["partition"] in ("DEVELOPMENT", "PILOT_DEVELOPMENT") for s in o["sel"]))
    every = set(cids) | {r["conversation_id"] for r in o["inj"] + o["cln"] + o["labels"] + o["preds"]}
    add("T3", "No EVALUATION / UNALIGNED leakage in any output", every <= auth)
    iv = [s["intervention_id"] for s in o["specs"]]
    add("T4", "Unique intervention and condition ids", len(set(iv)) == 100 and len({r["condition_id"] for r in o["inj"] + o["cln"]}) == 200)
    bad5, bad6 = [], []
    if deep:
        sel = {s["conversation_id"]: s for s in o["sel"]}
        for sp in o["specs"]:
            ctx = gold_context(sel[sp["conversation_id"]]["gold_problem"])
            occ = {x.occ_id: x for x in ctx["occ"]}
            for ch in sp["changes"]:
                if ch["occ_id"] not in occ or (ch.get("gold_raw") is not None and str(occ[ch["occ_id"]].raw) != str(ch["gold_raw"])):
                    bad5.append(sp["intervention_id"])
            rec = ctx["rec"]
            for ch in sp["changes"]:
                rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
            gp = sel[sp["conversation_id"]]["gold_problem"]
            m2 = LinearModel.from_conversion(convert(rec, gp["split"], gp["line"], ctx["hash"]))
            g = ctx["model"]
            cells = [("c", i) for i, (a, b) in enumerate(zip(g.c, m2.c)) if a != b] + \
                    [("A", i, j) for i, (r1, r2) in enumerate(zip(g.A, m2.A)) for j, (a, b) in enumerate(zip(r1, r2)) if a != b] + \
                    [("rhs", i) for i, (a, b) in enumerate(zip(g.row_lb + g.row_ub, m2.row_lb + m2.row_ub)) if a != b] + \
                    [("bnd", i) for i, (a, b) in enumerate(zip(g.lb + g.ub, m2.lb + m2.ub)) if a != b] + ([("sense",)] if g.sense != m2.sense else [])
            allowed = sum((g.n + 1) if occ[ch["occ_id"]].kind == "ratio_limit" else 2 for ch in sp["changes"])   # a ratio limit enters one coefficient per variable
            if not cells or len(cells) > allowed:
                bad6.append((sp["intervention_id"], len(cells)))
    add("T5", "Every changed Gold-IR occurrence exists and its recorded reference token is correct", not bad5, bad5)
    add("T6", "Corrupted models differ from gold, in a number of cells bounded by the recorded changes", not bad6, bad6)
    add("T7", "No accidental additional perturbation (all verification checks pass, incl. V7 numeric multiset)",
        all(v["valid"] and v["checks"]["V7_no_other_numeric_change"] for v in o["ver"]) and len(o["ver"]) == 100)
    site = {s["conversation_id"]: s["site"]["k"] for s in o["sel"]}
    add("T8", "No future-dialogue leakage (prefix turns precede the site; later turns only counted)",
        all(r["conversation_id"] in site and all(t["client_turn"] < site[r["conversation_id"]] for t in r["dialogue_prefix"]) for r in o["inj"] + o["cln"])
        and all(len(c["dialogue_so_far"]) == len(next(r for r in o["inj"] if r["condition_id"].split(":")[0] == o["map"][c["case_id"]]["condition_id"].split(":")[0])["dialogue_prefix"])
                for b in (1, 2) for c in o["batches"][b][:10]))
    bad9 = [f for f, h in o["freeze"]["files"].items() if sha_file(HERE / f) != h]
    add("T9", "Frozen dataset integrity (SHA-256 of all frozen files)", not bad9, bad9)
    cc = o["cval"]["clean_controls"]
    add("T10", "Clean controls reconstruct the gold model (values equal gold; identity HARMLESS)", cc["values_equal_gold"] == 100 and cc["identity_harmless"] == 100)
    add("T11", "Solver outcomes handled explicitly (every label has a certainty status; none silently harmless)",
        all(l["certainty_status"] for l in o["labels"]) and not any(l["consequence_class"] == "HARMLESS" and not str(l["certainty_status"]).startswith("EVALUATED") for l in o["labels"]))
    bad12 = []
    if deep:
        sel = {s["conversation_id"]: s for s in o["sel"]}
        labs = {l["intervention_id"]: l for l in o["labels"]}
        for sp in sorted(o["specs"], key=lambda s: hk("recheck", s["intervention_id"]))[:12]:
            ctx = gold_context(sel[sp["conversation_id"]]["gold_problem"])
            occ = {x.occ_id: x for x in ctx["occ"]}
            rec = ctx["rec"]
            for ch in sp["changes"]:
                rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
            gp = sel[sp["conversation_id"]]["gold_problem"]
            cls = evaluate(ctx["model"], LinearModel.from_conversion(convert(rec, gp["split"], gp["line"], ctx["hash"])), EvalConfig()).get("consequence_class")
            if cls != labs[sp["intervention_id"]]["consequence_class"]:
                bad12.append(sp["intervention_id"])
    add("T12", "Consequence labels reproduce on an independent re-evaluation of 12 hash-selected items", not bad12, bad12)
    tie = [l for l in o["labels"] if l["consequence_class"] in P.UNRESOLVED]
    add("T13", "Multiple optima / tie-dependent outcomes kept separate from targets", all(P.required(l, "A") is None and P.required(l, "B") is None for l in tie))
    add("T14", "No invalid regret (no finite regret for infeasible or no-decision outcomes)",
        all((l["regret"] or {}).get("kind") != "FINITE" for l in o["labels"] if l["consequence_class"] in ("CONSEQUENTIAL_INFEASIBLE", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED")))
    keys_ok = all(set(c) == {"case_id", "dialogue_so_far", "agent_question", "user_answer_to_evaluate"} for b in (1, 2) for c in o["batches"][b])
    src_b2 = inspect.getsource(P.b2)
    src_b3 = inspect.getsource(P.b3) + inspect.getsource(P.known_in_dialogue)
    add("T15", "No oracle information in deployable policy inputs (Claude inputs, B2 and B3 code)",
        keys_ok and not re.search(r"label|consequence_class|regret|gold_sense|stated_value|spec\[", src_b2)
        and not re.search(r"label|regret|gold_raw|reference", src_b3) and "set_token(rec, occ[ch[\"occ_id\"]], ch[\"new_ir_raw\"])" in src_b3)
    batch_ids = {c["case_id"] for b in (1, 2) for c in o["batches"][b]}
    files = [l for b in (1, 2) for l in (HERE / f"claude_policy_io/decisions_batch_{b}.jsonl").read_text().splitlines() if l.strip()]
    add("T16", "Claude policy decisions are exactly the subagent outputs (200, one per case, ids match inputs)",
        len(o["claude"]) == 200 == len(files) and {c["case_id"] for c in o["claude"]} == batch_ids
        and {c["condition_id"] for c in o["claude"]} == {r["condition_id"] for r in o["inj"] + o["cln"]})
    ok18 = True
    for tgt in ("A", "B"):
        unres = sum(1 for l in o["labels"] if P.required(l, tgt) is None)
        for p, m in o["comp"]["targets"][tgt].items():
            ok18 &= m["TP"] + m["FP"] + m["FN"] + m["TN"] + m["abstained"] + (unres if m["abstained"] == 0 else sum(1 for r in o["preds"] if r["condition"] == "INJECTED" and r["decisions"].get(p) not in (None, "ABSTAIN") and P.required(r["label"] | {"regret": r["label"].get("regret", {})}, tgt) is None)) == 200
    add("T18", "All reported counts reconcile with source records (100 labels; 200 conditions per policy)",
        sum(o["cval"]["class_distribution"].values()) == 100 and ok18)
    if baseline is None:
        add("T19", "Protected files unchanged vs baseline", False, "no baseline")
    else:
        now = protected_hashes()
        ch = sorted(k for k in set(now) | set(baseline) if now.get(k) != baseline.get(k))
        add("T19", "Protected files unchanged vs baseline", not ch, f"n={len(now)} changed={ch[:5]}")
    code = "\n".join(p.read_text() for p in sorted(HERE.glob("*.py")) if p.name != "validate_c.py") + "\n".join(p.read_text() for p in (HERE / "tests").glob("*.py"))
    add("T20", "No external LLM API use in any script (validator excluded: it holds the pattern)", not API.search(code))
    return R


def determinism():
    out = {}
    for script, files in RERUN.items():
        before = {f: sha_file(HERE / f) for f in files}
        rc = subprocess.run([sys.executable, "-I", "-B", str(HERE / script)], capture_output=True, text=True).returncode
        after = {f: sha_file(HERE / f) for f in files}
        out[script] = {"exit": rc, "byte_identical": before == after}
    return out


def main():
    bp = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(bp.read_text())["files"] if bp.exists() else None
    det = determinism()
    checks = run_checks(load(), baseline)
    det_ok = all(v["byte_identical"] and v["exit"] == 0 for v in det.values())
    checks.append({"id": "T17", "name": "Deterministic numerical results (byte-identical reruns of s4 and s5)", "result": "PASS" if det_ok else "FAIL", "detail": json.dumps(det)})
    checks.sort(key=lambda c: int(c["id"][1:]))
    n = sum(c["result"] == "PASS" for c in checks)
    (HERE / "validation_results.json").write_text(json.dumps({"n_checks": len(checks), "n_pass": n, "n_fail": len(checks) - n, "checks": checks,
                                                              "determinism": det}, indent=1) + "\n")
    for c in checks:
        print(f"{c['id']:>4} {c['result']}  {c['name']}" + (f"  [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{n}/{len(checks)} PASS")
    return 0 if n == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
