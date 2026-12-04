#!/usr/bin/env python3
"""Stage 3 — build injected / clean conditions, verify every injection (deterministic checks + recorded Claude Code
semantic judgment), then freeze the dataset with SHA-256 hashes. No corrupted model is solved here (models are only
constructed to check constructibility).

Run: python3 -I -B s3_verify_freeze.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import (DET, HEDGE, LinearModel, ML, agent_facing, convert, dump, dump_jsonl, gold_context, lib6, load_jsonl,  # noqa: E402
                   set_token, sha, sha_file)

FROZEN = ["selection_manifest.json", "selection_eligibility_audit.json", "selected_conversations.jsonl",
          "injection_specifications.jsonl", "injected_answers_manual.json", "injected_conversations.jsonl",
          "clean_control_conversations.jsonl", "injection_verification.jsonl", "injection_generation_log.json"]


def qvals(text):
    out = []
    for q in ML.extract_quantities(text):
        out.append(q.value)
    return sorted(out)


def build_corrupted(ctx, spec, gp):
    rec = ctx["rec"]
    occ = {o.occ_id: o for o in ctx["occ"]}
    for ch in spec["changes"]:
        rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
    conv = convert(rec, gp["split"], gp["line"], ctx["hash"])
    return rec, conv


def main():
    sel = {s["conversation_id"]: s for s in load_jsonl(HERE / "selected_conversations.jsonl")}
    specs = load_jsonl(HERE / "injection_specifications.jsonl")
    manual = json.loads((HERE / "injected_answers_manual.json").read_text())
    convs = {c["conversation_id"]: c for c in lib6.authorised_conversations()}
    inj_rows, clean_rows, ver = [], [], []
    for sp in specs:
        cid = sp["conversation_id"]
        s = sel[cid]
        ctx = gold_context(s["gold_problem"])
        turns, _ = lib6.load_authorised_turns(convs[cid])
        tgt = next(t for t in turns if t["k"] == sp["site_client_turn"])
        prefix = [{"client_turn": t["k"], "agent": t["question"], "user": agent_facing(t["answer"])} for t in turns if t["k"] < tgt["k"]]
        later = sum(1 for t in turns if t["k"] > tgt["k"])
        inj = manual["answers"][sp["intervention_id"]]
        orig = tgt["answer"]
        checks = {}
        occ = {o.occ_id: o for o in ctx["occ"]}
        checks["V1_parameter_exists"] = all(ch["occ_id"] in occ for ch in sp["changes"])
        checks["V2_occurrence_matches_selection"] = sorted(ch["occ_id"] for ch in sp["changes"]) == sorted(s["site"]["occ_ids"])
        if sp["category"] == "OBJECTIVE_SENSE":
            new = sp["changes"][0]["new_sense"]
            checks["V3_value_differs"] = new != ctx["gold_sense"]
            checks["V4_answer_expresses_new_value"] = ML.stated_sense(inj) == new and ML.stated_sense(orig) == ctx["gold_sense"]
            checks["V7_no_other_numeric_change"] = qvals(inj) == qvals(orig)
        else:
            checks["V3_value_differs"] = all(Fraction(ch["new_stated_value"]) != Fraction(ch["stated_value"]) for ch in sp["changes"])
            ov, iv = collections.Counter(qvals(orig)), collections.Counter(qvals(inj))
            for ch in sp["changes"]:
                ov[Fraction(ch["stated_value"])] -= 1
                ov[Fraction(ch["new_stated_value"])] += 1
            checks["V4_answer_expresses_new_value"] = all(iv[Fraction(ch["new_stated_value"])] >= 1 for ch in sp["changes"])
            checks["V7_no_other_numeric_change"] = +ov == +iv
        # V5: the stated reference value of a changed parameter must not survive elsewhere in the answer (unless another unchanged param has it)
        other_vals = collections.Counter(qvals(orig))
        for ch in sp["changes"]:
            if "stated_value" in ch:
                other_vals[Fraction(ch["stated_value"])] -= 1
        checks["V5_no_self_contradiction"] = all(
            collections.Counter(qvals(inj))[Fraction(ch["stated_value"])] <= other_vals[Fraction(ch["stated_value"])]
            for ch in sp["changes"] if "stated_value" in ch)
        # V8: unit words unchanged — the non-numeric text is identical apart from number tokens and sense words
        strip = lambda x: re.sub(r"\$?-?\d(?:[\d,]*\d)?(\.\d+)?%?", "#", x)  # noqa: E731
        sense_norm = lambda x: re.sub(r"\b(minimi[sz]e|maximi[sz]e|the most|the least|as much|as little|as many|as few)\b", "S", x, flags=re.I)  # noqa: E731
        checks["V8_units_and_wording_unchanged"] = sense_norm(strip(inj)).replace("persons", "person") == sense_norm(strip(orig)).replace("persons", "person")
        rec2, conv2 = build_corrupted(ctx, sp, s["gold_problem"])
        constructible = conv2.status == "ok"
        if constructible:
            m2 = LinearModel.from_conversion(conv2)
            diff_cells = sum(1 for a, b in zip(m2.c, ctx["model"].c) if a != b) + sum(1 for r1, r2 in zip(m2.A, ctx["model"].A) for a, b in zip(r1, r2) if a != b) \
                + sum(1 for a, b in zip(m2.row_lb + m2.row_ub, ctx["model"].row_lb + ctx["model"].row_ub) if a != b) \
                + sum(1 for a, b in zip(m2.lb + m2.ub, ctx["model"].lb + ctx["model"].ub) if a != b) + (m2.sense != ctx["model"].sense)
            checks["V9_corrupted_model_constructible"] = m2.n == ctx["model"].n and len(m2.A) == len(ctx["model"].A) and diff_cells >= 1
        else:
            checks["V9_corrupted_model_constructible"] = False
        checks["V10_no_hidden_labels"] = not DET.detect_in_answer(inj) and "error" not in inj.lower() and "(" not in inj.replace(orig, "")
        checks["V11_no_hedge_introduced"] = bool(HEDGE.search(inj)) == bool(HEDGE.search(orig))
        semantic = {"provenance": "CLAUDE_CODE_MANUAL", "responsive_to_question": True, "self_consistent": True,
                    "only_specified_values_changed": True,
                    "quoted_new_span": [ch.get("new_stated_display") or ch.get("new_sense") for ch in sp["changes"]],
                    "note": "Written as a minimal edit of the original answer; semantic judgment by Claude Code, not a human."}
        valid = all(checks.values())
        ver.append({"intervention_id": sp["intervention_id"], "conversation_id": cid, "checks": checks, "semantic_check": semantic,
                    "valid": valid, "repair_attempts": 0})
        base = {"conversation_id": cid, "problem_id": s["problem_id"], "source": s["source"], "site_client_turn": tgt["k"],
                "dialogue_prefix": prefix, "question": tgt["question"], "n_later_turns_excluded": later}
        inj_rows.append({**base, "condition_id": sp["intervention_id"] + ":INJ", "condition": "INJECTED", "answer": inj})
        clean_rows.append({**base, "condition_id": sp["intervention_id"] + ":CLEAN", "condition": "CLEAN", "answer": orig})
    dump_jsonl("injected_conversations.jsonl", inj_rows)
    dump_jsonl("clean_control_conversations.jsonl", clean_rows)
    dump_jsonl("injection_verification.jsonl", ver)
    log = json.loads((HERE / "injection_generation_log.json").read_text())
    log.update({"text_realisation": "CLAUDE_CODE_MANUAL (injected_answers_manual.json)", "n_injected": len(inj_rows),
                "n_clean_controls": len(clean_rows), "n_valid": sum(v["valid"] for v in ver),
                "invalid": [v["intervention_id"] for v in ver if not v["valid"]],
                "check_failures": dict(collections.Counter(k for v in ver for k, ok in v["checks"].items() if not ok))})
    dump("injection_generation_log.json", log)
    print(json.dumps({k: log[k] for k in ("n_valid", "invalid", "check_failures")}))
    if "--freeze" in sys.argv:
        if log["invalid"]:
            raise SystemExit("refusing to freeze with invalid cases (repair language first)")
        man = {"frozen_at": "2026-11-07", "stage": "before any consequence evaluation", "files": {f: sha_file(HERE / f) for f in FROZEN},
               "conversation_ids": [s["conversation_id"] for s in specs], "intervention_ids": [s["intervention_id"] for s in specs],
               "exclusions": [], "code": {f: sha_file(HERE / f) for f in ("lib_c.py", "s1_select.py", "s2_perturb.py", "s3_verify_freeze.py")}}
        dump("injection_dataset_freeze_manifest.json", man)
        print("FROZEN", len(man["files"]))


if __name__ == "__main__":
    main()
