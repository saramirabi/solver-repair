#!/usr/bin/env python3
"""Phase A (part 1): verify Task 1-3 findings from frozen artifacts; audit the Task 3 mapping failures; build the
isolated inputs for the semantic mapper (Claude Code subagents). Inputs carry opaque ids only; the two members of a
clean/injected pair are always placed in DIFFERENT batches. No labels, specifications, Gold IR or statements.
Run: python3 -I -B a1_verify_and_audit.py
"""

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
T3 = HERE.parent / "step5c_task3_partial_model_clarification"
sys.path.insert(0, str(T2))
from d1_models import ML  # noqa: E402

WORDNUM = re.compile(r"\b(half|third|quarter|twice|double|triple|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)\b", re.I)


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def dump(n, o):
    (HERE / n).write_text(json.dumps(o, indent=1, default=str) + "\n")


def verify():
    lab = jl(T1 / "consequence_labels.jsonl")
    cc = collections.Counter(l["consequence_class"] for l in lab)
    t1 = {"distinct_problems": len({l["problem_id"] for l in lab}), "injections": len(jl(T1 / "injected_conversations.jsonl")),
          "clean": len(jl(T1 / "clean_control_conversations.jsonl")),
          "consequential": sum(v for k, v in cc.items() if k.startswith("CONSEQUENTIAL")), "harmless": cc["HARMLESS"],
          "tie": cc["TIE_DEPENDENT"], "no_decision": sum(v for k, v in cc.items() if k.startswith("NO_DECISION"))}
    a3 = json.loads((T3 / "information_state_audit.json").read_text())["task2_figures_verification"]["recomputed_from_frozen_task2"]
    ev = json.loads((T3 / "b5_evaluation_results.json").read_text())["STRICT_V12"]["B"]
    disc = json.loads((T3 / "b5_discrimination_analysis.json").read_text())["strict_v12"]
    st = json.loads((T3 / "information_state_audit.json").read_text())
    t3 = {"B5H_imm_coverage": round(ev["imm:B5-H"]["coverage"], 3), "B5H_imm_recall": round(ev["imm:B5-H"]["recall_all"], 3),
          "B5H_imm_fcr": round(ev["imm:B5-H"]["fcr_clean_all"], 3), "B2_fcr": round(ev["base:B2_RULES"]["fcr_clean_all"], 3),
          "B5H_imm_questions": ev["imm:B5-H"]["counts"].get("CLARIFY"), "B2_questions": ev["base:B2_RULES"]["counts"].get("CLARIFY"),
          "B5H_deferred": ev["imm:B5-H"]["counts"].get("DEFER"),
          "S_auc_range": [disc["auc"]["E1_target_turn"]["S_mean_loss"]["auc"], disc["auc"]["E2_release"]["S_mean_loss"]["auc"]],
          "math_variant_pair_agreement": [disc["clean_vs_injected_action_agreement"][k]["rate"] for k in ("B5-P", "B5-R", "B5-V", "B5-H")],
          "not_mapped": st["applicability"]["NOT_MAPPED"]}
    brief = {"t1": {"distinct_problems": 100, "injections": 100, "clean": 100, "consequential": 54, "harmless": 42, "tie": 2, "no_decision": 2},
             "t2": {"B4_S1_coverage": 0.23, "B2_recall_strict_B": 0.51, "B4_S1+B2_recall_strict_B": 0.47, "B4_S2+B2_recall_strict_B": 0.83,
                    "undetectable_share": 0.75},
             "t3": {"B5H_imm_coverage": 0.38, "B5H_imm_recall": 0.38, "B5H_imm_fcr": 0.18, "B2_fcr": 0.38, "B5H_imm_questions": 41, "B2_questions": 76,
                    "B5H_deferred": 111, "not_mapped": 48}}
    t2 = dict(a3, undetectable_share=round(a3["S1_undetectable_required"] / a3["S1_required_total"], 3))
    ok = t1 == brief["t1"] and all(abs(float(t2[k]) - v) < 0.01 for k, v in brief["t2"].items()) and \
        all(abs(float(t3[k]) - v) < 0.006 for k, v in brief["t3"].items())
    return {"brief": brief, "recomputed": {"t1": t1, "t2": t2, "t3": t3}, "all_match": ok}


def cause(state, model, answer, question):
    """Heuristic primary cause + flags for a Task 3 mapping failure (documented in mapping_methodology.md)."""
    st = state["insertion"]["status"]
    qs = ML.extract_quantities(answer)
    slots = (model or {}).get("asked_slots") or []
    num_slots = [s for s in slots if s.get("element") != "objective_sense"]
    flags = []
    if WORDNUM.search(answer):
        flags.append("number_words_or_relations_in_answer")
    if any(q.percent for q in qs) and not any(s.get("element") == "ratio_fraction" for s in slots):
        flags.append("percent_without_ratio_slot")
    if len(qs) > len(num_slots):
        flags.append("more_numbers_than_slots")
    if state["applicability"] == "NO_MODEL":
        return "8_MISSING_MODEL_STRUCTURE", flags + ["no_variables_at_target_turn"]
    if st == "SENSE_NOT_STATED_IN_ANSWER":
        return "6_OBJECTIVE_SENSE_AMBIGUITY", flags
    if st == "NO_ASKED_SLOT":
        if ML.stated_sense(answer) in ("minimize", "maximize"):
            return "6_OBJECTIVE_SENSE_AMBIGUITY", flags + ["sense_answer_without_sense_slot"]
        return "3_AMBIGUOUS_AGENT_QUESTION", flags + ["reconstructor_found_no_asked_parameter"]
    if len(qs) > len(num_slots):
        return "4_MULTI_VALUE_USER_ANSWER", flags + ["answer_introduces_parameters_absent_from_model"]
    if len(qs) < len(num_slots):
        return ("5_IMPLICIT_PARAMETER_REFERENCE" if "number_words_or_relations_in_answer" in flags else "7_CONSTRAINT_INDEX_AMBIGUITY"), flags
    if "percent_without_ratio_slot" in flags:
        return "9_UNIT_MISMATCH", flags
    return "1_MISSING_VARIABLE_IDENTITY", flags + ["nearest_variable_mention_not_unique"]


def main():
    ver = verify()
    st = {s["condition_id"]: s for s in jl(T3 / "information_states.jsonl")}
    pm = {p["conversation_id"]: p["model"] for p in jl(T3 / "partial_models.jsonl")}
    conds = jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl")
    fails, aud = [], []
    for c in conds:
        s = st[c["condition_id"]]
        if s["applicability"] in ("NOT_MAPPED", "NO_MODEL"):
            pc, fl = cause(s, pm.get(c["conversation_id"]), c["answer"], c["question"])
            aud.append({"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "task3_status": s["insertion"]["status"],
                        "task3_applicability": s["applicability"], "primary_cause": pc, "flags": fl})
            fails.append(c)
    dump("prior_findings_verification.json", ver)
    dump("mapping_failure_audit.json", {"n_failures": len(aud), "scope": "Task 3 NOT_MAPPED (48) + NO_MODEL (14) conditions",
                                        "primary_cause_counts": dict(collections.Counter(a["primary_cause"] for a in aud)),
                                        "flag_counts": dict(collections.Counter(f for a in aud for f in a["flags"])),
                                        "method": "deterministic heuristic over agent-side information only (see mapping_methodology.md)", "cases": aud})
    # isolated semantic-mapper inputs: opaque ids, pair members in different batches
    convs = sorted({c["conversation_id"] for c in fails})
    half = {cid: i % 2 for i, cid in enumerate(convs)}
    batches, idmap = {0: [], 1: []}, {}
    for c in fails:
        b = half[c["conversation_id"]] if c["condition"] == "INJECTED" else 1 - half[c["conversation_id"]]
        oid = "Q" + hashlib.sha256(("t4map|" + c["condition_id"]).encode()).hexdigest()[:10]
        idmap[oid] = c["condition_id"]
        m = pm.get(c["conversation_id"]) or {}
        batches[b].append({"case_id": oid, "dialogue_so_far": [{"agent": t["agent"], "user": t["user"]} for t in c["dialogue_prefix"]],
                           "agent_question": c["question"], "user_answer": c["answer"],
                           "agent_partial_model": {k: m.get(k) for k in ("variables", "objective", "constraints")} if m else None})
    io = HERE / "semantic_mapper_io"
    io.mkdir(exist_ok=True)
    for b, rows in batches.items():
        rows.sort(key=lambda r: r["case_id"])
        (io / f"mapper_input_batch{b + 1}.json").write_text(json.dumps({"cases": rows}, indent=1) + "\n")
    dump("semantic_mapper_case_mapping.json", {"note": "EVALUATOR/BOOKKEEPING SIDE ONLY - never given to the mapper", "mapping": idmap,
                                              "batch_sizes": {b + 1: len(r) for b, r in batches.items()}})
    print(json.dumps({"verify_all_match": ver["all_match"], "n_failures": len(aud),
                      "causes": dict(collections.Counter(a["primary_cause"] for a in aud)), "batches": {b + 1: len(r) for b, r in batches.items()}}, indent=1))


if __name__ == "__main__":
    main()
