#!/usr/bin/env python3
"""Section 3.2 — blinded, stratified human-annotation package for answer-to-parameter mapping.
One condition per conversation (no counterpart exposure). Package shows only target-turn information plus the
system's proposed mapping. The private key (condition ids, strata) is kept in a separate file never given to annotators.
No labels, Gold IR, statements, injection identity or policy decisions are read for the package content.
Run: python3 -I -B m1_build_annotation_package.py
"""

import collections
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
T1, T3, T4 = I / "step5c_task1_controlled_injection_100", I / "step5c_task3_partial_model_clarification", I / "step5c_task4_evidence_consequence_clarification"
QUOTA = {"deterministic_positional": 16, "deterministic_nearest_or_sense": 12, "semantic_mapped": 18, "semantic_partial": 6, "semantic_ambiguous": 14,
         "new_structure": 8, "multi_value_answer": 6}
FIELDS = ["item_id", "dialogue_before_answer", "agent_question", "user_answer", "agent_partial_model", "proposed_mapping"]
LABEL_COLS = ["role_label", "variable_label", "constraint_label", "value_label", "span_label", "new_structure_label", "ambiguity_label", "overall_label"]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    conds = {c["condition_id"]: c for c in jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl")}
    maps = {m["condition_id"]: m for m in jl(T4 / "semantic_mapping_results.jsonl")}
    st3 = {s["condition_id"]: s for s in jl(T3 / "information_states.jsonl")}
    r1 = {p["conversation_id"]: p["model"] for p in jl(T3 / "partial_models.jsonl")}
    idmap = json.loads((T4 / "semantic_mapper_case_mapping.json").read_text())["mapping"]
    sem = {}
    for b in (1, 2):
        for r in json.loads((T4 / f"semantic_mapper_io/mapper_output_batch{b}.json").read_text())["cases"]:
            sem[idmap[r["case_id"]]] = r

    def stratum(cid):
        m = maps[cid]
        if m["mapping_stage"] == "1_deterministic":
            return "deterministic_positional" if "POSITIONAL" in m["mapping_confidence_type"] else "deterministic_nearest_or_sense"
        rec = sem.get(cid, {})
        if rec.get("new_constraints") and m["mapping_status"] == "MAPPED":
            return "new_structure"
        if len([q for q in rec.get("quantities") or [] if q.get("parameter_role") != "not_a_model_parameter"]) >= 3 and m["mapping_status"] == "MAPPED":
            return "multi_value_answer"
        return {"MAPPED": "semantic_mapped", "PARTIALLY_MAPPED": "semantic_partial"}.get(m["mapping_status"], "semantic_ambiguous")

    def proposed(cid):
        m, model = maps[cid], r1.get(conds[cid]["conversation_id"]) or {}
        names = {v["id"]: v.get("name") for v in model.get("variables", [])}
        if m["mapping_stage"] == "1_deterministic":
            return {"method_note": "deterministic slot filling", "entries": [{"number": a.get("raw"), "value": a.get("value"), "role": a["slot"].get("element"),
                    "variable": names.get(a["slot"].get("var"), a["slot"].get("var")), "constraint": a["slot"].get("constraint_id")}
                    for a in st3[cid]["insertion"].get("assigned") or []] or [{"role": "objective_sense", "value": "(sense stated in answer)"}],
                    "status": m["mapping_status"]}
        rec = sem.get(cid, {})
        applied = set(m["detail"].get("applied") or [])
        return {"method_note": "semantic mapping (applied only when uniquely supported)", "status": m["mapping_status"],
                "entries": [{"number": q.get("raw"), "value": q.get("value"), "is_percent": q.get("is_percent"), "role": q.get("parameter_role"),
                             "variable": names.get(q.get("variable_reference"), q.get("variable_reference")), "constraint": q.get("constraint_reference"),
                             "candidates": q.get("mapping_candidates"), "marked": q.get("mapping_confidence_type"), "used_in_model": q.get("raw") in applied,
                             "source_spans": q.get("source_spans")} for q in rec.get("quantities") or []],
                "new_constraints": rec.get("new_constraints") or [], "new_variables": rec.get("new_variables") or [],
                "objective_sense": rec.get("objective_sense")}

    by_conv = collections.defaultdict(list)
    for cid in conds:
        by_conv[conds[cid]["conversation_id"]].append(cid)
    filled = collections.Counter()
    chosen = []
    for conv in sorted(by_conv, key=lambda c: h("t5ann|" + c)):
        opts = sorted(by_conv[conv], key=lambda c: h("t5pick|" + c))
        best = min(opts, key=lambda c: filled[stratum(c)] / QUOTA.get(stratum(c), 1))
        s = stratum(best)
        if filled[s] < QUOTA.get(s, 0):
            filled[s] += 1
            chosen.append(best)
    rows, key = [], []
    for cid in chosen:
        c = conds[cid]
        model = r1.get(c["conversation_id"])
        iid = "MA-" + h("t5item|" + cid)[:8]
        rows.append({"item_id": iid,
                     "dialogue_before_answer": "\n".join(f"AGENT: {t['agent']}\nUSER: {t['user']}" for t in c["dialogue_prefix"]),
                     "agent_question": c["question"], "user_answer": c["answer"],
                     "agent_partial_model": json.dumps({k: model.get(k) for k in ("variables", "objective", "constraints")} if model else None, ensure_ascii=False),
                     "proposed_mapping": json.dumps(proposed(cid), ensure_ascii=False)})
        key.append({"item_id": iid, "condition_id": cid, "stratum": stratum(cid), "mapping_stage": maps[cid]["mapping_stage"]})
    rows.sort(key=lambda r: r["item_id"])
    with open(HERE / "mapping_annotation_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "mapping_annotation_template.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "annotator_id", "annotation_date"] + LABEL_COLS + ["comments"])
        w.writeheader()
        for r in rows:
            w.writerow({"item_id": r["item_id"]})
    (HERE / "mapping_annotation_private_key.json").write_text(json.dumps(
        {"note": "PRIVATE — analysis side only, never give to annotators", "items": sorted(key, key=lambda k: k["item_id"]),
         "stratum_counts": dict(filled), "quota": QUOTA, "pool_size": len(conds)}, indent=1) + "\n")
    print(len(rows), dict(filled))


if __name__ == "__main__":
    main()
