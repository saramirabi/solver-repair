#!/usr/bin/env python3
"""Upstream post-processing (no labels). Stages, each runnable separately:
  r1       R1 outputs -> r1/partial_models.jsonl (identical rule to Task 2 d2: every value whose span is not verbatim in the
           permitted text is set to null, never repaired) + r1/r1_coverage.json
  claude   Claude-policy outputs -> claude_policy/claude_policy_decisions.jsonl (Task 1 format, with condition_id for the runner)
  mapper_inputs  deterministic mapping (Task 4 semantic_mapper.deterministic) on every condition; failures -> isolated
           semantic-mapper inputs, pair members in different groups (A -> part files of batch1, B -> batch2), <= 40 cases/part
  mapper   merge mapper part outputs -> mapper/mapper_output_batch{1,2}.json + mapper/semantic_mapper_case_mapping.json
Run: python3 -I -B u2_postprocess.py r1|claude|mapper_inputs|mapper
"""

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parent
sys.path.insert(0, str(I / "step5c_task2_consequence_aware_clarification"))
sys.path.insert(0, str(I / "step5c_task4_evidence_consequence_clarification"))
from d1_models import span_ok, to_linear, validate_provenance  # noqa: E402
import semantic_mapper as SM  # noqa: E402

PROMPTS = I / "step5c_task5_methodological_refinement/prompts"
OLD_T4 = "internal/step5c_task4_evidence_consequence_clarification/semantic_mapper_io"


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def h(*p):
    return hashlib.sha256("|".join(["eval300-upstream", *map(str, p)]).encode()).hexdigest()


def stage_r1():
    maps = json.loads((HERE / "evaluator_only/upstream_id_maps.json").read_text())["r1"]
    rows, cov = [], collections.Counter()
    for b in (1, 2, 3):
        cases = {c["case_id"]: c for c in json.loads((HERE / f"r1/r1_input_batch{b}.json").read_text())["cases"]}
        seen = set()
        for line in (HERE / f"r1/r1_models_batch{b}.jsonl").read_text().splitlines():
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                cov["unparsable_lines"] += 1
                continue
            cid = m.get("case_id")
            if cid not in cases or cid in seen:
                cov["unknown_or_duplicate"] += 1
                continue
            seen.add(cid)
            c = cases[cid]
            text = "\n" + "\n".join(f"{t['agent']}\n{t['user']}" for t in c["dialogue_so_far"]) + "\n" + (c["agent_question"] or "")
            bad = validate_provenance(m, text)
            if bad:
                for t in m.get("objective", {}).get("coefficients", []):
                    if t.get("value") is not None and not (t.get("span") and span_ok(t["span"], text)):
                        t["value"] = None
                for con in m.get("constraints", []):
                    for t in con.get("terms", []) or []:
                        if t.get("value") is not None and not (t.get("span") and span_ok(t["span"], text)):
                            t["value"] = None
                    for k in ("rhs", "fraction", "factor"):
                        d = con.get(k)
                        if isinstance(d, dict) and d.get("value") is not None and not (d.get("span") and span_ok(d["span"], text)):
                            d["value"] = None
                if "sense_span" in bad:
                    m["objective"]["sense"] = None
            lin, why = to_linear(m)
            rows.append({"conversation_id": maps[cid], "case_id": cid, "model": m, "provenance_violations": bad, "provenance_ok": not bad,
                         "complete_before_answer": lin is not None, "incomplete_reason": why,
                         "provenance": "CLAUDE_CODE_SUBAGENT_BLIND_RECONSTRUCTION (R1, eval300)"})
        for cid in cases:
            if cid not in seen:
                rows.append({"conversation_id": maps[cid], "case_id": cid, "model": None, "provenance_ok": False, "complete_before_answer": False,
                             "incomplete_reason": "no reconstruction returned", "provenance": "CLAUDE_CODE_SUBAGENT_BLIND_RECONSTRUCTION (R1, eval300)"})
    rows.sort(key=lambda r: r["conversation_id"])
    (HERE / "r1/partial_models.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    out = {"n": len(rows), "returned": sum(r["model"] is not None for r in rows), "provenance_ok": sum(r["provenance_ok"] for r in rows),
           "values_nulled_cases": sum(bool(r.get("provenance_violations")) for r in rows),
           "complete_before_answer": sum(r["complete_before_answer"] for r in rows),
           "with_asked_slots": sum(bool((r["model"] or {}).get("asked_slots")) for r in rows), **cov}
    (HERE / "r1/r1_coverage.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


def stage_claude():
    maps = json.loads((HERE / "evaluator_only/upstream_id_maps.json").read_text())["claude_policy"]
    out, prob = [], collections.Counter()
    for b in range(1, 7):
        ids = {c["case_id"] for c in json.loads((HERE / f"claude_policy/policy_batch_{b}.json").read_text())["cases"]}
        seen = set()
        for line in (HERE / f"claude_policy/decisions_batch_{b}.jsonl").read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                prob["unparsable"] += 1
                continue
            if d.get("case_id") not in ids or d["case_id"] in seen or d.get("decision") not in ("CLARIFY", "ACCEPT"):
                prob["invalid_or_duplicate"] += 1
                continue
            seen.add(d["case_id"])
            out.append({**{k: d.get(k) for k in ("case_id", "decision", "confidence", "rationale")}, "batch": b,
                        "condition_id": maps[d["case_id"]]["condition_id"],
                        "provenance": "CLAUDE_CODE_SUBAGENT (isolated context, claude-opus-5-5), eval300", "blinding_status": "ISOLATED_SUBAGENT_RESTRICTED_INPUTS_NOT_SANDBOXED"})
        prob["missing"] += len(ids - seen)
    (HERE / "claude_policy/claude_policy_decisions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(out, key=lambda r: r["case_id"])))
    print({"decisions": len(out), "clarify": sum(r["decision"] == "CLARIFY" for r in out), **prob})


def stage_mapper_inputs():
    r1 = {r["conversation_id"]: r["model"] for r in jl(HERE / "r1/partial_models.jsonl")}
    conds = jl(HERE / "injected_conversations.jsonl") + jl(HERE / "clean_control_conversations.jsonl")
    fails = []
    for c in conds:
        _, rec, why = SM.deterministic(r1.get(c["conversation_id"]), c["answer"])
        if rec is None:
            fails.append(c)
    convs = sorted({c["conversation_id"] for c in fails})
    half = {cid: i % 2 for i, cid in enumerate(sorted(convs, key=lambda x: h("mapgrp", x)))}
    groups, idmap = {0: [], 1: []}, {}
    for c in fails:
        g = half[c["conversation_id"]] if c["condition"] == "INJECTED" else 1 - half[c["conversation_id"]]
        oid = "Q" + h("t5map", c["condition_id"])[:10]
        idmap[oid] = c["condition_id"]
        m = r1.get(c["conversation_id"]) or {}
        groups[g].append({"case_id": oid, "dialogue_so_far": [{"agent": t["agent"], "user": t["user"]} for t in c["dialogue_prefix"]],
                          "agent_question": c["question"], "user_answer": c["answer"],
                          "agent_partial_model": {k: m.get(k) for k in ("variables", "objective", "constraints")} if m else None})
    (HERE / "mapper").mkdir(exist_ok=True)
    tmpl = (PROMPTS / "semantic_mapper_prompt_v1_batch1.txt").read_text()
    parts = []
    for g, rows in groups.items():
        rows.sort(key=lambda r: r["case_id"])
        for k in range(0, len(rows), 40):
            name = f"g{g + 1}_part{k // 40 + 1}"
            (HERE / f"mapper/mapper_input_{name}.json").write_text(json.dumps({"cases": rows[k:k + 40]}, indent=1, ensure_ascii=False))
            p = tmpl.replace(f"{OLD_T4}/mapper_input_batch1.json", str(HERE / f"mapper/mapper_input_{name}.json")) \
                    .replace(f"{OLD_T4}/mapper_output_batch1.json", str(HERE / f"mapper/mapper_output_{name}.json"))
            assert OLD_T4 not in p
            (HERE / f"prompts_used/semantic_mapper_{name}.txt").write_text(p)
            parts.append(name)
    (HERE / "evaluator_only/mapper_private_map.json").write_text(json.dumps({"mapping": idmap, "parts": parts}, indent=1) + "\n")
    print({"conditions": len(conds), "deterministic_failures": len(fails), "parts": parts, "group_sizes": {g + 1: len(r) for g, r in groups.items()}})


def stage_mapper():
    pm = json.loads((HERE / "evaluator_only/mapper_private_map.json").read_text())
    merged = {1: [], 2: []}
    prob = collections.Counter()
    for name in pm["parts"]:
        inp = [c["case_id"] for c in json.loads((HERE / f"mapper/mapper_input_{name}.json").read_text())["cases"]]
        out = json.loads((HERE / f"mapper/mapper_output_{name}.json").read_text())["cases"]
        got = {r["case_id"]: r for r in out if r.get("case_id") in inp}
        prob["missing"] += len(set(inp) - set(got))
        merged[int(name[1])] += [got[i] for i in inp if i in got]
    for g, rows in merged.items():
        (HERE / f"mapper/mapper_output_batch{g}.json").write_text(json.dumps({"cases": rows}, indent=1, ensure_ascii=False))
    (HERE / "mapper/semantic_mapper_case_mapping.json").write_text(json.dumps({"note": "runner/evaluator side only", "mapping": pm["mapping"]}, indent=1) + "\n")
    print({"merged": {g: len(r) for g, r in merged.items()}, "status": dict(collections.Counter(r.get("mapping_status") for rows in merged.values() for r in rows)), **prob})


if __name__ == "__main__":
    {"r1": stage_r1, "claude": stage_claude, "mapper_inputs": stage_mapper_inputs, "mapper": stage_mapper}[sys.argv[1]]()
