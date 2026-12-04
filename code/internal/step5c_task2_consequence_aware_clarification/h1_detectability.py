#!/usr/bin/env python3
"""Task H — operational detectability (allowed information only) vs consequence.
Evidence types (S1): prior explicit value for the same slot (R1 reconstruction, before the answer), internal
contradiction, unit inconsistency, mathematical impossibility (negative value / candidate model without decision),
goal reversal vs an earlier stated goal. 'Unusual value' (magnitude outlier) is recorded separately and NOT counted as
an observable contradiction. S2 adds: conflict with the task statement (R2 value for the same slot, or a candidate
number absent from the statement).
Run: python3 -I -B h1_detectability.py
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(T1))
from d1_models import insert_answer, slot_values  # noqa: E402
from a1_audit import target_status  # noqa: E402
from lib_c import ML  # noqa: E402


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def differs(a, b):
    if a is None or b is None:
        return False
    if isinstance(a, str) or isinstance(b, str):
        return a != b
    return abs(float(a) - float(b)) > 1e-9 * max(1, abs(float(b)))


def main():
    mp = json.loads((HERE / "reconstruction_case_mapping.json").read_text())["mapping"]
    R = {}
    for tr, f in (("S1", "dialogue_only_reconstructed_models.jsonl"), ("S2", "task_informed_reconstructed_models.jsonl")):
        R[tr] = {mp[r["case_id"]]: r["model"] for r in jl(HERE / f)}
    preds = {p["condition_id"]: p for p in jl(T1 / "policy_predictions.jsonl")}
    b4 = {p["condition_id"]: p for p in jl(HERE / "b4_policy_predictions.jsonl")}
    labels = {l["conversation_id"]: l for l in jl(T1 / "consequence_labels.jsonl")}
    stated_earlier = {}
    try:
        an = json.loads((T1 / "error_consequence_analysis_tables.json").read_text())
    except FileNotFoundError:
        an = {}
    statements = {mp[c["case_id"]]: c["problem_statement"] for c in json.loads((HERE / "reconstruction_io/r2_input.json").read_text())["cases"]}
    conds = jl(T1 / "injected_conversations.jsonl") + jl(T1 / "clean_control_conversations.jsonl")
    out = []
    for c in conds:
        cid = c["conversation_id"]
        p = preds[c["condition_id"]]
        sig = set(p["b2_signals"])
        ev = {}
        for tr in ("S1", "S2"):
            base = R[tr].get(cid)
            prior = False
            if base:
                slots = base.get("asked_slots") or []
                before = slot_values(base, slots)
                m_a, ins = insert_answer(base, c["answer"])
                after = slot_values(m_a, slots) if ins["status"] == "OK" else [None] * len(slots)
                prior = any(differs(a, b) for a, b in zip(after, before))
            ev[tr] = prior
        doc_vals = {round(float(q.value / 100 if q.percent else q.value), 9) for q in ML.extract_quantities(statements[cid])} | \
                   {round(float(q.value), 9) for q in ML.extract_quantities(statements[cid])}
        ans_vals = [round(float(q.value / 100 if q.percent else q.value), 9) for q in ML.extract_quantities(c["answer"])]
        absent = any(v not in doc_vals and round(v * 100, 9) not in doc_vals for v in ans_vals)
        s_ans = ML.stated_sense(c["answer"])
        stmt_sense_conflict = s_ans in ("minimize", "maximize") and ML.stated_sense(statements[cid]) in ("minimize", "maximize") and s_ans != ML.stated_sense(statements[cid])
        no_dec = "no decision" in str(b4[c["condition_id"]]["B4_S1"].get("reason", ""))
        s1 = {"prior_explicit_value_conflict": ev["S1"], "internal_contradiction": "arithmetic_inconsistency" in sig,
              "unit_inconsistency": "percent_over_100" in sig, "mathematical_impossibility": ("negative_value" in sig) or no_dec,
              "goal_reversal_vs_earlier": "goal_reversal_vs_earlier" in sig}
        s2 = {**s1, "statement_conflict_slot": ev["S2"], "statement_number_absent": absent, "statement_sense_conflict": stmt_sense_conflict}
        lab = labels[cid]
        out.append({"condition_id": c["condition_id"], "conversation_id": cid, "condition": c["condition"], "category": p["category"],
                    "S1_evidence": s1, "S2_evidence": s2, "detectable_S1": any(s1.values()), "detectable_S2": any(s2.values()),
                    "unusual_value_only": "magnitude_outlier" in sig,
                    "target_B": target_status(lab["consequence_class"])["B"] if c["condition"] == "INJECTED" else "NOT_REQUIRED",
                    "consequence_class": lab["consequence_class"] if c["condition"] == "INJECTED" else "CLEAN",
                    "family": lab["nominal_family"], "decisions": {k: p["decisions"].get(k) for k in ("B2_RULES", "CLAUDE_SUBAGENT")} |
                    {"B4_S1": b4[c["condition_id"]]["B4_S1"]["decision"], "B4_S2": b4[c["condition_id"]]["B4_S2"]["decision"]}})
    (HERE / "detectability_assessment.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    inj = [r for r in out if r["condition"] == "INJECTED"]
    mat = {}
    for tr in ("S1", "S2"):
        cells = collections.Counter((("DETECTABLE" if r[f"detectable_{tr}"] else "UNDETECTABLE"), r["target_B"]) for r in inj)
        mat[tr] = {f"{a}|{b}": v for (a, b), v in sorted(cells.items())}
        mat[f"{tr}_clean_false_evidence"] = sum(r[f"detectable_{tr}"] for r in out if r["condition"] == "CLEAN")
        mat[f"{tr}_by_category"] = {cat: dict(collections.Counter(("D|" if r[f"detectable_{tr}"] else "U|") + r["target_B"] for r in inj if r["category"] == cat))
                                    for cat in sorted({r["category"] for r in inj})}
        mat[f"{tr}_by_family"] = {f: dict(collections.Counter(("D|" if r[f"detectable_{tr}"] else "U|") + r["target_B"] for r in inj if r["family"] == f))
                                  for f in sorted({r["family"] for r in inj})}
        mat[f"{tr}_policy_clarify_rate_by_cell"] = {
            f"{('D' if d else 'U')}|{t}": {pol: round(sum(r["decisions"][pol] == "CLARIFY" for r in g) / len(g), 3)
                                          for pol in ("B2_RULES", "CLAUDE_SUBAGENT", "B4_S1", "B4_S2")}
            for (d, t), g in ((k, [r for r in inj if r[f"detectable_{tr}"] == k[0] and r["target_B"] == k[1]])
                              for k in {(r[f"detectable_{tr}"], r["target_B"]) for r in inj}) if g}
    mat["evidence_type_counts_injected"] = {tr: dict(collections.Counter(k for r in inj for k, v in r[f"{tr}_evidence"].items() if v)) for tr in ("S1", "S2")}
    mat["unusual_value_only_injected"] = sum(r["unusual_value_only"] for r in inj)
    (HERE / "detectability_consequence_matrix.json").write_text(json.dumps(mat, indent=1) + "\n")
    print(json.dumps({k: mat[k] for k in ("S1", "S2", "S1_clean_false_evidence", "S2_clean_false_evidence", "evidence_type_counts_injected")}, indent=0))


if __name__ == "__main__":
    main()
