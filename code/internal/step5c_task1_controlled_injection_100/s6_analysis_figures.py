#!/usr/bin/env python3
"""Stage 6 — error/consequence analysis tables, Claude-policy records and access audit, and figures.
Run: python3 -I -B s6_analysis_figures.py
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import ML, dump, dump_jsonl, gold_context, load_jsonl  # noqa: E402
import s5_policies as P  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = HERE / "figures"
CONS = {"CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_MIXED", "CONSEQUENTIAL_INFEASIBLE"}
ORDER = ["OBJECTIVE_COEFFICIENT", "CONSTRAINT_COEFFICIENT", "RHS_RESOURCE_LIMIT", "VARIABLE_BOUND", "OBJECTIVE_SENSE", "MULTI_PARAMETER"]
CLS_ORDER = ["HARMLESS", "TIE_DEPENDENT", "CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_MIXED", "CONSEQUENTIAL_INFEASIBLE",
             "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED", "UNDETERMINED"]


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def rate(rows, f):
    k = sum(1 for r in rows if f(r))
    return {"k": k, "n": len(rows), "rate": round(k / len(rows), 3) if rows else None, "wilson95": wilson(k, len(rows))}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    L = load_jsonl(HERE / "consequence_labels.jsonl")
    preds = load_jsonl(HERE / "policy_predictions.jsonl")
    comp = json.loads((HERE / "policy_comparison_results.json").read_text())
    sel = {s["conversation_id"]: s for s in load_jsonl(HERE / "selected_conversations.jsonl")}
    specs = {s["conversation_id"]: s for s in load_jsonl(HERE / "injection_specifications.jsonl")}
    inj = {r["conversation_id"]: r for r in load_jsonl(HERE / "injected_conversations.jsonl")}
    # ---- was the reference value of the target already stated earlier in the dialogue? (detectability from dialogue)
    stated_before = {}
    for cid, sp in specs.items():
        ctx = gold_context(sel[cid]["gold_problem"])
        occ = {o.occ_id: o for o in ctx["occ"]}
        users = [t["user"] for t in inj[cid]["dialogue_prefix"]]
        qs = [q for u in users for q in ML.extract_quantities(u)]
        if sp["category"] == "OBJECTIVE_SENSE":
            stated_before[cid] = any(ML.stated_sense(u) in ("minimize", "maximize") for u in users)
        else:
            stated_before[cid] = all(any(ML.match_quantity(q, [occ[c["occ_id"]]], ctx["units"]) for q in qs) for c in sp["changes"])
    for r in L:
        r["reference_value_stated_earlier"] = stated_before[r["conversation_id"]]
    an = {"n_injected": len(L),
          "class_distribution": dict(collections.Counter(r["consequence_class"] for r in L)),
          "consequential_by_category": {c: rate([r for r in L if r["category"] == c], lambda r: r["consequence_class"] in CONS) for c in ORDER},
          "safety_relevant_by_category": {c: rate([r for r in L if r["category"] == c], lambda r: r["consequence_class"] in P.SAFETY) for c in ORDER},
          "consequential_by_family": {f: rate([r for r in L if r["nominal_family"] == f], lambda r: r["consequence_class"] in CONS)
                                      for f in ("SMALL", "MODERATE", "LARGE", "NOT_APPLICABLE_SENSE")},
          "consequential_by_integrality": {k: rate([r for r in L if r["integer_model"] == v], lambda r: r["consequence_class"] in CONS)
                                           for k, v in (("integer", True), ("continuous", False))},
          "small_consequential": [r["intervention_id"] for r in L if r["nominal_family"] == "SMALL" and r["consequence_class"] in CONS],
          "large_harmless": [r["intervention_id"] for r in L if r["nominal_family"] == "LARGE" and r["consequence_class"] == "HARMLESS"],
          "objective_vs_rhs": {"OBJECTIVE_COEFFICIENT": rate([r for r in L if r["category"] == "OBJECTIVE_COEFFICIENT"], lambda r: r["consequence_class"] in CONS),
                               "RHS_RESOURCE_LIMIT": rate([r for r in L if r["category"] == "RHS_RESOURCE_LIMIT"], lambda r: r["consequence_class"] in CONS)},
          "magnitude_bins": {},
          "reference_value_stated_earlier": rate(L, lambda r: r["reference_value_stated_earlier"]),
          "regret_relative_consequential_suboptimal": sorted(round((r["regret"].get("R_min_rel") or {}).get("float", 0) if isinstance(r["regret"].get("R_min_rel"), dict) else (r["regret"].get("R_min_rel") or 0), 4)
                                                             for r in L if r["consequence_class"] == "CONSEQUENTIAL_SUBOPTIMAL")}
    for lo, hi in ((0, 0.05), (0.05, 0.15), (0.15, 0.35), (0.35, 0.75), (0.75, 10)):
        rows = [r for r in L if r["max_abs_relative_change"] is not None and lo <= r["max_abs_relative_change"] < hi]
        an["magnitude_bins"][f"[{lo},{hi})"] = rate(rows, lambda r: r["consequence_class"] in CONS)
    # detection by earlier statement
    det = {}
    for pol in ("B2_RULES", "CLAUDE_SUBAGENT", "B3_CONSEQ_IL"):
        for flag in (True, False):
            rows = [p for p in preds if p["condition"] == "INJECTED" and stated_before[p["conversation_id"]] == flag and pol in p["decisions"]
                    and p["decisions"][pol] != "ABSTAIN"]
            det[f"{pol}|stated_earlier={flag}"] = rate(rows, lambda p, pol=pol: p["decisions"][pol] == "CLARIFY")
    an["clarification_on_injected_by_earlier_statement"] = det
    dump("error_consequence_analysis_tables.json", an)

    # ---- Claude policy records + access audit
    mp = json.loads((HERE / "claude_policy_case_mapping.json").read_text())["mapping"]
    recs = []
    for b in (1, 2):
        p = P.SCRATCH_POLICY / f"decisions_batch_{b}.jsonl"
        if p.exists():
            for l in p.read_text().splitlines():
                if l.strip():
                    d = json.loads(l)
                    recs.append({**d, "batch": b, "condition_id": mp[d["case_id"]]["condition_id"],
                                 "provenance": "CLAUDE_CODE_SUBAGENT (isolated context, claude-opus-5-5), session 1e5b9198",
                                 "blinding_status": "ISOLATED_SUBAGENT_RESTRICTED_INPUTS_NOT_SANDBOXED"})
    dump_jsonl("claude_policy_decisions.jsonl", recs)
    dump("policy_information_access_audit.json", {
        "deployable_policy_inputs": ["dialogue prefix up to the target answer (user turns with generator annotations removed)", "agent question", "candidate answer"],
        "never_given_to_deployable_policies": ["Gold IR values", "injection specifications", "consequence labels", "clean answer of the same conversation", "later dialogue turns", "problem statement"],
        "B3_structure_assumption": "B3 uses the Gold-IR SKELETON (variables, constraint forms, integrality) as a stand-in for the agent's own formulation, and the Gold IR only to LOCATE which stated numbers fill which slots; every value it uses comes from the dialogue or the candidate answer. It abstains when any value is not yet stated. This is a structure/parsing oracle and must be reported as such.",
        "claude_policy": {"mechanism": "two background subagents with fresh contexts (no access to this session's conversation); each received one input file with opaque case ids, prefix, question and candidate answer; each conversation appears once per batch (complementary conditions in the two batches)",
                          "blinding_status": "ISOLATED_SUBAGENT_RESTRICTED_INPUTS_NOT_SANDBOXED",
                          "limits": ["subagents had filesystem tools; they were instructed not to read other files but this was not technically enforced",
                                     "the subagents are the same model family that wrote the injected answers",
                                     "batch 1 initially stopped at a usage limit and was resumed from its saved state"],
                          "batches_completed": sorted({r["batch"] for r in recs}), "n_decisions": len(recs)},
        "oracle_policy": "ORACLE_CONSEQUENCE uses consequence labels: theoretical upper bound, not deployable"})

    # ---- figures
    fig, ax = plt.subplots(figsize=(9, 2.2))
    steps = ["287 authorised\nconversations", "269 eligible\n(selection rules)", "100 selected\n(seed 2027)", "100 injections\n(Python values,\nClaude text)",
             "verified +\nfrozen (SHA-256)", "v1.2 evaluator\nconsequence labels", "policies B0-B3,\nClaude, oracle"]
    for i, s in enumerate(steps):
        ax.add_patch(plt.Rectangle((i * 1.4, 0), 1.2, 1, fill=False, lw=1.2))
        ax.text(i * 1.4 + 0.6, 0.5, s, ha="center", va="center", fontsize=7.5)
        if i:
            ax.annotate("", xy=(i * 1.4, 0.5), xytext=(i * 1.4 - 0.2, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.1, len(steps) * 1.4)
    ax.set_ylim(-0.1, 1.1)
    ax.axis("off")
    ax.set_title("Controlled injection pipeline (Step 5C Task 1)")
    save(fig, "fig1_pipeline")

    cats = collections.Counter(r["category"] for r in L)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh([c.replace("_", " ").title() for c in ORDER], [cats[c] for c in ORDER], color="#4C78A8")
    ax.set_xlabel("injected answers")
    ax.set_title("Injection categories (n = 100)")
    for i, c in enumerate(ORDER):
        ax.text(cats[c] + 0.3, i, str(cats[c]), va="center", fontsize=8)
    save(fig, "fig2_categories")

    dist = collections.Counter(r["consequence_class"] for r in L)
    present = [c for c in CLS_ORDER if dist[c]]
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = {"HARMLESS": "#59A14F", "TIE_DEPENDENT": "#BAB0AC", "CONSEQUENTIAL_SUBOPTIMAL": "#F28E2B", "CONSEQUENTIAL_MIXED": "#E15759",
              "CONSEQUENTIAL_INFEASIBLE": "#E15759", "NO_DECISION_INFEASIBLE": "#76B7B2", "NO_DECISION_UNBOUNDED": "#76B7B2", "UNDETERMINED": "#999"}
    ax.bar(range(len(present)), [dist[c] for c in present], color=[colors[c] for c in present])
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([c.replace("CONSEQUENTIAL_", "CONS_").replace("NO_DECISION_", "NO_DEC_").replace("_", "\n", 1) for c in present], fontsize=7)
    ax.set_ylabel("injected answers")
    ax.set_title("Protocol v1.2 consequence classes (n = 100)")
    for i, c in enumerate(present):
        ax.text(i, dist[c] + 0.5, str(dist[c]), ha="center", fontsize=8)
    save(fig, "fig3_consequence_classes")

    fams = ["SMALL", "MODERATE", "LARGE"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bottom = [0] * 3
    for cls, col in (("HARMLESS", "#59A14F"), ("TIE_DEPENDENT", "#BAB0AC"), ("CONSEQUENTIAL_SUBOPTIMAL", "#F28E2B"),
                     ("CONSEQUENTIAL_INFEASIBLE", "#E15759"), ("NO_DECISION_INFEASIBLE", "#76B7B2"), ("NO_DECISION_UNBOUNDED", "#76B7B2")):
        vals = [sum(1 for r in L if r["nominal_family"] == f and r["consequence_class"] == cls) for f in fams]
        if any(vals):
            ax.bar(fams, vals, bottom=bottom, color=col, label=cls.replace("CONSEQUENTIAL_", "CONS_"))
            bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("numeric injections")
    ax.set_title("Perturbation magnitude vs consequence (numeric, n = 90)")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "fig4_magnitude_vs_consequence")

    pols = [p for p in ("B1_ALWAYS", "B2_RULES", "B3F_CONSEQ_IL_FALLBACK_B2", "B3_CONSEQ_IL", "CLAUDE_SUBAGENT", "ORACLE_CONSEQUENCE") if p in comp["targets"]["B"]]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for p in pols:
        m = comp["targets"]["B"][p]
        if m["recall"] is not None and m["precision"] is not None:
            ax.scatter(m["recall"], m["precision"], s=40)
            ax.annotate(p.replace("_", " "), (m["recall"], m["precision"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("recall (consequential injected answers, target B)")
    ax.set_ylabel("precision (incl. clean controls)")
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title("Policy precision / recall (target B, tau = 0)")
    save(fig, "fig5_policy_precision_recall")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for p in pols + ["B0_NEVER"]:
        m = comp["targets"]["B"][p]
        n_dec = m["n_injected_decided"] + m["n_clean_decided"]
        if not n_dec:
            continue
        crate = (m["TP"] + m["FP"]) / max(1, m["TP"] + m["FP"] + m["FN"] + m["TN"])
        ax.scatter(crate, m["FN"], s=40)
        ax.annotate(p.replace("_", " "), (crate, m["FN"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("clarification rate over decided conditions (injected + clean)")
    ax.set_ylabel("missed required clarifications (target B)")
    ax.set_title("Clarification overhead vs missed consequential errors")
    save(fig, "fig6_rate_vs_missed")
    print(json.dumps({k: an[k] for k in ("consequential_by_category", "consequential_by_family", "consequential_by_integrality",
                                         "reference_value_stated_earlier", "clarification_on_injected_by_earlier_statement")}, indent=0)[:4000])


if __name__ == "__main__":
    main()
