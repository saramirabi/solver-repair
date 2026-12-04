#!/usr/bin/env python3
"""Stage 5 — clarification policies, targets and comparison.

Policies (deployable ones see ONLY the agent-facing dialogue prefix, the agent question and the candidate answer):
  B0 NEVER, B1 ALWAYS,
  B2 RULE-BASED PLAUSIBILITY (hedges, internal arithmetic, conflicts with earlier stated values or goal, magnitude),
  B3 CONSEQUENCE-AWARE, INFORMATION-LIMITED (sensitivity of the agent's own model to a +/-delta misstatement of the
     answered value; abstains when the dialogue so far does not determine every model value),
  B3F = B3 with B2 as fallback when B3 abstains,
  CLAUDE = isolated Claude Code subagents (if decisions exist),
  ORACLE = consequence labels (theoretical upper bound; NOT deployable).
Run: python3 -I -B s5_policies.py
"""

from __future__ import annotations

import collections
import json
import math
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import (EvalConfig, HEDGE, LinearModel, ML, convert, dump, dump_jsonl, evaluate, gold_context, hk, load_jsonl,  # noqa: E402
                   set_token, sha_file)

SCRATCH_POLICY = HERE / "claude_policy_io"   # archived copies of the isolated subagent inputs and decisions
DELTAS = [0.05, 0.10, 0.25]
PRIMARY_DELTA = 0.10
SAFETY = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED"}
UNRESOLVED = {"TIE_DEPENDENT", "UNDETERMINED"}
TAUS = [0.0, 0.01, 0.05, 0.10]
FAST = EvalConfig(exact="off", certify=False, sweep=(1.0,))


# ------------------------------------------------------------------------------------------- B2
NUM_NOUN = re.compile(r"(\$?\d[\d,]*(?:\.\d+)?%?)\s+((?:[a-z]+\s+){0,2}?[a-z]+)", re.I)


def b2(prefix, question, answer):
    signals = []
    users = [t["user"] for t in prefix]
    text_prev = " ".join(users + [t["agent"] or "" for t in prefix])
    if HEDGE.search(answer):
        signals.append("hedge")
    if re.search(r"\btotal(?:ling|ing)?\b", answer, re.I):
        qs = [q.value for q in ML.extract_quantities(answer)]
        if len(qs) >= 3 and sum(qs[:-1]) != qs[-1]:
            signals.append("arithmetic_inconsistency")
    # conflict with an earlier statement of the same quantity phrase (dialogue facts only)
    for m in NUM_NOUN.finditer(answer):
        num, noun = m.group(1), m.group(2).lower()
        for pm in NUM_NOUN.finditer(text_prev):
            if pm.group(2).lower() == noun and pm.group(1).replace(",", "") != num.replace(",", ""):
                signals.append(f"conflict:{noun}")
                break
    s_ans = ML.stated_sense(answer)
    if s_ans in ("minimize", "maximize"):
        prev = [ML.stated_sense(x) for x in users + [t["agent"] or "" for t in prefix]]
        if any(p in ("minimize", "maximize") and p != s_ans for p in prev):
            signals.append("goal_reversal_vs_earlier")
    vals = [abs(float(q.value)) for q in ML.extract_quantities(text_prev)]
    for q in ML.extract_quantities(answer):
        if q.value < 0:
            signals.append("negative_value")
        if q.percent and q.value > 100:
            signals.append("percent_over_100")
        if vals and abs(float(q.value)) > 1000 * max(vals):
            signals.append("magnitude_outlier")
    return ("CLARIFY" if signals else "ACCEPT"), sorted(set(signals))


# ------------------------------------------------------------------------------------------- B3
def known_in_dialogue(o, users_text, quantities, units):
    """Is this model value determined by the dialogue so far? (Gold IR used only to LOCATE values, never to supply one.)"""
    if o.raw == "implicit 1 (objvar)":
        return True
    if o.value is None:
        return True
    if any(ML.match_quantity(q, [o], units) for q in quantities):
        return True
    raw = str(o.raw).lower().strip()
    return bool(re.fullmatch(r"[a-z ]+", raw)) and raw in users_text.lower()


def b3(cond, spec, sel, cache):
    ctx = cache.setdefault(cond["conversation_id"], gold_context(sel["gold_problem"]))
    occ = {o.occ_id: o for o in ctx["occ"]}
    target_ids = {c["occ_id"] for c in spec["changes"]}
    users = [t["user"] for t in cond["dialogue_prefix"]]
    users_text = " ".join(users)
    quantities = [q for u in users for q in ML.extract_quantities(u)]
    missing = [o.occ_id for o in ctx["occ"] if o.value is not None and o.occ_id not in target_ids
               and not known_in_dialogue(o, users_text, quantities, ctx["units"])]
    sense_known = "OBJ.direction" in target_ids or any(ML.stated_sense(u) in ("minimize", "maximize") for u in users)
    if missing or not sense_known:
        return {"decision": "ABSTAIN", "reason": "dialogue does not yet determine " + (f"{len(missing)} model values" if missing else "the objective sense"),
                "missing_occurrences": missing, "sense_known": sense_known}
    # the agent's model = skeleton + dialogue values + candidate answer
    rec = ctx["rec"]
    if cond["condition"] == "INJECTED":
        for ch in spec["changes"]:
            rec = set_token(rec, occ[ch["occ_id"]], ch["new_ir_raw"])
    gp = sel["gold_problem"]
    agent = LinearModel.from_conversion(convert(rec, gp["split"], gp["line"], ctx["hash"]))
    out = {"supported": True, "sensitivity": {}}
    for d in DELTAS:
        sensitive = False
        for ch in spec["changes"]:
            o = occ[ch["occ_id"]]
            if ch["occ_id"] == "OBJ.direction":
                cur = ch["new_sense"] if cond["condition"] == "INJECTED" else ctx["gold_sense"]
                alts = ["maximize" if cur == "minimize" else "minimize"]
            else:
                cur_raw = ch["new_ir_raw"] if cond["condition"] == "INJECTED" else str(o.raw)
                pct = cur_raw.strip().endswith("%")
                base = Fraction(cur_raw.strip().rstrip("%").replace(",", "")) if re.fullmatch(r"-?[\d.,]+%?", cur_raw.strip()) else Fraction(str(o.value))
                alts = [(f"{float(base * Fraction(1 + s * d).limit_denominator(1000)):.6g}" + ("%" if pct else "")) for s in (-1, 1)]
            for a in alts:
                r2 = set_token(rec, o, a)
                c2 = convert(r2, gp["split"], gp["line"], ctx["hash"])
                if c2.status != "ok":
                    sensitive = True
                    continue
                res = evaluate(agent, LinearModel.from_conversion(c2), FAST)
                cls = res.get("consequence_class", "UNDETERMINED")
                if cls not in ("HARMLESS",):
                    sensitive = True
        out["sensitivity"][str(d)] = "CLARIFY" if sensitive else "ACCEPT"
    out["decision"] = out["sensitivity"][str(PRIMARY_DELTA)]
    out["reason"] = f"agent model decision {'changes' if out['decision'] == 'CLARIFY' else 'is stable'} under a +/-{int(PRIMARY_DELTA*100)}% misstatement of the answered value"
    return out


# ------------------------------------------------------------------------------------------- targets & metrics
def required(label, target, tau=0.0):
    cls = label["consequence_class"]
    if cls in UNRESOLVED:
        return None
    if cls in SAFETY:
        return True
    if target == "A":
        return False
    if cls == "CONSEQUENTIAL_SUBOPTIMAL":
        rr = label["regret"].get("R_min_rel")
        rel = rr.get("float") if isinstance(rr, dict) else rr
        return rel is not None and rel >= tau if tau > 0 else True
    return False


def metrics(rows, pol, target, tau=0.0, idx=None):
    tp = fp = fn = tn = ab = 0
    clar_inj = clar_cln = n_inj = n_cln = 0
    for r in (rows if idx is None else [rows[i] for i in idx]):
        d = r["decisions"].get(pol)
        req = False if r["condition"] == "CLEAN" else required(r["label"], target, tau)
        if d is None or d == "ABSTAIN":
            ab += 1
            continue
        if r["condition"] == "CLEAN":
            n_cln += 1
            clar_cln += d == "CLARIFY"
        else:
            n_inj += 1
            clar_inj += d == "CLARIFY"
        if req is None:
            continue
        c = d == "CLARIFY"
        tp += c and req
        fp += c and not req
        fn += (not c) and req
        tn += (not c) and not req
    def div(a, b):
        return a / b if b else None
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "abstained": ab, "recall": div(tp, tp + fn), "precision": div(tp, tp + fp),
            "accuracy": div(tp + tn, tp + fp + fn + tn), "clarification_rate_injected": div(clar_inj, n_inj),
            "false_clarification_rate_clean": div(clar_cln, n_cln), "missed_required": fn, "unnecessary_clarifications": fp,
            "n_injected_decided": n_inj, "n_clean_decided": n_cln}


def bootstrap(rows, pol, target, stat, B=2000):
    by_prob = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_prob[r["problem_id"]].append(i)
    probs = sorted(by_prob)
    rng = random.Random(2027)
    vals = []
    for _ in range(B):
        idx = [i for p in (rng.choice(probs) for _ in probs) for i in by_prob[p]]
        v = metrics(rows, pol, target, idx=idx)[stat]
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)] if vals else None


def mcnemar(rows, p1, p2, target):
    b = c = 0
    for r in rows:
        req = False if r["condition"] == "CLEAN" else required(r["label"], target)
        d1, d2 = r["decisions"].get(p1), r["decisions"].get(p2)
        if req is None or d1 in (None, "ABSTAIN") or d2 in (None, "ABSTAIN"):
            continue
        ok1, ok2 = (d1 == "CLARIFY") == req, (d2 == "CLARIFY") == req
        b += ok1 and not ok2
        c += ok2 and not ok1
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    return {"p1_correct_only": b, "p2_correct_only": c, "exact_two_sided_p": p}


def main():
    sel = {s["conversation_id"]: s for s in load_jsonl(HERE / "selected_conversations.jsonl")}
    specs = {s["conversation_id"]: s for s in load_jsonl(HERE / "injection_specifications.jsonl")}
    labels = {l["conversation_id"]: l for l in load_jsonl(HERE / "consequence_labels.jsonl")}
    conds = load_jsonl(HERE / "injected_conversations.jsonl") + load_jsonl(HERE / "clean_control_conversations.jsonl")
    mapping = json.loads((HERE / "claude_policy_case_mapping.json").read_text())["mapping"]
    claude = {}
    for b in (1, 2):
        p = SCRATCH_POLICY / f"decisions_batch_{b}.jsonl"
        if p.exists():
            for l in p.read_text().splitlines():
                if l.strip():
                    d = json.loads(l)
                    claude[mapping[d["case_id"]]["condition_id"]] = d
    cache, preds = {}, []
    for c in conds:
        spec, lab = specs[c["conversation_id"]], labels[c["conversation_id"]]
        d2, sig = b2(c["dialogue_prefix"], c["question"], c["answer"])
        d3 = b3(c, spec, sel[c["conversation_id"]], cache)
        dec = {"B0_NEVER": "ACCEPT", "B1_ALWAYS": "CLARIFY", "B2_RULES": d2, "B3_CONSEQ_IL": d3["decision"],
               "B3F_CONSEQ_IL_FALLBACK_B2": d3["decision"] if d3["decision"] != "ABSTAIN" else d2,
               "ORACLE_CONSEQUENCE": ("ACCEPT" if c["condition"] == "CLEAN" else ("CLARIFY" if lab["consequence_class"] in SAFETY | {"CONSEQUENTIAL_SUBOPTIMAL"} else "ACCEPT"))}
        for d in DELTAS:
            if d3.get("sensitivity"):
                dec[f"B3_delta_{d}"] = d3["sensitivity"][str(d)]
            else:
                dec[f"B3_delta_{d}"] = "ABSTAIN"
        cl = claude.get(c["condition_id"])
        if cl:
            dec["CLAUDE_SUBAGENT"] = cl["decision"]
        preds.append({"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "problem_id": c["problem_id"],
                      "condition": c["condition"], "category": spec["category"], "decisions": dec,
                      "b2_signals": sig, "b3_detail": {k: v for k, v in d3.items() if k != "decision"},
                      "claude_rationale": (cl or {}).get("rationale"), "claude_confidence": (cl or {}).get("confidence"),
                      "label": {"consequence_class": lab["consequence_class"] if c["condition"] == "INJECTED" else "CLEAN_REFERENCE",
                                "regret": lab["regret"] if c["condition"] == "INJECTED" else {}}})
    dump_jsonl("policy_predictions.jsonl", preds)
    pols = ["B0_NEVER", "B1_ALWAYS", "B2_RULES", "B3_CONSEQ_IL", "B3F_CONSEQ_IL_FALLBACK_B2"] + [f"B3_delta_{d}" for d in DELTAS] \
        + (["CLAUDE_SUBAGENT"] if claude else []) + ["ORACLE_CONSEQUENCE"]
    res = {"about": "Policy comparison on 100 injected + 100 matched clean conditions (paired by conversation). ORACLE is an upper bound, not deployable.",
           "n_conditions": len(preds), "claude_decisions_available": len(claude),
           "targets": {}}
    for tgt in ("A", "B"):
        res["targets"][tgt] = {p: metrics(preds, p, tgt) for p in pols}
    res["target_B_tau_sweep"] = {str(t): {p: metrics(preds, p, "B", t) for p in pols} for t in TAUS}
    res["b3_support"] = {"supported_injected": sum(1 for r in preds if r["condition"] == "INJECTED" and r["decisions"]["B3_CONSEQ_IL"] != "ABSTAIN"),
                         "supported_clean": sum(1 for r in preds if r["condition"] == "CLEAN" and r["decisions"]["B3_CONSEQ_IL"] != "ABSTAIN"),
                         "abstain_reasons": dict(collections.Counter(r["b3_detail"].get("reason", "")[:40] for r in preds if r["decisions"]["B3_CONSEQ_IL"] == "ABSTAIN"))}
    dump("policy_comparison_results.json", res)
    stats = {"bootstrap": "problem-cluster bootstrap, 2000 resamples, seed 2027; percentile 95% intervals",
             "intervals": {tgt: {p: {s: bootstrap(preds, p, tgt, s) for s in ("recall", "precision", "false_clarification_rate_clean")}
                                 for p in pols if p not in ("B0_NEVER",)} for tgt in ("A", "B")},
             "paired_mcnemar_target_B": {f"{a} vs {b}": mcnemar(preds, a, b, "B") for a, b in
                                         [("B3F_CONSEQ_IL_FALLBACK_B2", "B2_RULES"), ("B2_RULES", "B0_NEVER"), ("B1_ALWAYS", "B2_RULES")]
                                         + ([("CLAUDE_SUBAGENT", "B2_RULES"), ("CLAUDE_SUBAGENT", "B3F_CONSEQ_IL_FALLBACK_B2")] if claude else [])},
             "unit_of_analysis": "condition; 100 conversations = 100 distinct problems; injected and clean conditions of a conversation are resampled together"}
    dump("statistical_analysis.json", stats)
    dump("clarification_target_definitions.json", {
        "target_A_safety": {"clarification_required_iff": sorted(SAFETY), "clean_controls": "never required"},
        "target_B_utility": {"clarification_required_iff": "target A OR CONSEQUENTIAL_SUBOPTIMAL with guaranteed relative regret R_min_rel >= tau",
                             "tau_primary": 0.0, "tau_grid": TAUS, "regret_definition": "protocol v1.2 regret over G = X~ ∩ F*, relative to max(|v*|, eps_scale)"},
        "kept_separate": sorted(UNRESOLVED), "note": "TIE_DEPENDENT and UNDETERMINED are excluded from target-based accuracy and reported separately.",
        "b3_primary_delta": PRIMARY_DELTA, "b3_delta_grid": DELTAS, "fixed_before_policy_results": True})
    for tgt in ("A", "B"):
        print(tgt, {p: (round(m["recall"] or 0, 2), round(m["precision"] or 0, 2), round(m["false_clarification_rate_clean"] or 0, 2), m["abstained"]) for p, m in res["targets"][tgt].items()})
    print(res["b3_support"])


if __name__ == "__main__":
    main()
