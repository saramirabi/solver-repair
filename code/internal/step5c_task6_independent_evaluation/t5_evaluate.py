#!/usr/bin/env python3
"""Sections 8-16 — read-only join of FROZEN labels with FROZEN predictions, pre-registered primary + Holm family (frozen
Task 5 evaluator functions), full secondary metrics, paired analysis, statistics, v1/v2 analysis, failure taxonomy,
identifiability and sensitivity. Refuses unless the label freeze (and all earlier freezes) are intact and the label
freeze precedes this run. Run: python3 -I -B t5_evaluate.py
"""

import collections
import copy
import csv
import datetime
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
I = HERE.parent
T5 = I / "step5c_task5_methodological_refinement"
E = I / "step5c_eval300_PENDING_APPROVAL"
sys.path.insert(0, str(T5))
import evaluator as EV  # noqa: E402  (frozen Task 5 evaluator; functions used unchanged)

POLS = ["B0", "B1", "B2", "CLAUDE", "B4-S1", "B4-S1+B2", "B5-H", "B6-E", "B6-EC", "B6-H", "B6-E-v2", "B6-EC-v2", "B6-H-v2"]
SEED, BPRIM, BSEC = 2027, 10000, 2000
R_C, C_C = 0.75, 0.05
COSTS = json.loads((T5 / "cost_and_recovery_assumptions.json").read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wcsv(name, rows):
    if not rows:
        return
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ integrity + join
def integrity():
    lf = json.loads((HERE / "consequence_label_freeze_manifest.json").read_text())
    bad = [f for f, h in lf["files"].items() if sha(HERE / f) != h]
    for man in ("predictions_freeze_manifest_300.json", "upstream_freeze_manifest_300.json", "injection_dataset_freeze_manifest_300.json"):
        bad += [f for f, h in json.loads((E / man).read_text())["files"].items() if sha(E / f) != h]
    pf = datetime.datetime.fromisoformat(json.loads((E / "predictions_freeze_manifest_300.json").read_text())["frozen_at_utc"])
    lt = datetime.datetime.fromisoformat(lf["frozen_at_utc"])
    if bad or not pf < lt:
        raise SystemExit(f"integrity failure: {bad[:5]} pred<label={pf < lt}")
    return {"label_freeze_utc": lf["frozen_at_utc"], "predictions_freeze_utc": pf.isoformat(), "all_freezes_intact": True}


def join():
    cfg = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())
    c2 = copy.deepcopy(cfg)
    c2["datasets"]["eval300"]["labels"] = str(HERE / "consequence_labels_300.jsonl")      # absolute path: Task 6 frozen labels (read-only)
    rows = EV.build(str(E / "harness_run"), c2, "eval300")
    preds = jl(E / "harness_run/predictions.jsonl")
    keys = json.loads((E / "harness_run/private_condition_keys.json").read_text())["keys"]
    labels = {l["conversation_id"]: l for l in jl(HERE / "consequence_labels_300.jsonl")}
    rt = collections.defaultdict(dict)
    for p in preds:
        rt[p["key"]][p["policy_id"]] = p.get("runtime_s") or 0.0
    for r in rows:
        r["label"] = labels[r["conversation_id"]]["label"] if r["condition"] == "INJECTED" else "CLEAN"
        r["class"] = labels[r["conversation_id"]]["consequence_class"] if r["condition"] == "INJECTED" else "CLEAN"
        r["runtime"] = rt[r["key"]]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["problem_id"]][r["condition"]] = r
    audit = {"predictions": len(preds), "conditions": len(rows), "every_prediction_maps_to_one_condition": all(p["key"] in keys for p in preds),
             "every_condition_one_problem": len({r["key"] for r in rows}) == len(rows) == 600,
             "every_injected_has_clean_control": all(set(v) == {"INJECTED", "CLEAN"} for v in by.values()) and len(by) == 300,
             "no_duplicate_conditions": len({r["condition_id"] for r in rows}) == 600,
             "labels_missing": sum(r["conversation_id"] not in labels for r in rows), "policies_per_condition_13": all(len(r["pred"]) == 13 for r in rows),
             "join_is_read_only": True, "policy_facing_outputs_contain_labels": False}
    return rows, audit


# ------------------------------------------------------------------ metrics
def metrics(R, pol, r_rec=R_C, c=C_C, info_ratio=1.0):
    cnt = collections.Counter()
    loss = n_loss = 0.0
    regrets = []
    for x in R:
        a = EV.act(x, pol)
        cnt[a] += 1
        q = a == "CLARIFY_ANSWER"
        tgt = x["target"]
        if x["condition"] == "CLEAN":
            cnt["clean"] += 1
            cnt["clean_q"] += q
            cnt["clean_dec"] += a in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER")
            cnt["clean_q_dec"] += q
        if tgt == "REQUIRED":
            cnt["req"] += 1
            cnt["tp"] += q
            cnt["accepted_req"] += a == "ACCEPT_PROVISIONAL"
            cnt["req_dec"] += a in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER")
            if not q and x["loss"] is not None and x["loss"] < 1:
                regrets.append(x["loss"])
        elif tgt == "NOT_REQUIRED":
            cnt["notreq"] += 1
            cnt["fp"] += q
            if x["condition"] == "INJECTED":
                cnt["harmless"] += 1
                cnt["harmless_q"] += q
        else:
            cnt["unresolved"] += 1
        if x["loss"] is not None:
            n_loss += 1
            L = x["loss"]
            if a in ("CLARIFY_ANSWER", "DEFER", "ABSTAIN"):
                loss += (1 - r_rec) * L + c
            elif a == "ASK_MISSING_INFORMATION":
                loss += L + c * info_ratio
            else:
                loss += L
    d = lambda a, b: a / b if b else None  # noqa: E731
    rec, spec = d(cnt["tp"], cnt["req"]), (1 - d(cnt["fp"], cnt["notreq"])) if cnt["notreq"] else None
    prec = d(cnt["tp"], cnt["tp"] + cnt["fp"])
    N = len(R)
    return {"n_conditions": N, "n_required": cnt["req"], "n_not_required": cnt["notreq"], "n_clean": cnt["clean"], "n_harmless_injected": cnt["harmless"],
            "n_unresolved_excluded": cnt["unresolved"],
            "TP_clarified_required": cnt["tp"], "FN_missed_required": cnt["req"] - cnt["tp"], "accepted_consequential": cnt["accepted_req"],
            "FP_clarified_not_required": cnt["fp"], "clean_clarified": cnt["clean_q"], "harmless_clarified": cnt["harmless_q"],
            "recall": rec, "precision": prec, "clean_fcr": d(cnt["clean_q"], cnt["clean"]), "harmless_clarification_rate": d(cnt["harmless_q"], cnt["harmless"]),
            "specificity": spec, "balanced_accuracy": (rec + spec) / 2 if rec is not None and spec is not None else None,
            "f1": (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec == 0 or rec == 0 else None),
            "clarification_questions": cnt["CLARIFY_ANSWER"], "information_questions": cnt["ASK_MISSING_INFORMATION"],
            "deferral_rate": d(cnt["DEFER"], N), "abstention_rate": d(cnt["ABSTAIN"], N),
            "immediate_decision_coverage": d(cnt["ACCEPT_PROVISIONAL"] + cnt["CLARIFY_ANSWER"], N),
            "recovered_required_under_recovery_model": round(cnt["tp"] * r_rec, 2),
            "expected_question_cost_per_condition": round(c * (cnt["CLARIFY_ANSWER"] + cnt["DEFER"] + cnt["ABSTAIN"] + info_ratio * cnt["ASK_MISSING_INFORMATION"]) / N, 4),
            "conditional_regret_missed_suboptimal": round(sum(regrets) / len(regrets), 4) if regrets else None,
            "MODEL_BASED_EXPECTED_UTILITY_loss": round(loss / n_loss, 4) if n_loss else None,
            "selection_dependent_recall_among_decided": d(cnt["tp"], cnt["req_dec"]), "selection_dependent_clean_fcr_among_decided": d(cnt["clean_q_dec"], cnt["clean_dec"]),
            "runtime_s_total": round(sum(x["runtime"].get(pol, 0) for x in R), 2),
            "actions": {k: cnt[k] for k in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN")}}


def boot(R, fn, B=BSEC, seed=SEED):
    byp = collections.defaultdict(list)
    for r in R:
        byp[r["problem_id"]].append(r)
    keys = sorted(byp)
    rng = random.Random(seed)
    v = sorted(x for x in (fn([y for k in (rng.choice(keys) for _ in keys) for y in byp[k]]) for _ in range(B)) if x is not None)
    return [round(v[int(.025 * len(v))], 4), round(v[int(.975 * len(v)) - 1], 4)] if v else None


def mcnemar_exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def paired_tests(R, a, b):
    """Binary paired outcomes: exact McNemar on required conditions (clarified?) and on clean conditions (clarified?);
    continuous model-based loss: paired problem-cluster bootstrap CI + sign-flip randomisation test of the mean per-problem difference."""
    req = [x for x in R if x["target"] == "REQUIRED"]
    clean = [x for x in R if x["condition"] == "CLEAN"]
    b1 = sum(EV.act(x, a) == "CLARIFY_ANSWER" and EV.act(x, b) != "CLARIFY_ANSWER" for x in req)
    c1 = sum(EV.act(x, b) == "CLARIFY_ANSWER" and EV.act(x, a) != "CLARIFY_ANSWER" for x in req)
    b2 = sum(EV.act(x, a) == "CLARIFY_ANSWER" and EV.act(x, b) != "CLARIFY_ANSWER" for x in clean)
    c2 = sum(EV.act(x, b) == "CLARIFY_ANSWER" and EV.act(x, a) != "CLARIFY_ANSWER" for x in clean)

    def lossp(x, pol):
        if x["loss"] is None:
            return 0.0
        act, L = EV.act(x, pol), x["loss"]
        return (1 - R_C) * L + C_C if act in ("CLARIFY_ANSWER", "DEFER", "ABSTAIN") else (L + C_C if act == "ASK_MISSING_INFORMATION" else L)
    per = collections.defaultdict(float)
    for x in R:
        per[x["problem_id"]] += lossp(x, a) - lossp(x, b)
    d = list(per.values())
    m = sum(d) / len(d)
    rng = random.Random(SEED)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(BSEC))
    perm = sum(abs(sum(v * (1 if rng.random() < 0.5 else -1) for v in d) / len(d)) >= abs(m) - 1e-15 for _ in range(BSEC))
    return {"recall_mcnemar": {"a_only": b1, "b_only": c1, "n_required": len(req), "exact_p": round(mcnemar_exact(b1, c1), 5)},
            "clean_fcr_mcnemar": {"a_only": b2, "b_only": c2, "n_clean": len(clean), "exact_p": round(mcnemar_exact(b2, c2), 5)},
            "utility_loss_difference_per_problem": {"mean_a_minus_b": round(m, 4), "ci95_bootstrap": [round(bs[int(.025 * BSEC)], 4), round(bs[int(.975 * BSEC) - 1], 4)],
                                                    "randomisation_p": round((perm + 1) / (BSEC + 1), 5), "n_problems": len(d),
                                                    "label": "MODEL_BASED_EXPECTED_UTILITY (r=0.75, c=0.05); negative = a has lower loss"}}


def disc_compare(R, a, b, B=BSEC):
    sa, sb = EV.discrimination_scores(R, a), EV.discrimination_scores(R, b)
    return EV.boot_diff(sa, sb, B, SEED) | EV.sign_test(sa, sb)


def paired_transitions(R, pol):
    by = collections.defaultdict(dict)
    for r in R:
        by[r["problem_id"]][r["condition"]] = r
    c = collections.Counter()
    for v in by.values():
        ai, ac = EV.act(v["INJECTED"], pol), EV.act(v["CLEAN"], pol)
        qi, qc = ai == "CLARIFY_ANSWER", ac == "CLARIFY_ANSWER"
        c["same_action"] += ai == ac
        c["clarifies_injected_only"] += qi and not qc
        c["clarifies_clean_only"] += qc and not qi
        c["clarifies_both"] += qi and qc
        c["clarifies_neither"] += not qi and not qc
        c["accept_clean_to_clarify_injected"] += ac == "ACCEPT_PROVISIONAL" and qi
        c["clarify_clean_to_accept_injected"] += qc and ai == "ACCEPT_PROVISIONAL"
        c["defer_or_abstain_transition"] += (ai in ("DEFER", "ABSTAIN")) != (ac in ("DEFER", "ABSTAIN"))
        if v["INJECTED"]["target"] == "REQUIRED":
            c["required_pairs"] += 1
            c["required_clarifies_injected_only"] += qi and not qc
    n = len(by)
    return {"n_pairs": n, **dict(c), "same_action_rate": round(c["same_action"] / n, 4), "net_discrimination_all_pairs": round((c["clarifies_injected_only"] - c["clarifies_clean_only"]) / n, 4)}


# ------------------------------------------------------------------ evidence (agent-side recomputation; no labels used inside)
def evidence_levels():
    sys.path.insert(0, str(I / "step5c_task4_evidence_consequence_clarification"))
    import b6v2_policies as V2
    import evidence_extractor as EX
    import semantic_mapper as SM
    cfg = yaml.safe_load((T5 / "evaluation_config.yaml").read_text())["datasets"]["eval300"]
    r1 = {p["conversation_id"]: p["model"] for p in jl(E / cfg["artifacts"]["r1_models"])}
    idmap = json.loads((E / cfg["artifacts"]["semantic_id_map"]).read_text())["mapping"]
    sem = {idmap[r["case_id"]]: r for f in cfg["artifacts"]["semantic_records"] for r in json.loads((E / f).read_text())["cases"]}
    out = {}
    for f in cfg["condition_files"]:
        for c in jl(E / f):
            m_ext, mp = SM.map_answer(r1.get(c["conversation_id"]), c["dialogue_prefix"], c["question"], c["answer"], sem.get(c["condition_id"]))
            v1 = EX.extract(c["dialogue_prefix"], c["question"], c["answer"], r1.get(c["conversation_id"]), mp, m_ext)
            v2 = V2.EV2.extract_v2(c["dialogue_prefix"], c["question"], c["answer"], r1.get(c["conversation_id"]), mp, m_ext)
            out[c["condition_id"]] = {"v1_level": v1["incorrectness_evidence"], "v1_subtypes": sorted({i["subtype"] for i in v1["items"] if i["indicates"] == "POSSIBLE_INCORRECTNESS"}),
                                      "v2_level": v2["level"], "v2_contradictions": sorted({i["subtype"] for i in v2["items"] if i["class"] == "DIRECT_CONTRADICTION"}),
                                      "mapping_status": mp["mapping_status"], "mapping_stage": mp["mapping_stage"]}
    return out


def main():
    integ = integrity()
    rows, join_audit = join()
    (HERE / "evaluation_join_audit.json").write_text(json.dumps(join_audit | integ, indent=1) + "\n")
    S = [r for r in rows if r["category"] != "MULTI_PARAMETER"]
    M = [r for r in rows if r["category"] == "MULTI_PARAMETER"]
    # ---- pre-registered primary + Holm family (frozen evaluator functions)
    sa, sb = EV.discrimination_scores(S, "B6-E-v2"), EV.discrimination_scores(S, "B2")
    primary = EV.boot_diff(sa, sb, BPRIM, SEED) | EV.sign_test(sa, sb)
    primary["decision"] = "SUPPORTED" if primary["ci95"][0] > 0 else ("REFUTED" if primary["ci95"][1] < 0 else "NOT_SUPPORTED (CI contains 0)")
    holm_pairs = [("B6-EC-v2", "B6-E-v2"), ("B6-H-v2", "B2"), ("B6-E", "B2"), ("B6-EC", "B2"), ("B6-H", "B2"), ("B5-H", "B2"), ("B4-S1+B2", "B2"),
                  ("CLAUDE", "B6-E-v2"), ("B1", "B6-E-v2"), ("B0", "B6-E-v2")]
    holm = {f"{a} vs {b}": disc_compare(S, a, b, BPRIM) for a, b in holm_pairs}
    adj = EV.holm({k: v["exact_two_sided_p"] for k, v in holm.items()})
    for k in holm:
        holm[k]["holm_adjusted_p"] = adj[k]
    superseded = EV.boot_diff(EV.problem_scores(S, "B6-E-v2"), EV.problem_scores(S, "B2"), BSEC, SEED)
    # ---- secondary metrics
    pm = {p: metrics(S, p) for p in POLS}
    pm_all = {p: metrics(rows, p) for p in POLS}
    ci = {p: {k: boot(S, (lambda s, p=p, k=k: metrics(s, p)[k])) for k in ("recall", "precision", "clean_fcr", "harmless_clarification_rate", "balanced_accuracy",
                                                                              "MODEL_BASED_EXPECTED_UTILITY_loss")}
          | {"net_discrimination": boot(S, lambda s, p=p: (lambda d: sum(d.values()) / len(d) if d else None)(EV.discrimination_scores(s, p)))} for p in POLS}
    disc = {p: (lambda d: round(sum(d.values()) / len(d), 4))(EV.discrimination_scores(S, p)) for p in POLS}
    (HERE / "policy_metrics_300.json").write_text(json.dumps({"scope": "strict v1.2 (235 problems / 470 conditions); ties/unresolved excluded from decision metrics (counted)",
                                                              "denominators": {"recall": "TP / required injected", "precision": "TP / all CLARIFY_ANSWER on non-tie conditions",
                                                                               "clean_fcr": "clarified clean / clean", "specificity": "1 - clarified / not-required (clean + harmless injected)",
                                                                               "coverage": "(ACCEPT + CLARIFY) / all conditions", "utility": "MODEL_BASED_EXPECTED_UTILITY r=0.75 c=0.05"},
                                                              "strict_v12": pm, "bootstrap_ci95": ci, "mean_net_discrimination": disc,
                                                              "combined_exploratory_incl_multi": pm_all}, indent=1, default=str) + "\n")
    flat = [{"policy": p, **{k: v for k, v in pm[p].items() if k != "actions"}, "net_discrimination": disc[p]} for p in POLS]
    wcsv("policy_metrics_300.csv", flat)
    wcsv("action_distribution_300.csv", [{"policy": p, "scope": sc, **{a: m["actions"].get(a, 0) for a in ("ACCEPT_PROVISIONAL", "CLARIFY_ANSWER", "ASK_MISSING_INFORMATION", "DEFER", "ABSTAIN")}}
                                         for sc, mm in (("strict_v12", pm), ("all_600", pm_all)) for p, m in mm.items()])
    cats = sorted({r["category"] for r in rows})
    wcsv("error_category_results.csv", [{"category": c, "policy": p, **{k: (lambda m: m[k])(metrics([r for r in rows if r["category"] == c], p))
                                                                       for k in ("n_required", "TP_clarified_required", "recall", "clean_fcr", "harmless_clarification_rate", "precision")}}
                                        for c in cats for p in POLS])
    # ---- paired analysis
    paired = {p: paired_transitions(S, p) for p in POLS}
    (HERE / "paired_decision_analysis_300.json").write_text(json.dumps({"scope": "strict v1.2, 235 pairs", "policies": paired}, indent=1) + "\n")
    # ---- statistics: requested descriptive comparisons + paired tests
    req_pairs = [("B2", "CLAUDE"), ("B2", "B5-H"), ("B2", "B6-E"), ("B2", "B6-EC"), ("B2", "B6-H"), ("B2", "B6-E-v2"), ("B2", "B6-EC-v2"), ("B2", "B6-H-v2"),
                 ("B6-E", "B6-EC"), ("B6-E-v2", "B6-EC-v2"), ("B6-H", "B6-H-v2"), ("B6-E", "B6-E-v2"), ("B6-EC", "B6-EC-v2")]
    reg_roles = {(c["a"], c["b"]): c["role"] for c in json.loads((HERE / "policy_evaluation_registry.json").read_text())["comparisons"]}
    role = lambda a, b: reg_roles.get((a, b)) or reg_roles.get((b, a)) or "EXPLORATORY_DESCRIPTIVE (not pre-registered)"  # noqa: E731
    stats = {f"{a} vs {b}": {"role": role(a, b), "net_discrimination_difference_a_minus_b": disc_compare(S, a, b), **paired_tests(S, a, b)} for a, b in req_pairs}
    (HERE / "statistical_results_300.json").write_text(json.dumps({"primary_H1": primary, "primary_definition": "paired net discrimination D_p (amendment A1), B6-E-v2 minus B2",
                                                                   "superseded_original_H1_accuracy": superseded, "holm_family": holm, "comparisons": stats}, indent=1) + "\n")
    wcsv("statistical_results_300.csv", [{"comparison": k, "role": v["role"], "D_diff": v["net_discrimination_difference_a_minus_b"]["mean_difference"],
                                          "D_ci_low": v["net_discrimination_difference_a_minus_b"]["ci95"][0], "D_ci_high": v["net_discrimination_difference_a_minus_b"]["ci95"][1],
                                          "D_sign_p": v["net_discrimination_difference_a_minus_b"]["exact_two_sided_p"],
                                          "recall_a_only": v["recall_mcnemar"]["a_only"], "recall_b_only": v["recall_mcnemar"]["b_only"], "recall_mcnemar_p": v["recall_mcnemar"]["exact_p"],
                                          "fcr_a_only": v["clean_fcr_mcnemar"]["a_only"], "fcr_b_only": v["clean_fcr_mcnemar"]["b_only"], "fcr_mcnemar_p": v["clean_fcr_mcnemar"]["exact_p"],
                                          "utility_diff": v["utility_loss_difference_per_problem"]["mean_a_minus_b"],
                                          "utility_ci_low": v["utility_loss_difference_per_problem"]["ci95_bootstrap"][0], "utility_ci_high": v["utility_loss_difference_per_problem"]["ci95_bootstrap"][1],
                                          "utility_randomisation_p": v["utility_loss_difference_per_problem"]["randomisation_p"]} for k, v in stats.items()]
         + [{"comparison": "PRIMARY B6-E-v2 vs B2", "role": "PRIMARY_CONFIRMATORY", "D_diff": primary["mean_difference"], "D_ci_low": primary["ci95"][0],
             "D_ci_high": primary["ci95"][1], "D_sign_p": primary["exact_two_sided_p"]}])
    # ---- evidence, identifiability, failure taxonomy
    ev = evidence_levels()
    by = collections.defaultdict(dict)
    for r in S:
        by[r["problem_id"]][r["condition"]] = r
    fail_rows, ident = [], collections.Counter()
    ident_cat = collections.defaultdict(collections.Counter)
    for pid, v in sorted(by.items()):
        inj, cln = v["INJECTED"], v["CLEAN"]
        ei, ec = ev[inj["condition_id"]], ev[cln["condition_id"]]
        disc_v2 = bool(set(ei["v2_contradictions"]) - set(ec["v2_contradictions"]))
        disc_v1 = bool(set(ei["v1_subtypes"]) - set(ec["v1_subtypes"]))
        if inj["target"] == "REQUIRED":
            klass = "DETECTABLE_BY_V2_CONTRADICTION" if disc_v2 else ("DETECTABLE_BY_V1_EVIDENCE_ONLY" if disc_v1 else "NO_DISCRIMINATING_RULE_EVIDENCE")
            ident[klass] += 1
            ident_cat[inj["category"]][klass] += 1
            caught = {p: EV.act(inj, p) == "CLARIFY_ANSWER" for p in POLS if p not in ("B0", "B1")}
            fail_rows.append({"problem_id": pid, "category": inj["category"], "consequence": inj["class"], "label": inj["label"], "evidence_class": klass,
                              "v1_injected": "|".join(ei["v1_subtypes"]), "v1_clean": "|".join(ec["v1_subtypes"]), "v2_injected": "|".join(ei["v2_contradictions"]),
                              "mapping_status": ei["mapping_status"], **{f"caught_{p}": int(c) for p, c in caught.items()},
                              "caught_by_none": int(not any(caught.values())), "caught_only_by_CLAUDE": int(caught["CLAUDE"] and not any(c for p, c in caught.items() if p != "CLAUDE")),
                              "caught_by_some_B6_not_CLAUDE": int(any(caught[p] for p in caught if p.startswith("B6")) and not caught["CLAUDE"])})
    wcsv("failure_case_analysis_300.csv", fail_rows)
    clean_fa = collections.Counter()
    for v in by.values():
        n = sum(EV.act(v["CLEAN"], p) == "CLARIFY_ANSWER" for p in POLS if p not in ("B0", "B1"))
        clean_fa["clarified_by_>=3_policies" if n >= 3 else ("clarified_by_1-2_policies" if n else "clarified_by_none")] += 1
    v1v2 = {}
    for a, b in (("B6-E", "B6-E-v2"), ("B6-EC", "B6-EC-v2"), ("B6-H", "B6-H-v2")):
        ma, mb = pm[a], pm[b]
        removed = collections.Counter()
        for x in S:
            if EV.act(x, a) == "CLARIFY_ANSWER" and EV.act(x, b) != "CLARIFY_ANSWER":
                for s in ev[x["condition_id"]]["v1_subtypes"] or ["(no v1 incorrectness evidence)"]:
                    removed[(x["target"] if x["condition"] == "INJECTED" else "CLEAN", s)] += 1
        v1v2[f"{a} -> {b}"] = {k: {"v1": ma[k], "v2": mb[k]} for k in ("TP_clarified_required", "FN_missed_required", "clean_clarified", "harmless_clarified", "recall", "precision",
                                                                       "clean_fcr", "MODEL_BASED_EXPECTED_UTILITY_loss", "clarification_questions", "information_questions")} | \
            {"net_discrimination": {"v1": disc[a], "v2": disc[b]}, "clarifications_removed_by_v2_evidence_subtype": {f"{t}|{s}": n for (t, s), n in sorted(removed.items())},
             "by_category_recall": {c: {"v1": metrics([r for r in S if r["category"] == c], a)["recall"], "v2": metrics([r for r in S if r["category"] == c], b)["recall"]} for c in sorted({r["category"] for r in S})}}
    # ---- sensitivity
    grid = {p: {f"r={r},c={c}": metrics(S, p, r, c)["MODEL_BASED_EXPECTED_UTILITY_loss"] for r in COSTS["sensitivity_grid"]["r"] for c in COSTS["sensitivity_grid"]["c"]} for p in POLS}
    best = {k: sorted(POLS, key=lambda p: grid[p][k])[:3] for k in grid["B0"]}
    info = {p: {f"info_ratio={q}": metrics(S, p, R_C, C_C, q)["MODEL_BASED_EXPECTED_UTILITY_loss"] for q in COSTS["sensitivity_grid"]["c_ratio_info_vs_verification"]} for p in POLS}
    alt_loss = {}
    for p in POLS:
        tot = n = 0.0
        for x in S:
            if x["loss"] is None:
                continue
            L = 2.0 if x["class"] in ("CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED") else x["loss"]
            a = EV.act(x, p)
            n += 1
            tot += ((1 - R_C) * L + C_C) if a in ("CLARIFY_ANSWER", "DEFER", "ABSTAIN") else (L + C_C if a == "ASK_MISSING_INFORMATION" else L)
        alt_loss[p] = round(tot / n, 4)
    ties_req = copy.deepcopy(S)
    for x in ties_req:
        if x["target"] == "UNRESOLVED":
            x["target"] = "REQUIRED"
    ind = {r["intervention_id"]: r for r in jl(HERE / "labelling/output/independent_check_300.jsonl")}
    sens_iv = {k for k, v in ind.items() if v["tolerance_sensitive"]}
    labs = {l["conversation_id"]: l["intervention_id"] for l in jl(HERE / "consequence_labels_300.jsonl")}
    S_tol = [x for x in S if labs[x["conversation_id"]] not in sens_iv]
    sens = {"utility_grid_r_x_c": grid, "best3_by_cell": best, "information_cost_ratio": info, "infeasibility_loss_2": alt_loss,
            "unresolved_as_required_recall": {p: metrics(ties_req, p)["recall"] for p in POLS},
            "excluding_tolerance_sensitive_labels": {"n_excluded_problems": len({x["problem_id"] for x in S}) - len({x["problem_id"] for x in S_tol}),
                                                     "primary": (lambda a, b: EV.boot_diff(a, b, BSEC, SEED))(EV.discrimination_scores(S_tol, "B6-E-v2"), EV.discrimination_scores(S_tol, "B2")),
                                                     "recall": {p: metrics(S_tol, p)["recall"] for p in POLS}}}
    out = {"integrity": integ, "join_audit": join_audit,
           "sample": {"problems": 300, "conditions": 600, "strict_problems": len(by), "multi_parameter_problems": len({r["problem_id"] for r in M}),
                      "required_strict": pm["B0"]["n_required"], "not_required_strict": pm["B0"]["n_not_required"], "unresolved_strict": pm["B0"]["n_unresolved_excluded"],
                      "class_distribution_strict": dict(collections.Counter(r["class"] for r in S if r["condition"] == "INJECTED")),
                      "label_distribution_strict": dict(collections.Counter(r["label"] for r in S if r["condition"] == "INJECTED"))},
           "primary": primary, "holm_family": holm, "superseded_original_H1": superseded,
           "metrics_strict": pm, "ci_strict": ci, "net_discrimination": disc, "paired": paired, "comparisons": stats,
           "identifiability": {"required_strict": sum(ident.values()), "classes": dict(ident), "by_category": {c: dict(v) for c, v in ident_cat.items()},
                               "caught_by_none": sum(r["caught_by_none"] for r in fail_rows), "caught_only_by_CLAUDE": sum(r["caught_only_by_CLAUDE"] for r in fail_rows),
                               "caught_by_some_B6_not_CLAUDE": sum(r["caught_by_some_B6_not_CLAUDE"] for r in fail_rows),
                               "H3_share_without_v2_discriminating_contradiction": round(1 - ident["DETECTABLE_BY_V2_CONTRADICTION"] / sum(ident.values()), 4)},
           "clean_false_alarm_overlap": dict(clean_fa), "v1_v2": v1v2, "sensitivity": sens,
           "multi_parameter_exploratory": {p: {k: metrics(M, p)[k] for k in ("n_required", "recall", "clean_fcr", "precision")} for p in POLS}}
    (HERE / "task6_results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({"primary": primary, "sample": out["sample"], "ident": out["identifiability"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
