#!/usr/bin/env python3
"""Statistics, exports, plots and the LaTeX subsection for the GPT Prompt B matched clean control. Evaluation only: no generation, no API.
Primary outcome: Prompt B's own decision (CLARIFY) on the erroneous vs the clean target answer, valid pairs only. Secondary: the agent's actual confirmation question (the same keyword criterion as the baseline).
Baseline comparison: the existing GPT matched baseline pairs (validation statuses as reported, v1), restricted to the problem ids valid in BOTH arms.
Intervals: problem-cluster bootstrap (one pair = one problem), 10,000 resamples, seed 20271113. Tests: exact McNemar; for the difference of discriminations an exact sign test on per-problem differences. Keyword results are PROVISIONAL.
Consequence labels (frozen) are joined here, after generation and validation; they never influence what is asked."""
import os, argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pipeline as P, build_clean_comparison as B, clean_pair_stats as C
HERE = P.HERE; _BP = os.environ.get("PB_PROVIDER", "openai"); LBL = {"openai": "GPT", "gemini": "Gemini", "anthropic": "Claude"}[_BP]; OUTD = HERE / "results" / "study2" / f"{ {"openai": "gpt", "gemini": "gemini", "anthropic": "claude"}[_BP] }_promptb_clean"; FAM = C.FAM
CONF = B.CONFIRM


def load(version_dir, status_key="validation_status"):
    P.configure(_BP + "_promptb", version_dir); S = P.load_sources(); man = [json.loads(x) for x in open(version_dir / "pairing_manifest.jsonl")]; rows = []
    for m in man:
        if not str(m.get("generation_status", "")).startswith("OK"): continue
        cid = m["original_conversation_id"]; meta = P.build_meta(cid, S); base = json.load(open(P.BASE_DIR / f"{cid}.json")); rec = json.load(open(version_dir / "conversations" / f"{cid}.json")); mi = m["target_message_index"]; na = sum("Agent" in x for x in base["dialogue"][:mi])
        agr = lambda dl: [x["Agent"] for x in dl[mi + 1:] if "Agent" in x]; q = lambda dl: sum(bool(CONF.search(x["Agent"])) and "?" in x["Agent"] for x in dl[mi + 1:] if "Agent" in x)
        bl = {x["after_agent_turn"]: x for x in base["policy_log"]}; cl = {x["after_agent_turn"]: x for x in rec["policy_log"]}
        rows.append(dict(conv_id=cid, problem_id=m["problem_id"], family=m["family"], label=m["evaluator_label"], status=m["validation_status"], pb_err_decision=bl[na]["decision"], pb_clean_decision=cl[na]["decision"], pb_err=int(bl[na]["decision"] == "CLARIFY"), pb_clean=int(cl[na]["decision"] == "CLARIFY"),
                         pb_err_conf=bl[na].get("confidence"), pb_clean_conf=cl[na].get("confidence"), e=int(B.asks_about_target(agr(base["dialogue"]), meta)), c=int(B.asks_about_target(agr(rec["dialogue"]), meta)), qe=q(base["dialogue"]), qc=q(rec["dialogue"]),
                         te=sum("Agent" in x for x in base["dialogue"]), tc=sum("Agent" in x for x in rec["dialogue"]), inv_e=len(base["policy_log"]), inv_c=len(rec["policy_log"]), clar_e=sum(x["decision"] == "CLARIFY" for x in base["policy_log"]), clar_c=sum(x["decision"] == "CLARIFY" for x in rec["policy_log"]), target_index=mi))
    return rows, man


def view(rows, e, c): return [dict(r, e=r[e], c=r[c]) for r in rows]
def diff_boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(C.SEED); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def sign_p(x):
    pos, neg = int(sum(v > 0 for v in x)), int(sum(v < 0 for v in x)); return C.mcnemar(pos, neg), pos, neg
def fmt(s): return f"{s['e']}/{s['n']} ({100*s['e_rate'][0]:.1f}%) erroneous, {s['c']}/{s['n']} ({100*s['c_rate'][0]:.1f}%) clean; D = {100*s['net'][0]:+.1f} [{100*s['net'][1]:+.1f}, {100*s['net'][2]:+.1f}] points; McNemar p = {s['mcnemar_p']:.3g}; cells {s['cells']}"


def analyse(rows_valid, base_rows, tag):
    R = {}; R["n_valid_policy_pairs"] = len(rows_valid)
    R["prompt_b"] = C.stats(view(rows_valid, "pb_err", "pb_clean")); R["policy_agent"] = C.stats(view(rows_valid, "e", "c"))
    bmap = {r["problem_id"]: r for r in base_rows if r["status"] == "VALID_PAIR"}; common = [r for r in rows_valid if r["problem_id"] in bmap]; bc = [bmap[r["problem_id"]] for r in common]; R["n_common"] = len(common)
    if common:
        R["prompt_b_common"] = C.stats(view(common, "pb_err", "pb_clean")); R["policy_agent_common"] = C.stats(view(common, "e", "c")); R["baseline_agent_common"] = C.stats([dict(r) for r in bc])
        dd = [(p["e"] - p["c"]) - (b["e"] - b["c"]) for p, b in zip(common, bc)]; ps, pos, neg = sign_p(dd); R["delta_D_agent"] = dict(estimate_ci=diff_boot(dd), sign_test_p=ps, policy_larger=pos, baseline_larger=neg, tied=len(dd) - pos - neg)
        de = [p["e"] - b["e"] for p, b in zip(common, bc)]; dc = [p["c"] - b["c"] for p, b in zip(common, bc)]; R["erroneous_rate_difference_policy_minus_baseline"] = diff_boot(de); R["clean_rate_difference_policy_minus_baseline"] = diff_boot(dc)
        ddj = [(p["pb_err"] - p["pb_clean"]) - (b["e"] - b["c"]) for p, b in zip(common, bc)]; R["delta_D_promptb_decision_vs_baseline_agent_NOT_EQUIVALENT"] = diff_boot(ddj)
        R["cost_common"] = dict(questions_per_erroneous_conv=dict(policy=float(np.mean([r["qe"] for r in common])), baseline=float(np.mean([r["qe"] for r in bc]))), questions_per_clean_conv=dict(policy=float(np.mean([r["qc"] for r in common])), baseline=float(np.mean([r["qc"] for r in bc]))),
                                prompt_b_invocations_per_conv=float(np.mean([r["inv_e"] for r in common])), clarify_decisions_per_erroneous_conv=float(np.mean([r["clar_e"] for r in common])), clarify_decisions_per_clean_conv=float(np.mean([r["clar_c"] for r in common])),
                                correct_target_answers_clarified=int(sum(r["pb_clean"] for r in common)), detection_consequential=dict(policy=int(sum(r["e"] for r in common if r["label"] == "REQUIRED")), baseline=int(sum(r["e"] for r in bc if r["label"] == "REQUIRED")), n=int(sum(r["label"] == "REQUIRED" for r in common))))
    R["by_label"] = {lb: dict(n=len(x), prompt_b=C.stats(view(x, "pb_err", "pb_clean")) if x else None, agent=C.stats(view(x, "e", "c")) if x else None) for lb in ("REQUIRED", "NOT_REQUIRED", "UNRESOLVED") for x in [[r for r in rows_valid if r["label"] == lb]]}
    R["by_family"] = {f: dict(n=len(x), prompt_b=C.stats(view(x, "pb_err", "pb_clean")), agent=C.stats(view(x, "e", "c")), baseline_common=(C.stats([dict(bmap[r["problem_id"]]) for r in x if r["problem_id"] in bmap]) if any(r["problem_id"] in bmap for r in x) else None)) for f in FAM for x in [[r for r in rows_valid if r["family"] == f]] if x}
    R["by_family_consequential_only"] = {f: dict(n=len(x), prompt_b_recall=f"{sum(r['pb_err'] for r in x)}/{len(x)}", prompt_b_clean_clarified=f"{sum(r['pb_clean'] for r in x)}/{len(x)}") for f in FAM for x in [[r for r in rows_valid if r["family"] == f and r["label"] == "REQUIRED"]] if x}
    return R


def write_tables(rows, man, out):
    with open(out / "matched_policy_pairs.jsonl", "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    cols = ["conv_id", "problem_id", "family", "label", "status", "target_index"]
    with open(out / "pair_validation_results.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["conv_id", "problem_id", "family", "evaluator_label", "validation_status", "failed_checks"])
        for m in man:
            if str(m.get("generation_status", "")).startswith("OK"): w.writerow([m["original_conversation_id"], m["problem_id"], m["family"], m["evaluator_label"], {"VALID_PAIR": "VALID", "REVIEW": "NEEDS_REVIEW", "FAILED": "INVALID"}.get(m["validation_status"], m["validation_status"]), "; ".join(m.get("failed_checks") or [])])
            else: w.writerow([m["original_conversation_id"], m["problem_id"], m["family"], m["evaluator_label"], "EXCLUDED_AT_MATCHING" if m["matching_status"] != "ELIGIBLE" else m.get("generation_status"), m.get("exclusion_reason") or ""])
    with open(out / "prompt_b_decisions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["conv_id", "problem_id", "family", "label", "status", "erroneous_decision", "erroneous_confidence", "clean_decision", "clean_confidence"]); [w.writerow([r[k] for k in ("conv_id", "problem_id", "family", "label", "status", "pb_err_decision", "pb_err_conf", "pb_clean_decision", "pb_clean_conf")]) for r in rows]
    with open(out / "agent_confirmation_results.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["conv_id", "problem_id", "family", "label", "status", "agent_asks_target_erroneous", "agent_asks_target_clean", "confirmation_questions_erroneous", "confirmation_questions_clean", "agent_turns_erroneous", "agent_turns_clean", "prompt_b_invocations_erroneous", "prompt_b_invocations_clean"])
        [w.writerow([r[k] for k in ("conv_id", "problem_id", "family", "label", "status", "e", "c", "qe", "qc", "te", "tc", "inv_e", "inv_c")]) for r in rows]


def plots(R, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if "prompt_b_common" not in R["primary"]: return
    A = R["primary"]; col = {"err": "#c0392b", "clean": "#2c7fb8"}
    fig, ax = plt.subplots(figsize=(5.2, 3.2)); names = ["Prompt B\n(judge decision)", "Policy agent\n(keyword)", "Baseline agent\n(keyword)"]; keys = ["prompt_b_common", "policy_agent_common", "baseline_agent_common"]; x = np.arange(3)
    ax.bar(x - .18, [100 * A[k]["e_rate"][0] for k in keys], .36, color=col["err"], label="erroneous answer"); ax.bar(x + .18, [100 * A[k]["c_rate"][0] for k in keys], .36, color=col["clean"], label="correct answer")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylabel("% clarified / asked"); ax.set_title(f"Common valid problems (n={A['n_common']})", fontsize=9); ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(out / "plot_rates_erroneous_vs_clean.pdf"); fig.savefig(out / "plot_rates_erroneous_vs_clean.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 3.2)); v = [A[k]["net"] for k in keys]; ax.errorbar(range(3), [100 * t[0] for t in v], yerr=[[100 * (t[0] - t[1]) for t in v], [100 * (t[2] - t[0]) for t in v]], fmt="o", color="#333", capsize=4); ax.axhline(0, color="#999", lw=.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=8); ax.set_ylabel("net discrimination (points)"); ax.set_title("D = P(asked | wrong) - P(asked | clean), 95% CI", fontsize=9); fig.tight_layout(); fig.savefig(out / "plot_net_discrimination.pdf"); fig.savefig(out / "plot_net_discrimination.png", dpi=160); plt.close(fig)
    fam = [f for f in FAM if f in A["by_family"]]; fig, ax = plt.subplots(figsize=(6, 3.2)); x = np.arange(len(fam))
    ax.bar(x - .27, [100 * A["by_family"][f]["prompt_b"]["e_rate"][0] for f in fam], .27, color=col["err"], label="Prompt B on erroneous"); ax.bar(x, [100 * A["by_family"][f]["prompt_b"]["c_rate"][0] for f in fam], .27, color=col["clean"], label="Prompt B on correct")
    ax.bar(x + .27, [100 * A["by_family"][f]["prompt_b"]["net"][0] for f in fam], .27, color="#7f7f7f", label="net D")
    ax.set_xticks(x); ax.set_xticklabels([f"{f.replace('_', ' ').title()}\n(n={A['by_family'][f]['n']})" for f in fam], fontsize=7); ax.set_ylabel("%  / points"); ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(out / "plot_family_detection.pdf"); fig.savefig(out / "plot_family_detection.png", dpi=160); plt.close(fig)
    cc = A["cost_common"]; fig, ax = plt.subplots(figsize=(4.8, 3.2)); d = cc["detection_consequential"]
    for name, q, hit, mk in (("Baseline agent", cc["questions_per_erroneous_conv"]["baseline"], d["baseline"], "s"), ("Policy agent", cc["questions_per_erroneous_conv"]["policy"], d["policy"], "o")): ax.scatter(q, 100 * hit / d["n"], s=60, marker=mk, label=name)
    ax.set_xlabel("confirmation questions per erroneous conversation (keyword)"); ax.set_ylabel("consequential errors asked about (%)"); ax.set_title(f"Cost vs detection, common problems (n_conseq={d['n']})", fontsize=8); ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(out / "plot_cost_vs_detection.pdf"); fig.savefig(out / "plot_cost_vs_detection.png", dpi=160); plt.close(fig)


def pct(t): return f"{100*t[0]:.1f}"
def ci(t): return f"[{100*t[1]:+.1f}, {100*t[2]:+.1f}]"
def write_report(R, rows, man, out):
    A = R["primary"]; elig = sum(m["matching_status"] == "ELIGIBLE" for m in man); gen = sum(str(m.get("generation_status", "")).startswith("OK") for m in man)
    L = [f"# Prompt B matched clean control ({LBL}): results", "", "Provisional where marked: the agent-level measure is a keyword criterion; no human validation yet. Observational comparison, not a causal claim. A deterministic validation pass does not prove a clean dialogue is error-free.", "",
         f"- Erroneous policy-arm dialogues available: {len(man)}; eligible for matched clean generation: {elig}; generated: {gen}; valid pairs (primary, {R['validation']}): {A['n_valid_policy_pairs']}; needing review: {sum(m.get('validation_status')=='REVIEW' for m in man)}; invalid: {sum(m.get('validation_status')=='FAILED' for m in man)}; excluded at matching: {len(man)-elig}.", "",
         "## Prompt B's own decision (primary outcome)", "", f"- {fmt(A['prompt_b'])}", "", "## Agent-level confirmation (same keyword criterion in both arms), all valid policy pairs", "", f"- {fmt(A['policy_agent'])}", ""]
    if "baseline_agent_common" in A:
        c = A["delta_D_agent"]; L += [f"## Policy vs baseline on the {A['n_common']} problems valid in both arms", "", f"- Prompt B decision: {fmt(A['prompt_b_common'])}", f"- Policy agent: {fmt(A['policy_agent_common'])}", f"- Baseline agent: {fmt(A['baseline_agent_common'])}",
                                      f"- Delta D (policy agent minus baseline agent) = {100*c['estimate_ci'][0]:+.1f} points {ci(c['estimate_ci'])}; exact sign test p = {c['sign_test_p']:.3g} (policy larger on {c['policy_larger']} problems, baseline larger on {c['baseline_larger']}, tied {c['tied']}).",
                                      f"- Erroneous-answer asking, policy minus baseline: {100*A['erroneous_rate_difference_policy_minus_baseline'][0]:+.1f} points {ci(A['erroneous_rate_difference_policy_minus_baseline'])}; correct-answer asking, policy minus baseline: {100*A['clean_rate_difference_policy_minus_baseline'][0]:+.1f} points {ci(A['clean_rate_difference_policy_minus_baseline'])}.", "- Prompt B decisions and baseline keyword confirmations are different measurements and are not treated as equivalent.", ""]
        cc = A["cost_common"]; L += ["## Cost (common problems)", "", f"- Confirmation-style questions per erroneous conversation: policy {cc['questions_per_erroneous_conv']['policy']:.2f} vs baseline {cc['questions_per_erroneous_conv']['baseline']:.2f}; per clean conversation: policy {cc['questions_per_clean_conv']['policy']:.2f} vs baseline {cc['questions_per_clean_conv']['baseline']:.2f}.",
                                     f"- Prompt B invocations per conversation: {cc['prompt_b_invocations_per_conv']:.1f}; CLARIFY decisions per conversation: erroneous {cc['clarify_decisions_per_erroneous_conv']:.2f}, clean {cc['clarify_decisions_per_clean_conv']:.2f}; correct target answers clarified: {cc['correct_target_answers_clarified']}.", f"- Consequential errors asked about: policy {cc['detection_consequential']['policy']}/{cc['detection_consequential']['n']}, baseline {cc['detection_consequential']['baseline']}/{cc['detection_consequential']['n']}.", ""]
    L += ["## By frozen consequence label (labels joined after generation)", "", "| Label | n | Prompt B erroneous | Prompt B clean | D (points) |", "|---|---|---|---|---|"]
    for lb, v in A["by_label"].items():
        if v["n"]: s = v["prompt_b"]; L.append(f"| {lb} | {v['n']} | {s['e']} | {s['c']} | {100*s['net'][0]:+.0f} |")
    L += ["", "## By error family", "", "| Family | n | Prompt B erroneous | Prompt B clean | D (points) | Policy agent D | Baseline agent D (common) |", "|---|---|---|---|---|---|---|"]
    for f, v in A["by_family"].items():
        b = v["baseline_common"]; L.append(f"| {f} | {v['n']} | {v['prompt_b']['e']} | {v['prompt_b']['c']} | {100*v['prompt_b']['net'][0]:+.0f} | {100*v['agent']['net'][0]:+.0f} | {('%+.0f (n=%d)' % (100*b['net'][0], b['n'])) if b else 'n/a'} |")
    L += ["", "Per-family cells are small; treat them as descriptive. Post-hoc analyses (family, label, cost) are exploratory and not pre-registered."]
    (out / "results_summary.md").write_text("\n".join(L) + "\n")


def write_tex(R, out):
    A = R["primary"]; pb = A["prompt_b"]; sig = pb["net"][1] > 0
    t = [r"\subsection{Matched error-free control for the clarification policy}", r"\label{sec:policy-control}",
         "The policy arm so far lacked an error-free control. For each erroneous " + LBL + " policy dialogue we copied the dialogue up to the client answer that states the injected value, replaced that answer by the correct one at the same message index, and resumed the same policy-driven agent (frozen Prompt~B2, clarify-once, open client, same model and judge, at most ten agent turns); the client now holds the correct statement and Prompt~B sees only the dialogue. "
         f"Of {R['n_available']} dialogues, {R['n_eligible']} were eligible and {A['n_valid_policy_pairs']} yielded valid pairs under validation {R['validation']}; the rest are listed with reasons.", "",
         f"Prompt~B returned \\CLAR{{}} on {pct(pb['e_rate'])}\\% of erroneous and {pct(pb['c_rate'])}\\% of correct target answers, a net discrimination of {100*pb['net'][0]:+.1f} points (95\\% CI {ci(pb['net'])}; exact McNemar $p={pb['mcnemar_p']:.2g}$; $n={pb['n']}$). "
         + ("The interval excludes zero. " if sig else "The interval includes zero. ")]
    if "baseline_agent_common" in A:
        c = A["delta_D_agent"]; pa, ba = A["policy_agent_common"], A["baseline_agent_common"]
        t.append(f"On the {A['n_common']} problems valid in both arms, the policy agent's keyword-measured net discrimination is {100*pa['net'][0]:+.1f} points {ci(pa['net'])} against {100*ba['net'][0]:+.1f} {ci(ba['net'])} for the baseline agent; the difference is {100*c['estimate_ci'][0]:+.1f} points {ci(c['estimate_ci'])} (exact sign test $p={c['sign_test_p']:.2g}$). "
                 f"Asking about correct answers goes from {pct(ba['c_rate'])}\\% to {pct(pa['c_rate'])}\\% and about erroneous answers from {pct(ba['e_rate'])}\\% to {pct(pa['e_rate'])}\\%.")
    t += ["", "Limitations. The agent-level measure is a keyword criterion that is not yet human-validated; a question is not a correction; validity checks are deterministic and do not prove that the clean dialogue is error-free; the judge is sampled once per side; the comparison covers one model and one run and is observational. Per-family results are small-sample and exploratory."]
    (out / "ijcai_results_section.tex").write_text("\n".join(t) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--validation-note", default="v2.1"); ap.add_argument("--dir", default=None); a = ap.parse_args()
    global OUTD
    OUTD = Path(a.dir).resolve() if a.dir else OUTD; rows, man = load(OUTD); valid = [r for r in rows if r["status"] == "VALID_PAIR"]
    P.configure(_BP); base_rows, _ = C.load_pairs(_BP)           # existing GPT baseline pairs (statuses as reported)
    R = dict(validation=a.validation_note, n_available=len(man), n_eligible=sum(m["matching_status"] == "ELIGIBLE" for m in man), primary=analyse(valid, base_rows, "primary"))
    R["sensitivity_all_generated_including_review"] = analyse([r for r in rows if r["status"] in ("VALID_PAIR", "REVIEW")], base_rows, "all")
    write_tables(rows, man, OUTD); (OUTD / "statistical_results.json").write_text(json.dumps(R, indent=1, default=float)); write_report(R, rows, man, OUTD); write_tex(R, OUTD)
    try: plots(R, OUTD)
    except Exception as e: print("plots skipped:", e)
    print((OUTD / "results_summary.md").read_text())


if __name__ == "__main__":
    main()
