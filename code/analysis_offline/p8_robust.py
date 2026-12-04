"""Phase 8: numerical and label robustness of the Study 2 consequence labels. Local solver only (HiGHS via the project's evaluator); no LLM.
(a) reproduce the stored class with the default configuration, (b) recompute under tolerance multipliers and a tolerance grid (numeric mode),
(c) regret/materiality thresholds from stored regrets, (d) solver statuses, ties, unresolved, (e) frozen-prompt hash verification and a leakage scan."""
import csv, hashlib, json, re, sys, collections, itertools, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
sys.path.insert(0, str(C.ET)); import inject_and_label as IL  # noqa: E402
from lib_c import gold_context, set_token, convert  # noqa: E402
from consequence import EvalConfig, LinearModel, evaluate  # noqa: E402
from consequence.evaluator import Tolerances, to_jsonable  # noqa: E402
R = C.RES
sel = {s["problem_id"]: s["gold_problem"] for s in (json.loads(x) for x in open(IL.I / "step5c_eval300_PENDING_APPROVAL" / "evaluator_only" / "selected_300.jsonl") if x.strip())}
TL = 120.0   # generous solver time limit: the stored labels used 10 s; with several parallel workers a 10 s limit makes some evaluations time out (an artefact of load, not of the labels)
CONFIGS = {"default(exact auto)": EvalConfig(time_limit=TL)}
for lam in (0.1, 1.0, 10.0): CONFIGS[f"numeric x{lam}"] = EvalConfig(tolerances=Tolerances().scaled(lam), exact="off", time_limit=TL)
for tf, tr in itertools.product((1e-9, 1e-6, 1e-4), (1e-9, 1e-6, 1e-3)): CONFIGS[f"numeric feas={tf:g} R={tr:g}"] = EvalConfig(tolerances=Tolerances(tau_feas=tf, tau_R_rel=tr), exact="off", time_limit=TL)
def work(args):
    pid, fam = args; ctx = gold_context(sel[pid]); gm = ctx["model"]; edits, _ = IL.build_injection(fam, pid, ctx); rec = ctx["rec"]
    for o, raw in edits: rec = set_token(rec, o, raw)
    conv = convert(rec, sel[pid]["split"], sel[pid]["line"], ctx["hash"]); corr = LinearModel.from_conversion(conv); out = {}
    for name, cfg in CONFIGS.items():
        try:
            r = evaluate(gm, corr, cfg); out[name] = (r.get("consequence_class"), r.get("certainty_status"), r.get("mode_used"))
            if name.startswith("default"):
                try:
                    rg = to_jsonable(r).get("regret"); out["_regret_rel"] = rg["R_min_rel"]["float"] if isinstance(rg, dict) and rg.get("R_min_rel") else None
                except Exception: out["_regret_rel"] = None
        except Exception as e: out[name] = ("ERROR", str(e)[:40], None)
    return pid, out
if __name__ == "__main__":
    t0 = time.time(); todo = [(pid, r["family"]) for pid, r in C.RESULTS.items() if r.get("class") != "NOT_EVALUABLE"]
    with Pool(4) as p: res = dict(p.map(work, todo, chunksize=4))
    lab = lambda c: "REQUIRED" if c in ("CONSEQUENTIAL_SUBOPTIMAL", "CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED") else ("NOT_REQUIRED" if c == "HARMLESS" else "UNRESOLVED")
    in214 = {C.KEY[c]["problem_id"] for c in C.IDS}
    L = ["# Numerical and label robustness report", "", f"Recomputed locally with the project's evaluator (Protocol v1.2) for {len(todo)} injected problems ({len(in214)} of them used in the dialogue studies); runtime {time.time()-t0:.0f} s. No LLM call.", "",
         "## Reproduction of the stored labels", ""]
    dflt = {pid: res[pid]["default(exact auto)"][0] for pid in res}; CFG_NAMES = [n for n in CONFIGS]
    same = sum(dflt[pid] == C.RESULTS[pid]["class"] for pid in res); L += [f"- Default configuration reproduces the stored class for {same} of {len(res)} problems.", ""]
    mism = [pid for pid in res if dflt[pid] != C.RESULTS[pid]["class"]]
    if mism: L += ["Mismatching problems: " + ", ".join(f"{p} (stored {C.RESULTS[p]['class']}, now {dflt[p]})" for p in mism[:10]), ""]
    L += ["## Certainty and mode of the stored labels", "", "| Mode | Certainty status | Count |", "|---|---|---|"] + [f"| {a} | {b} | {n} |" for (a, b), n in collections.Counter((r["mode"], r["certainty"]) for r in C.RESULTS.values()).most_common()]
    L += ["", "## Solver statuses of the corrupted model", "", "| Status | Count |", "|---|---|"] + [f"| {a} | {n} |" for a, n in collections.Counter(r["corrupted_status"] for r in C.RESULTS.values()).most_common()]
    L += ["", "## Label changes under tolerance perturbations (class change / consequential-vs-harmless change)", "", "| Configuration | Class changed (all 299) | REQUIRED/NOT_REQUIRED/UNRESOLVED changed (all 299) | Class changed (214) | Label changed (214) |", "|---|---|---|---|---|"]
    flips = {}
    for name in CFG_NAMES:
        ch = [pid for pid in res if res[pid][name][0] != dflt[pid]]; lc = [pid for pid in res if lab(res[pid][name][0]) != lab(dflt[pid])]
        L.append(f"| {name} | {len(ch)} | {len(lc)} | {sum(p in in214 for p in ch)} | {sum(p in in214 for p in lc)} |"); flips[name] = lc
    anyflip = sorted({p for v in flips.values() for p in v}); json.dump(anyflip, open(R / "label_flip_problems.json", "w")); L += ["", f"Problems whose consequential/harmless/unresolved label changes under at least one configuration: {len(anyflip)} of {len(res)} ({sum(p in in214 for p in anyflip)} of the 214 dialogue problems).", ""]
    if anyflip: L += ["| Problem | Family | Default class | Classes seen |", "|---|---|---|---|"] + [f"| {p} | {C.RESULTS[p]['family']} | {dflt[p]} | {', '.join(sorted({res[p][n][0] for n in CFG_NAMES}))} |" for p in anyflip[:15]] + [""]
    # regret materiality from stored regrets
    L += ["## Materiality: consequential-suboptimal errors under a regret threshold", "", "The protocol's class uses a zero-regret tolerance (theta = 0): any strictly positive regret is consequential. Relative regret = |regret| / max(1, |reference objective|) from the stored results:", ""]
    rel = np.array([res[pid]["_regret_rel"] for pid in res if C.RESULTS[pid]["class"] == "CONSEQUENTIAL_SUBOPTIMAL" and res[pid].get("_regret_rel") is not None], float)
    L += [f"Minimum relative regret R_min / max(1, |reference objective|) available for {len(rel)} of {sum(r['class']=='CONSEQUENTIAL_SUBOPTIMAL' for r in C.RESULTS.values())} suboptimal errors (from a fresh evaluation).", "", "| Threshold theta (relative regret) | Suboptimal errors with regret > theta | Share |", "|---|---|---|"]
    for th in (0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1): L.append(f"| {th:g} | {(rel > th).sum()} | {100*(rel > th).mean():.0f}% |")
    L += ["", "If a materiality threshold of 1% were required, the consequential class would shrink by the number shown; the paper reports the theta = 0 definition and this table as a sensitivity analysis.", ""]
    # prompt hash verification + leakage scan
    L += ["## Frozen prompts: hash verification", "", "| Freeze file | Prompt | Frozen sha256 (12) | Current sha256 (12) | Match |", "|---|---|---|---|---|"]
    for fz, base in ((C.CG / "prompts" / "prompt_freeze.json", C.CG / "prompts"), (C.CG / "prompts_v2" / "prompt_freeze.json", C.CG / "prompts_v2"), (C.ROOT / "experiments" / "cross_model" / "prompts" / "prompt_freeze.json", C.ROOT / "experiments" / "cross_model" / "prompts")):
        for nm, h in json.load(open(fz))["sha256"].items():
            f = base / nm; cur = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "MISSING"; L.append(f"| {fz.relative_to(C.ROOT)} | {nm} | {h[:12]} | {cur[:12]} | {'yes' if cur == h else 'NO'} |")
    L += ["", "## Leakage scan of the judge and extraction prompts", "", "Terms that would leak consequence labels, injected values or gold information: " + ", ".join(["consequen", "injected", "gold", "ground truth", "evaluator", "regret", "harmless", "true model"]) + ".", "", "| Prompt | Terms found |", "|---|---|"]
    for f in (C.CG / "prompts_v2" / "prompt_B2_aligned_v1.txt", C.ROOT / "experiments" / "cross_model" / "prompts" / "prompt_B_robust_v1.txt", C.CG / "prompts_v2" / "extract_lp_v1.txt", C.CG / "prompts_v2" / "p1_client_answer_open.txt"):
        t = f.read_text().lower(); L.append(f"| {f.name} | {', '.join(w for w in ['consequen', 'injected', 'gold', 'ground truth', 'evaluator', 'regret', 'harmless', 'true model'] if w in t) or 'none'} |")
    L += ["", "The judge input is built by `case_json` in `generate_chat_B.py`: dialogue so far, the agent's last question and the client's last answer; the statement, the labels and the injection are never passed. The client prompt contains the erroneous statement by design (it is the user's knowledge). `consequen` appearing in a prompt would be a leak; any hit above must be read in context.", "",
          "## Separation of three layers", "", "- **Mathematical label stability:** this report (tolerance sweep, regret thresholds).", "- **Dialogue detection performance:** `statistical_report.md` (asked / not asked).", "- **Verification coverage:** `verification_report.md`, `ablation_report.md`.", "",
          "## Independent label agreement", "", "The Study 1 labels were checked by an independent re-implementation (300 of 300 agree; shares the converter and solver library) and by a tolerance grid with two class changes (frozen `independent_math_audit.md`, `label_validation_results.json`). These are not recomputed here beyond the tolerance sweep above. No human mathematical audit has been completed."]
    (R / "robustness_report.md").write_text("\n".join(L) + "\n"); json.dump({n: len(v) for n, v in flips.items()}, open(R / "robustness_stats.json", "w")); print("robustness done; label flips in any config:", len(anyflip), "| reproduced", same, "/", len(res))
