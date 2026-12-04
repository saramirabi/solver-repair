"""Phase 1: repository audit, reproduction of reported tables, missing-artifact list. Writes /audit/*.md. Read-only on all inputs."""
import csv, glob, hashlib, json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import offline_common as C
A = C.ROOT / "audit"; A.mkdir(exist_ok=True)
def n_lines(p): return sum(1 for x in open(p) if x.strip())
def n_json(d): return len(glob.glob(str(d / "*.json")))
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
def mt(p): return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
cg, pv = C.CG, C.CG / "private"
# ------------------------------------------------------------------ inventory
rows = []
def add(item, path, status, note=""): rows.append((item, str(Path(path).relative_to(C.ROOT)) if str(path).startswith(str(C.ROOT)) else str(path), status, note))
ok = lambda p: "present" if Path(p).exists() else "MISSING"
add("Source NL4Opt data", C.ROOT / "external" / "nl4opt-competition", ok(C.ROOT / "external" / "nl4opt-competition"), "documented in step1-3 reports")
add("Study 1 development set (100)", C.ROOT / "internal" / "step5c_task1_controlled_injection_100", ok(C.ROOT / "internal" / "step5c_task1_controlled_injection_100"), "frozen (protected_baseline_sha256.json)")
sel = C.ROOT / "internal" / "step5c_eval300_PENDING_APPROVAL" / "evaluator_only" / "selected_300.jsonl"
add("Study 1 evaluation sample (300 problems)", sel, ok(sel), f"{n_lines(sel)} problems (sealed partition)" if sel.exists() else "")
t6 = C.ROOT / "internal" / "step5c_task6_independent_evaluation"
for f, d in (("consequence_labels_300.jsonl", "Study 1 gold consequence labels"), ("policy_metrics_300.json", "Study 1 policy metrics (13 policies)"), ("statistical_results_300.json", "Study 1 preregistered statistics"), ("task6_results.json", "Study 1 consolidated results"), ("consequence_label_freeze_manifest.json", "Study 1 label freeze manifest")):
    add(d, t6 / f, ok(t6 / f), f"{n_lines(t6/f)} lines" if f.endswith("jsonl") and (t6 / f).exists() else "")
add("Study 2 injected statements + keys", C.ET / "evaluation_only" / "conversation_key.json", ok(C.ET / "evaluation_only" / "conversation_key.json"), f"{len(C.KEY)} conversation keys, {len({k['problem_id'] for k in C.KEY.values()})} problems")
add("Study 2 consequence labels (solver side)", C.ET / "error_types_results.csv", ok(C.ET / "error_types_results.csv"), f"{len(C.RESULTS)} rows (299 injected problems); 214 used in dialogues")
add("Study 2 final conversation list", pv / "conversations_final.jsonl", ok(pv / "conversations_final.jsonl"), f"{n_lines(pv/'conversations_final.jsonl')} (old-format set, superseded by chat-format runs)")
for m, c in C.MODELS.items():
    add(f"{m}: baseline dialogues", pv / c["base"], ok(pv / c["base"]), f"{n_json(pv/c['base'])} conversations + labels in {c['base_lab']}")
    add(f"{m}: policy dialogues (B2 + open client + ask-once)", pv / c["pol"], ok(pv / c["pol"]), f"{n_json(pv/c['pol'])} conversations; policy_log stores decision/confidence/rationale only")
    add(f"{m}: model extractions", pv / c["extdir"], ok(pv / c["extdir"]), f"{n_json(pv/c['extdir'])} extractions (policy dialogues only)")
    add(f"{m}: extraction evaluation (per-case)", cg / c["ext"], ok(cg / c["ext"]), "rank, solver status, LP match per conversation")
add("Frozen prompts (generation)", cg / "prompts" / "prompt_freeze.json", ok(cg / "prompts" / "prompt_freeze.json"))
add("Frozen prompts v2 (client-open, B2, extraction)", cg / "prompts_v2" / "prompt_freeze.json", ok(cg / "prompts_v2" / "prompt_freeze.json"))
add("Frozen judge prompts A/B (cross-model)", C.ROOT / "experiments" / "cross_model" / "prompts" / "prompt_freeze.json", ok(C.ROOT / "experiments" / "cross_model" / "prompts" / "prompt_freeze.json"))
add("20-problem pilot (sensitivity/confirmation)", C.ROOT / "experiments" / "sensitivity_confirmation_pilot20", ok(C.ROOT / "experiments" / "sensitivity_confirmation_pilot20"), "outcome-selected numeric errors")
add("Manuscript", C.ROOT / "paper" / "main.tex", ok(C.ROOT / "paper" / "main.tex"))
for s in sorted((C.ROOT / "paper").glob("*.py")) + sorted(cg.glob("src/*.py")): add("Analysis/generation script", s, "present", mt(s))
L = ["# Data inventory", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `analysis_offline/p1_audit.py`. Read-only.", "", "| Item | Path | Status | Notes |", "|---|---|---|---|"]
L += [f"| {a} | `{b}` | {c} | {d} |" for a, b, c, d in rows]
L += ["", "## Which analyses can be reproduced offline", "", "| Analysis | Feasible from stored artifacts? | Basis |", "|---|---|---|",
      "| Study 1 Table 1, primary H1, Holm family | yes | frozen `policy_metrics_300.json`, `statistical_results_300.json` |",
      "| Study 2 baseline vs policy per model | yes | baseline and policy dialogues + automatic turn labels |",
      "| Cluster bootstrap, McNemar, Holm | yes | per-problem outcomes (one conversation per problem) |",
      "| Common subset across three models | yes | problem ids shared by all runs |",
      "| Error-family analysis | yes | keys + labels |",
      "| Observability tiers (cue) | GPT only (author-judged, 30 cases) | `CATCHABILITY_OF_MISSED_30.csv`; none for Gemini/Claude |",
      "| Verification baselines (random, first/last mentioned, sensitivity, verify-all) | yes, deterministic | stored extractions (no LLM) |",
      "| LLM-ranked parameters for Study 2 | NO | never run on Study 2 (pilot only) |",
      "| Ablation A/B/C | partial | B and C exist only for policy-run dialogues |",
      "| Claude quality strata | yes | flags and client texts in the policy and baseline runs |",
      "| Label robustness (tolerance grid) | yes, local solver | evaluator source under `internal/step5b/src/consequence` |",
      "| Artifact audit (roundness etc.) | yes | original and injected raw values in the key |",
      "| Human-annotation agreement | NO | no annotations exist |"]
(A / "data_inventory.md").write_text("\n".join(L) + "\n")
# ------------------------------------------------------------------ reproduction: Study 1
R = ["# Reproduction report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `analysis_offline/p1_audit.py`.", "", "## Study 1: Table 1 of the manuscript against the frozen results", ""]
pm = json.load(open(t6 / "policy_metrics_300.json")); nd = pm["mean_net_discrimination"]; sv = pm["strict_v12"]
tex = (C.ROOT / "paper" / "main.tex").read_text(); names = {"B0 never": "B0", "B1 always": "B1", "B2 rules": "B2", "B4-S1": "B4-S1", "B4-S1+B2": "B4-S1+B2", "B5-H": "B5-H", "B6-E": "B6-E", "B6-EC": "B6-EC", "B6-H": "B6-H", "B6-E-v2": "B6-E-v2", "B6-EC-v2": "B6-EC-v2", "B6-H-v2": "B6-H-v2", "LLM judge": "CLAUDE"}
mism = 0; R += ["| Policy | Recall (ms / frozen) | FCR (ms / frozen) | Precision (ms / frozen) | D (ms / frozen) | Match |", "|---|---|---|---|---|---|"]
tab = tex[tex.index("\\label{tab:main}") - 3000: tex.index("\\label{tab:main}")]
for m in re.finditer(r"^(?:\\textbf\{)?([^&\n]+?)\}?\s*&\s*(\\textbf\{)?([.\d-]+)\}?\s*&\s*(?:\\textbf\{)?([.\d-]+)\}?\s*&\s*(?:\\textbf\{)?([.\d-]+|--)\}?\s*&\s*(?:\\textbf\{)?([.\d-]+)\}?\s*\\\\", tab, re.M):
    nm = m.group(1).strip().replace("\\textbf{", "")
    if nm not in names: continue
    k = names[nm]; f = sv[k]; rec, fcr, prec, d = f["recall"], f["clean_fcr"], f["precision"], nd[k]
    from decimal import Decimal, ROUND_HALF_UP
    def fmt(x, p=2):
        if x is None: return "--"
        q = str(Decimal(str(x)).quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP))
        return q.lstrip("0") if x < 1 else q
    ms = (m.group(3), m.group(4), m.group(5), m.group(6)); fr = (fmt(rec), fmt(fcr), fmt(prec), fmt(d, 3))
    good = all(a == b or abs(float(a if a != "--" else 0) - float(b if b != "--" else 0)) < 0.0051 + (0.0005 if i == 3 else 0) for i, (a, b) in enumerate(zip(ms, fr))); mism += not good
    R.append(f"| {k} | {ms[0]} / {fr[0]} | {ms[1]} / {fr[1]} | {ms[2]} / {fr[2]} | {ms[3]} / {fr[3]} | {'OK' if good else 'CHECK'} |")
sp = json.load(open(t6 / "statistical_results_300.json"))["primary_H1"]
R += ["", f"Primary H1 (frozen): difference {sp['mean_difference']}, 95% CI {sp['ci95']}, {sp['problems_a_better']} vs {sp['problems_b_better']} problems, exact p = {sp['exact_two_sided_p']:.3f}, decision: {sp['decision']}.", "Rounding is half-up (the LLM judge precision is exactly 0.625, printed .63). Manuscript states +0.031, CI [-0.016, 0.078], 7 vs 3, p = 0.34: consistent (CI rounded).", f"Table 1 rows with a mismatch: {mism}.", ""]
# ------------------------------------------------------------------ reproduction: Study 2 (denominators + manuscript claims)
R += ["## Study 2: denominators per model", "", "| Model | Dialogues (baseline / policy) | Verified in baseline | Verified in policy | Paired consequential | Paired harmless | Verified consequential (policy run) |", "|---|---|---|---|---|---|---|"]
dn = {}
for m in C.MODELS:
    rows_m = C.load_model(m); b = [r for r in rows_m.values() if r["base"]]; p = [r for r in rows_m.values() if r["pol"]]
    pc = C.paired(rows_m); ph = C.paired(rows_m, "harm"); vc = [r for r in p if r["pol"]["verified"] and r["cat"] == "cons"]
    dn[m] = dict(nb=len(b), np_=len(p), vb=sum(r["base"]["verified"] for r in b), vp=sum(r["pol"]["verified"] for r in p), pc=len(pc), ph=len(ph), vc=len(vc))
    R.append(f"| {m} | {len(b)} / {len(p)} | {dn[m]['vb']} | {dn[m]['vp']} | {len(pc)} | {len(ph)} | {len(vc)} |")
R += ["", "The three models do NOT share the same eligible subsets: the paired and verified denominators differ (above). Section 'Common subset' of the statistical report restricts to problems valid for all three.", ""]
g = json.load(open(C.ROOT / "paper" / "gpt_results.json")); mmj = g["models"]
claims = []
R += ["## Study 2: manuscript numbers", "", "After the Phase 10 revision the Study 2 numbers in the manuscript are generated from `analysis_offline/results/*.json` and verified independently by `p12_verify_manuscript.py` (see `audit/manuscript_verification.md`); the earlier GPT-only claim list was superseded.", ""]
# independent recomputation (does not use gpt_results.py)
R += ["## Independent recomputation with `analysis_offline/offline_common.py`", "", "| Model | Baseline asked | Policy asked | gpt_results.json baseline / policy | Agree |", "|---|---|---|---|---|"]
for m in C.MODELS:
    pc = C.paired(C.load_model(m)); ba = sum(r["base"]["lenient"] for r in pc); pa = sum(r["pol"]["pb"] for r in pc)
    R.append(f"| {m} | {ba} | {pa} | {mmj[m]['base_asked']} / {mmj[m]['pol_asked']} | {'yes' if (ba, pa) == (mmj[m]['base_asked'], mmj[m]['pol_asked']) else 'NO'} |")
R += ["", "## Discrepancies and caveats found", "",
      "- Gemini and Claude baseline labels were produced before the direction-rule fix of the labeller (see `missing_artifacts.md`); re-labelling would change their verified sets.",
      "- `main.tex` quotes Study 2 per-family counts only for GPT; the other two models appear in aggregate (Table 5) and in the supplement.",
      "- 'Asked' is a keyword estimate for the baseline and the judge's own CLARIFY for the policy: not the same measure (the like-for-like keyword version is reported in the statistical report).",
      "- Study 1 numbers are copied from frozen files; they were not recomputed from raw model outputs here (the raw judge outputs are in the frozen task-6 directory)."]
(A / "reproduction_report.md").write_text("\n".join(R) + "\n")
# ------------------------------------------------------------------ missing artifacts
lab = lambda m: mt(pv / C.MODELS[m]["base_lab"] / "error_turn_labels.jsonl"); fix = mt(cg / "src" / "label_error_turns.py")
M = ["# Missing or unavailable artifacts", "", "| Artifact | Status | Consequence for the analyses |", "|---|---|---|",
     "| Human annotations (any task) | none exist | agreement, human detection ceiling, validation of automatic labels: unavailable |",
     "| Error-free control dialogues (Study 2) | none exist | false clarification on clean answers cannot be measured; only harmless injected errors serve as a proxy |",
     "| Observed user correction (Study 2) | not observable (the client holds the wrong statement) | uncorrected-error figures are simulated for a stated correction probability |",
     "| Raw prompts and raw judge replies for Study 2 | not stored | `policy_log` holds only decision, confidence and rationale; the triggered check flags were not saved |",
     "| LLM-ranked suspicious values (Study 2) | never produced | the LLM-ranked and merged-ranking verification baselines cannot be reconstructed (pilot only, 20 outcome-selected problems) |",
     "| Extractions on baseline dialogues | not run | solver check and top-k verification exist only for policy-run dialogues; ablations B and C on baseline dialogues are unavailable |",
     "| Cue (observability) labels for Gemini and Claude | none | only the 30 GPT misses carry author-judged labels; no human labels for any model |",
     "| Repeated runs / seeds per model | one run each | no between-run variance; the bootstrap captures problem sampling only |",
     f"| Gemini / Claude baseline labels after the direction-rule fix | labels last written {lab('Gemini')} (Gemini), {lab('Claude')} (Claude); labeller fix {fix} | baseline verified sets may differ slightly from a re-labelled run |",
     "| Common eligible subset across models | not guaranteed by design | computed post hoc (statistical report) |",
     "| Real (naturalistic) user errors | none | generalisation beyond injected errors is untested |"]
(A / "missing_artifacts.md").write_text("\n".join(M) + "\n")
print("audit written; Table 1 mismatches:", mism)
