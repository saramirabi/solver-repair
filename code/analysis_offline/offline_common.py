"""Shared loaders for the offline analyses. READ-ONLY on all experimental artifacts; no network, no LLM calls.
Every analysis imports this module so that denominators are defined in exactly one place."""
import csv, json, re, sys, collections, math
from pathlib import Path
import numpy as np
ROOT = Path("."); CG = ROOT / "experiments" / "conversation_generation"; ET = ROOT / "experiments" / "error_types_solver"
RES = ROOT / "analysis_offline" / "results"; SEED = 20271113
sys.path.insert(0, str(ET)); import textrules as TR  # noqa: E402
KEY = json.load(open(ET / "evaluation_only" / "conversation_key.json"))
RESULTS = {r["problem_id"]: r for r in csv.DictReader(open(ET / "error_types_results.csv"))}
FAM = ["DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"]
IDS = json.load(open(CG / "private" / "ids_all_214.json"))
MODELS = {"GPT": dict(base="GPT_output", base_lab="conv_chat_one_labels", pol="PromptB_openai_output_b2_open_once", ext="EXTRACTION_ALL_gpt-5.5.csv", sel="EXTRACTION_ALL_SELFTEST.csv", extdir="extraction_gpt-5.5"),
          "Gemini": dict(base="Gemini_output", base_lab="Gemini_output_labels", pol="PromptB_gemini_output_b2_open_once", ext="EXTRACTION_ALL_gemini-3.5-flash.csv", sel="EXTRACTION_ALL_SELFTEST_gemini.csv", extdir="extraction_gemini-3.5-flash"),
          "Claude": dict(base="Claude_output", base_lab="Claude_output_labels", pol="PromptB_claude_output_b2_open_once", ext="EXTRACTION_ALL_claude-sonnet-5-5.csv", sel="EXTRACTION_ALL_SELFTEST_claude.csv", extdir="extraction_claude-sonnet-5-5")}
STRICT = re.compile(r"did you mean|are you sure|unusual|unexpected|seems (?:high|low|large|small|odd|strange|unusual|off)|mistake|typo|doesn.t (?:seem|add|match)|inconsisten|unrealistic|usually|typically|negative|a loss|incorrect|really want|more than|exceed|only \d|contradict|not enough|too (?:high|low|large|small)|is that (?:right|intended)|intended", re.I)
LENIENT = re.compile(STRICT.pattern + r"|confirm|clarify|double-check|make sure|is that correct|just to be sure|verify", re.I)
MENTION = re.compile(r"problem statement|the problem (only )?says|the information I have", re.I)


def label_cat(l): return {"REQUIRED": "cons", "NOT_REQUIRED": "harm"}.get(l, "unres")


def _read_run(src, lab, is_policy):
    labs = {r["conv_id"]: r for r in map(json.loads, open(CG / "private" / lab / "error_turn_labels.jsonl"))}; out = {}
    for cid in IDS:
        f = CG / "private" / src / f"{cid}.json"
        if not f.exists() or cid not in labs: continue
        r = labs[cid]; k = KEY[cid]; d = json.load(open(f)); dl = d["dialogue"]
        row = dict(exists=True, verified=r["status"] == "AUTO_VERIFIED", first_turn=r["first_error_client_turn"], flags=d["flags"],
                   normal=bool(d["flags"].get("p1_ended_by_agent")), mention=any(MENTION.search(m["Client"]) for m in dl if "Client" in m),
                   agent_turns=sum("Agent" in m for m in dl), asked_n=d["flags"].get("clarify_decisions", 0), suppressed=d["flags"].get("clarify_suppressed", 0),
                   log=d.get("policy_log", []), lenient=None, strict=None, pb=None)
        if row["verified"] and r["first_error_client_turn"]:
            cl = [i for i, m in enumerate(dl) if "Client" in m]; first = cl[r["first_error_client_turn"] - 1]
            after = [m["Agent"] for i, m in enumerate(dl) if "Agent" in m and i > first]; e = k["edits"]; f_ = r["family"]
            def refers(t):
                if f_ == "DIRECTION": return bool(re.search(r"maxim|minim", t, re.I))
                if f_ == "SIGN": return bool(re.search(r"negative|loss|-\s?\$?\d|minus", t, re.I))
                vals = [TR.norm(x["new_raw"]) for x in e] + [TR.norm(x["old_raw"]) for x in e]
                return any(v and re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", t) for v in vals)
            rf = [t for t in after if refers(t)]
            row["strict"] = any(STRICT.search(t) for t in rf); row["lenient"] = any(LENIENT.search(t) for t in rf)
            if is_policy: row["pb"] = any(x["decision"] == "CLARIFY" and x["after_agent_turn"] >= r["first_error_client_turn"] for x in d["policy_log"])
        out[cid] = row
    return out


def load_model(name):
    """cid -> dict(meta..., base=<run row or None>, pol=<run row or None>). One conversation per problem, so a problem-level cluster = one conversation."""
    c = MODELS[name]; base = _read_run(c["base"], c["base_lab"], False); pol = _read_run(c["pol"], c["pol"] + "_labels", True); out = {}
    for cid in IDS:
        k = KEY[cid]; rr = RESULTS[k["problem_id"]]
        out[cid] = dict(cid=cid, pid=k["problem_id"], family=k["family"], cls=rr["class"], label=rr["label"], cat=label_cat(rr["label"]), edit=rr["edit"], base=base.get(cid), pol=pol.get(cid))
    return out


def paired(model_rows, cat="cons"):
    """Problems with a verified error in BOTH runs and the same consequence label (the paired set used throughout)."""
    return [r for r in model_rows.values() if r["base"] and r["pol"] and r["base"]["verified"] and r["pol"]["verified"] and r["cat"] == cat]


def read_ext(name, selftest=False):
    p = CG / MODELS[name]["sel" if selftest else "ext"]
    return {r["conv_id"]: r for r in csv.DictReader(open(p))}


def boot_ci(values, n=10000, seed=SEED, stat=np.mean):
    """Problem-cluster bootstrap (resample problems with replacement); returns (estimate, lo, hi)."""
    v = np.asarray(values, float); rng = np.random.default_rng(seed); idx = rng.integers(0, len(v), (n, len(v)))
    m = stat(v[idx], axis=1); return float(stat(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p from discordant counts b (baseline yes, policy no) and c (baseline no, policy yes)."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n; return min(1.0, p)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i]); adj = [0] * len(pvals); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(pvals) - rank) * pvals[i]); adj[i] = min(1.0, run)
    return adj
