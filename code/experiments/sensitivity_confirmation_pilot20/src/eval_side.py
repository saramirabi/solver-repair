"""EVALUATION SIDE — live-input construction, injected-parameter mapping, the ORACLE-SIMULATED user, and offline
scoring with the frozen consequence evaluator v1.2 (unchanged).

Nothing here is ever passed to a live module except: (a) the live dialogue messages written to live_input/, and
(b) simulator reply strings, which carry no provenance.
"""

from __future__ import annotations

import itertools
import json
import re
from fractions import Fraction

from pilot_common import EVAL_ONLY, LIVE_IN, dump_jsonl, frozen_records, hkey, load_full_turns  # noqa: F401
from lib_c import EvalConfig, LinearModel, agent_facing, convert, evaluate, gold_context, set_token
from consequence.evaluator import to_jsonable

PRIVATE = EVAL_ONLY / "private_case_metadata.json"


def private():
    return {c["case_id"]: c for c in json.loads(PRIVATE.read_text())}


# ------------------------------------------------------------------ live inputs (option A1: truncated at the site)
def build_live_inputs(design="A1"):
    """Write one live input file per (case, version). Messages are agent-facing (annotations stripped).
    A1: original dialogue up to and including the site answer; the site answer is the frozen wrong/clean answer.
    Returns the evaluation-side index (case, version) -> site message index."""
    if design != "A1":
        raise NotImplementedError("only design A1 is implemented; A2 needs user approval (AUDIT_AND_PLAN.md §4)")
    _, specs, _, _, inj, clean = frozen_records()
    idx = {}
    for cid, c in private().items():
        msgs = load_full_turns(c["conversation_id"], f"pilot20 live input A1 {cid}")
        users = [i for i, m in enumerate(msgs) if m["speaker"] == "user"]
        site = users[c["site_client_turn"] - 1]
        for version, src in (("wrong", inj), ("clean", clean)):
            ans = src[c["intervention_id"] + (":INJ" if version == "wrong" else ":CLEAN")]["answer"]
            live = [{"id": i, "speaker": m["speaker"], "text": agent_facing(m["text"]) if m["speaker"] == "user" else m["text"]}
                    for i, m in enumerate(msgs[:site])]
            live.append({"id": site, "speaker": "user", "text": ans})
            opaque = "L" + hkey("pilot20-live-salt", cid, version)[:12]
            (LIVE_IN / f"{opaque}.json").write_text(json.dumps({"input_id": opaque, "design": "A1", "messages": live}, indent=1))
            idx[f"{cid}:{version}"] = {"input_id": opaque, "site_msg": site}
    (EVAL_ONLY / "live_input_index.json").write_text(json.dumps(idx, indent=1))
    return idx


# ------------------------------------------------------------------ which extracted parameter is the injected one?
def _num(s):
    s = str(s).strip().replace(",", "")
    pct = s.endswith("%")
    v = float(Fraction(s.rstrip("%")))
    return v / 100 if pct else v, pct


def map_injected(built, case, site_msg, version="wrong", restatement_msgs=()):
    """Evaluation-side mapping: the extracted parameter from the site message whose value equals the injected
    (wrong version) or clean value. Returns (pid or None, reason)."""
    target, _ = _num(case["injected_ir_raw"] if version == "wrong" else case["gold_raw"])
    cands = []
    for p in built.params:
        if p.msg != site_msg and p.msg not in set(restatement_msgs):    # FIX: A2 restatements are valid provenance
            continue
        for alt in (target, target * 100, target / 100):
            if abs(p.value - alt) <= 1e-9 * max(1.0, abs(alt)):
                cands.append(p.pid)
                break
    if len(cands) == 1:
        return cands[0], "unique value match in the site message"
    if not cands:
        return None, "NOT_EXTRACTED: no parameter from the site message carries the value"
    return None, f"AMBIGUOUS: {len(cands)} parameters carry the value"


# ------------------------------------------------------------------ ORACLE-SIMULATED user (pilot only)
def simulate_reply(question: dict, case: dict, injected_pid):
    """Called only AFTER the question is generated and frozen. If the question targets the injected parameter, reply
    with the clean value (same units as the user's original statement); otherwise confirm."""
    if injected_pid is not None and question["pid"] == injected_pid:
        v, pct = _num(case["gold_raw"])
        if question["kind"] == "ratio_fraction" or pct:
            txt = f"{v * 100:g}%"
        else:
            txt = f"{v:g}"
        unit = f" {question['unit']}" if question.get("unit") and not txt.endswith("%") else ""
        return f"Sorry, I misspoke. It should be {txt}{unit}."
    return "Yes, that's correct."


# ------------------------------------------------------------------ offline scoring with v1.2 (unchanged)
def parameter_level(case, final_value_of_injected):
    """Gold model with the injected occurrence set to the agent's final value (v1.2). Same variables as gold."""
    ctx = gold_context(case["gold_problem"])
    occ = {o.occ_id: o for o in ctx["occ"]}
    gold_v, _ = _num(case["gold_raw"])
    if final_value_of_injected is None:
        raw = case["injected_ir_raw"]
    elif abs(final_value_of_injected - gold_v) <= 1e-9 * max(1.0, abs(gold_v)):
        raw = case["gold_raw"]
    else:
        raw = f"{final_value_of_injected:.12g}" + ("%" if str(case["gold_raw"]).strip().endswith("%") else "")
    rec = set_token(ctx["rec"], occ[case["occ_id"]], raw)
    g = case["gold_problem"]
    conv = convert(rec, g["split"], g["line"], ctx["hash"])
    if conv.status != "ok":
        return {"consequence_class": "NOT_EVALUABLE", "reason": f"conversion {conv.status}"}
    res = evaluate(ctx["model"], LinearModel.from_conversion(conv), EvalConfig())
    return {"consequence_class": res.get("consequence_class"), "certainty_status": res.get("certainty_status"), "raw_value_used": raw}


_W = re.compile(r"[a-z]+")


def _toks(s):
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in _W.findall((s or "").lower())} - {"of", "the", "a", "per", "number", "units", "unit", "kg", "amount"}


def align(built, gold_model):
    """Evaluation-side variable alignment by name tokens (unique best assignment). None if not unique/positive."""
    gn = list(gold_model.var_names or [])
    if len(gn) != len(built.var_ids):
        return None, "DIMENSION_MISMATCH: different number of variables"
    best, second = None, None
    for perm in itertools.permutations(range(len(gn))):
        sc = [len(_toks(built.var_names[i]) & _toks(gn[perm[i]])) for i in range(len(gn))]
        if min(sc) == 0:
            continue
        tot = sum(sc)
        if best is None or tot > best[0]:
            best, second = (tot, perm), best
        elif second is None or tot > second[0]:
            second = (tot, perm)
    if best is None:
        return None, "ALIGNMENT_FAILED: no assignment with token overlap for every variable"
    if second is not None and second[0] == best[0]:
        return None, "ALIGNMENT_AMBIGUOUS"
    return best[1], "aligned"


def end_to_end(built, case, domain_aligned=False):
    """Extracted (possibly repaired) model, permuted into gold variable order, evaluated against gold with v1.2."""
    ctx = gold_context(case["gold_problem"])
    gm = ctx["model"]
    perm, why = align(built, gm)
    if perm is None:
        return {"consequence_class": "NOT_EVALUABLE", "reason": why}
    n = len(gm.c)
    inv = [None] * n
    for i, j in enumerate(perm):
        inv[j] = i
    c = [built.c[inv[j]] for j in range(n)]
    rows = [([a[inv[j]] for j in range(n)], op if op != "=" else "==", rhs) for _, a, op, rhs in built.rows]
    integer = list(gm.integrality) if domain_aligned else [built.integer[inv[j]] for j in range(n)]   # domain_aligned = ORACLE ASSIST
    try:
        corr = LinearModel.build(c, built.sense, rows, integer=integer)
    except Exception as e:  # noqa: BLE001
        return {"consequence_class": "NOT_EVALUABLE", "reason": f"build: {e!r}"[:200]}
    res = evaluate(gm, corr, EvalConfig())
    js = to_jsonable(res)
    feas = res.get("feasibility") or {}
    vmax = to_jsonable({"v": feas.get("V_max")}).get("v")
    return {"consequence_class": res.get("consequence_class"), "certainty_status": res.get("certainty_status"), "alignment": list(perm),
            "feasibility_profile": feas.get("profile") or feas.get("nominal_profile"), "max_true_violation": vmax,
            "true_regret": js.get("regret"), "corrupted_status": res.get("corrupted_status")}


REQUIRED = {"CONSEQUENTIAL_INFEASIBLE", "CONSEQUENTIAL_MIXED", "NO_DECISION_INFEASIBLE", "NO_DECISION_UNBOUNDED", "CONSEQUENTIAL_SUBOPTIMAL"}
