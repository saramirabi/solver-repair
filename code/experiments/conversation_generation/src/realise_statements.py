#!/usr/bin/env python3
"""EVALUATION SIDE. Writes the erroneous (and original) problem statements for the 300 problems from the labelled edits
(error_types_solver/evaluation_only/edits.jsonl) using Amendment 2's text rules. Statement text is never printed.
Outputs (private/): statements_erroneous.jsonl, statements_original.jsonl, conversation_key.json (evaluation-only), realisation_report.json"""
import collections, datetime, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
ET = HERE.parent / "error_types_solver"
I = Path("internal")
sys.path.insert(0, str(ET)); sys.path.insert(0, str(I / "step5c_task1_controlled_injection_100"))
import textrules as TR  # noqa: E402
from lib_c import gold_context  # noqa: E402

sel = {json.loads(x)["problem_id"]: json.loads(x) for x in open(I / "step5c_eval300_PENDING_APPROVAL" / "evaluator_only" / "selected_300.jsonl")}
edits = [json.loads(x) for x in open(ET / "evaluation_only" / "edits.jsonl")]
log = open(ET / "statement_access_log.jsonl", "a")
err, orig, key, rep = [], [], {}, collections.Counter()
for e in edits:
    pid = e["problem_id"]
    ctx = gold_context(sel[pid]["gold_problem"]); doc = ctx["rec"]["document"]
    log.write(json.dumps({"problem_id": pid, "purpose": "realise erroneous statement (no text output)", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}) + "\n")
    try:
        new, checks = TR.apply_edits(doc, e["edits"])
    except ValueError as ex:
        rep["failed:" + str(ex)] += 1; continue
    ok = new != doc and all(c.get("value_matches_model", True) for c in checks)
    if e["family"] == "DIRECTION":
        ok = ok and len(TR.DIR.findall(new)) == len(TR.DIR.findall(doc))
    elif e["family"] != "SIGN":
        ok = ok and len(TR.tokens(new)) == len(TR.tokens(doc))
    rep["ok" if ok else "check_failed"] += 1; rep[f"family:{e['family']}:{'ok' if ok else 'fail'}"] += 1
    if not ok:
        continue
    cid = "G" + hashlib.sha256(f"gen-salt|{pid}".encode()).hexdigest()[:12]
    err.append({"conv_id": cid, "statement": new}); orig.append({"conv_id": cid, "statement": doc})
    key[cid] = {"problem_id": pid, "family": e["family"], "edits": e["edits"]}
(HERE / "private" / "statements_erroneous.jsonl").write_text("".join(json.dumps(r) + "\n" for r in err))
(HERE / "private" / "statements_original.jsonl").write_text("".join(json.dumps(r) + "\n" for r in orig))
(ET / "evaluation_only" / "conversation_key.json").write_text(json.dumps(key, indent=1))
(HERE / "private" / "realisation_report.json").write_text(json.dumps(dict(rep), indent=1))
print(dict(rep), "| statements:", len(err))
