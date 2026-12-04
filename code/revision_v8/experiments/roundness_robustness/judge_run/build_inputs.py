"""Builds the judge input for the roundness-matched wrong twins (post hoc, exploratory). Read-only on frozen Study 1 files; writes only here.
For each REPLACED site: take the frozen Study 1 wrong-twin case (same dialogue_so_far and agent_question), and in user_answer_to_evaluate replace the one numeric token
equal to the original injected value by the matched value (same thousands-separator style). Sites where that token is not found exactly once are reported, not forced.
Batch layout (declared before running): one batch of 100 cases = the matched wrong twins + filler clean twins of OTHER problems (frozen, unchanged inputs), shuffled
with a fixed seed, fresh case ids. Twins of the same problem never share a batch. Filler decisions are a test-retest check only."""
import glob, hashlib, json, random, re
from pathlib import Path
ROOT = Path("."); E3 = ROOT / "internal" / "step5c_eval300_PENDING_APPROVAL"; H = Path(__file__).resolve().parent
dec = {json.loads(l)["case_id"]: json.loads(l) for l in open(E3 / "claude_policy" / "claude_policy_decisions.jsonl")}; bycond = {d["condition_id"]: cid for cid, d in dec.items()}
cases = {c["case_id"]: c for f in sorted(glob.glob(str(E3 / "claude_policy" / "policy_batch_*.json"))) for c in json.load(open(f))["cases"]}
sp = {json.loads(l)["problem_id"]: json.loads(l) for l in open(E3 / "evaluator_only" / "injection_specifications_300.jsonl")}
M = [json.loads(l) for l in open(H.parent / "results" / "matched_injections.jsonl")]
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\d])")
def val(m): return float((m.group(1) + (m.group(2) or "")).replace(",", ""))
def style(new, old_tok):
    if "," in old_tok:
        ip, _, dp = new.partition("."); ip = f"{int(ip):,}"; return ip + ("." + dp if dp else "")
    return new
rows, items, report = [], [], []
for m in M:
    if m["status"] != "REPLACED": continue
    iv = sp[m["problem_id"]]["intervention_id"]; ch = sp[m["problem_id"]]["changes"][0]; cid = bycond[iv + ":INJ"]; c = cases[cid]; ans = c["user_answer_to_evaluate"]
    target = float(ch["new_ir_raw"]); hits = [x for x in NUM.finditer(ans) if abs(val(x) - target) < 1e-9]
    if len(hits) != 1: report.append(dict(problem_id=m["problem_id"], status=f"NOT_BUILT ({len(hits)} matching tokens)", answer=ans)); continue
    h = hits[0]; new_ans = ans[:h.start()] + style(m["matched"], h.group(0)) + ans[h.end():]
    items.append(dict(problem_id=m["problem_id"], original_case=cid, role="matched_wrong", case=dict(c, user_answer_to_evaluate=new_ans)))
    report.append(dict(problem_id=m["problem_id"], status="BUILT", original_answer=ans, matched_answer=new_ans))
used = {x["problem_id"] for x in items}; pids = sorted(p for p in sp if p not in used and sp[p]["intervention_id"] + ":CLEAN" in bycond)
rnd = random.Random(20271113); filler = rnd.sample(pids, 100 - len(items))
for p in filler:
    cid = bycond[sp[p]["intervention_id"] + ":CLEAN"]; items.append(dict(problem_id=p, original_case=cid, role="filler_clean_retest", case=cases[cid]))
rnd.shuffle(items)
for x in items: x["new_case_id"] = "R" + hashlib.sha256((x["original_case"] + x["role"]).encode()).hexdigest()[:10]
batch = {"cases": [dict(case_id=x["new_case_id"], dialogue_so_far=x["case"]["dialogue_so_far"], agent_question=x["case"]["agent_question"], user_answer_to_evaluate=x["case"]["user_answer_to_evaluate"]) for x in items]}
(H / "judge_input").mkdir(exist_ok=True); (H / "judge_input" / "policy_batch_R1.json").write_text(json.dumps(batch, indent=1, ensure_ascii=False))
(H / "private_key.json").write_text(json.dumps([{k: v for k, v in x.items() if k != "case"} for x in items], indent=1))
(H / "build_report.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report))
print("built", sum(r["status"] == "BUILT" for r in report), "of", len(report), "| filler", len(filler), "| batch", len(batch["cases"]))
for r in report:
    if r["status"] != "BUILT": print("  ", r["problem_id"], r["status"], r["answer"][:110])
