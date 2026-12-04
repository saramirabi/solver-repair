"""Phase 4: cross-model evaluation of the frozen Prompt B2 judge on FROZEN target answers (dialogue histories fixed; no dialogue is regenerated).
For every generated matched pair of each dialogue source (GPT, Gemini, Claude policy-arm controls) the judge input at the target answer is rebuilt for the erroneous side
(from the frozen erroneous dialogue) and taken verbatim from the stored input for the clean side; both are sent ONCE to the judge model given by --judge.
The judge sees only case_id, dialogue_so_far, agent_question, user_answer_to_evaluate (same keys as in the original runs): no statement, gold model, injection metadata, label,
counterpart answer or later turn. Key from the environment only; never logged. Resumable (one JSON line per call). --dry-run counts calls and characters without any network access."""
import argparse, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
CG = Path("experiments/conversation_generation"); sys.path.insert(0, str(CG / "src"))
import generate_chat as GC, generate_chat_B as GB   # noqa: E402
HERE = Path(__file__).resolve().parent; S2 = CG / "results" / "study2"
SRC = {"gpt": "PromptB_openai_output_b2_open_once", "gemini": "PromptB_gemini_output_b2_open_once", "claude": "PromptB_claude_output_b2_open_once"}
JUDGE = {"openai": dict(model="gpt-4.1-mini", env="OPENAI_API_KEY", fn=GC.chat), "gemini": dict(model="gemini-3.1-flash-lite", env="GEMINI_API_KEY", fn=GC.chat_gemini), "anthropic": dict(model="claude-haiku-5-5", env="ANTHROPIC_API_KEY", fn=GC.chat_anthropic)}
KEYS = {"case_id", "dialogue_so_far", "agent_question", "user_answer_to_evaluate"}

def items(PB_user):
    out = []
    for src, base_dir in SRC.items():
        for m in map(json.loads, open(S2 / f"{src}_promptb_clean" / "pairing_manifest.jsonl")):
            if not str(m.get("generation_status", "")).startswith("OK"): continue
            cid = m["original_conversation_id"]; mi = m["target_message_index"]; base = json.load(open(CG / "private" / base_dir / f"{cid}.json")); rec = json.load(open(S2 / f"{src}_promptb_clean" / "conversations" / f"{cid}.json"))
            na = sum("Agent" in x for x in base["dialogue"][:mi]); err = PB_user.replace("{CASE_JSON}", GB.case_json(cid, na, base["dialogue"][:mi + 1]))
            cl = [x["judge_input"] for x in rec["judge_inputs"] if x["after_agent_turn"] == na]
            if not cl: continue
            for side, text in (("erroneous", err), ("clean", cl[0])):
                body = json.loads(text[text.find('{"case_id"'):text.rfind("}") + 1]); assert set(body) == KEYS, (cid, set(body))
                out.append(dict(source=src, conv_id=cid, problem_id=m["problem_id"], family=m["family"], label=m["evaluator_label"], validation_status=m["validation_status"], failed_checks=m.get("failed_checks") or [], side=side, after_agent_turn=na, judge_input=text))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--judge", required=True, choices=list(JUDGE)); ap.add_argument("--model", default=None); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--rate", type=float, default=4.0); ap.add_argument("--max-calls", type=int, default=1000); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    PB_sys, PB_user, psha = GB.load_prompt_B("B2"); J = JUDGE[a.judge]; model = a.model or J["model"]; its = items(PB_user)[: a.limit]
    if a.dry_run:
        ch = sum(len(PB_sys) + len(x["judge_input"]) for x in its); print(json.dumps(dict(judge=a.judge, model=model, calls=len(its), pairs=len(its) // 2, by_source={s: sum(x["source"] == s for x in its) for s in SRC}, input_chars=ch, approx_input_tokens=ch // 4, prompt_b2_sha256=psha), indent=1)); return
    key = os.environ.get(J["env"])
    if not key: sys.exit(f"set {J['env']} in your environment first; keys are never read from files or arguments")
    out = HERE / "outputs" / f"judge_{a.judge}.jsonl"; out.parent.mkdir(exist_ok=True); done = {(r["source"], r["conv_id"], r["side"]) for r in map(json.loads, open(out))} if out.exists() else set()
    todo = [x for x in its if (x["source"], x["conv_id"], x["side"]) not in done]; print(f"{len(done)} done, {len(todo)} to do (cap {a.max_calls})", flush=True)
    (HERE / "outputs" / f"config_{a.judge}.json").write_text(json.dumps(dict(judge_provider=a.judge, judge_model=model, prompt="B2 (prompts_v2/prompt_B2_aligned_v1.txt)", prompt_sha256=psha, temperature="API default (not set), as in the original policy runs", started=time.strftime("%Y-%m-%dT%H:%M:%S"), n_items=len(its)), indent=1))
    lock = threading.Lock(); st = dict(calls=0, last=0.0, stop=False)
    def one(x):
        if st["stop"]: return
        for attempt in range(4):
            with lock:
                if st["calls"] >= a.max_calls: st["stop"] = True; return
                wait = max(0.0, st["last"] + 1.0 / a.rate - time.time()); st["last"] = time.time() + wait; st["calls"] += 1
            time.sleep(wait)
            try:
                reply = J["fn"]([{"role": "system", "content": PB_sys}, {"role": "user", "content": x["judge_input"]}], model, key); d = GB.parse(reply[0])
                r = {k: v for k, v in x.items() if k != "judge_input"}; r.update(judge=a.judge, judge_model=model, decision=d["decision"] if d else "PARSE_ERROR", confidence=(d or {}).get("confidence"), rationale=(d or {}).get("rationale"), input_sha256=hashlib.sha256(x["judge_input"].encode()).hexdigest(), t=time.strftime("%Y-%m-%dT%H:%M:%S"))
                with lock, open(out, "a") as fh: fh.write(json.dumps(r) + "\n")
                return
            except Exception as e:  # noqa: BLE001
                if "FATAL_QUOTA" in str(e) or "401" in str(e): st["stop"] = True; print("stopping:", str(e)[:100], flush=True); return
                time.sleep(2 ** attempt)
        with lock, open(HERE / "outputs" / f"failed_{a.judge}.jsonl", "a") as fh: fh.write(json.dumps(dict(source=x["source"], conv_id=x["conv_id"], side=x["side"])) + "\n")
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, todo))
    n = sum(1 for _ in open(out)) if out.exists() else 0; print(f"{n}/{len(its)} judged" + ("" if n == len(its) else "  NOT FINISHED: re-run the same command to resume"))
if __name__ == "__main__":
    main()
