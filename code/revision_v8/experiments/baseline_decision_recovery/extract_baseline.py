"""Phase 1, API step: extract the optimization model from every BASELINE-agent dialogue with the SAME frozen extraction prompt, parser and extractor model that were used
for the policy-run dialogues (gpt-5.5 for GPT dialogues, gemini-3.5-flash for Gemini, claude-sonnet-5-5 for Claude). Output goes to extractions/<Model>/ (new files; the existing
policy-run extractions under private/ are never touched). The extractor sees the dialogue only. Key from the environment only; never logged. Resumable. --dry-run: no network."""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
CG = Path("experiments/conversation_generation"); sys.path.insert(0, str(CG / "src"))
import extract_model as XM, generate_chat as GC   # noqa: E402
HERE = Path(__file__).resolve().parent
CFG = {"GPT": dict(provider="openai", model="gpt-5.5", env="OPENAI_API_KEY", src="GPT_output", fn=GC.chat), "Gemini": dict(provider="gemini", model="gemini-3.5-flash", env="GEMINI_API_KEY", src="Gemini_output", fn=GC.chat_gemini),
       "Claude": dict(provider="anthropic", model="claude-sonnet-5-5", env="ANTHROPIC_API_KEY", src="Claude_output", fn=GC.chat_anthropic)}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dialogues", required=True, choices=list(CFG)); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--max-calls", type=int, default=260); a = ap.parse_args()
    c = CFG[a.dialogues]; system, user_tpl = XM.load_prompt(); ids = [i for i in json.load(open(CG / "private" / "ids_all_214.json")) if (CG / "private" / c["src"] / f"{i}.json").exists()]; out = HERE / "extractions" / a.dialogues; out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (out / f"{i}.json").exists()]
    if a.dry_run:
        ch = sum(len(system) + len(user_tpl) + len(XM.dialogue_text(json.load(open(CG / "private" / c["src"] / f"{i}.json"))["dialogue"])) for i in ids)
        print(json.dumps(dict(dialogues=a.dialogues, extractor=c["model"], baseline_dialogues=len(ids), already_done=len(ids) - len(todo), calls=len(todo), input_chars=ch, approx_input_tokens=ch // 4), indent=1)); return
    key = os.environ.get(c["env"])
    if not key: sys.exit(f"set {c['env']} in your environment first; keys are never read from files or arguments")
    (HERE / "extractions" / f"config_{a.dialogues}.json").write_text(json.dumps(dict(dialogue_source=c["src"], extractor_provider=c["provider"], extractor_model=c["model"], prompt="frozen extraction prompt (extract_model.load_prompt)", started=time.strftime("%Y-%m-%dT%H:%M:%S"), n=len(ids)), indent=1))
    lock = threading.Lock(); n = {"c": 0, "stop": False}
    def one(cid):
        if n["stop"]: return "stopped"
        with lock:
            if n["c"] >= a.max_calls: return "cap"
            n["c"] += 1
        d = json.load(open(CG / "private" / c["src"] / f"{cid}.json"))["dialogue"]; msgs = [{"role": "system", "content": system}, {"role": "user", "content": user_tpl.replace("{DIALOGUE}", XM.dialogue_text(d))}]; text = ""
        try:
            for _ in range(3):
                text = c["fn"](msgs, c["model"], key)[0]
                if text.strip(): break
        except Exception as e:  # noqa: BLE001
            if "401" in str(e) or "FATAL_QUOTA" in str(e): n["stop"] = True
            return f"fail: {str(e)[:80]}"
        (out / f"{cid}.json").write_text(json.dumps({"conv_id": cid, "model": c["model"], "provider": c["provider"], "arm": "baseline", "raw": text, "parsed": XM.parse(text)})); return "ok"
    with ThreadPoolExecutor(a.workers) as ex: res = list(ex.map(one, todo))
    done = sum((out / f"{i}.json").exists() for i in ids); print(json.dumps(dict(done=done, of=len(ids), ok=res.count("ok"), other=[r for r in res if r != "ok"][:3]))); print("Done." if done == len(ids) else "NOT FINISHED: re-run the same command to resume")
if __name__ == "__main__":
    main()
