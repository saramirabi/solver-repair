#!/usr/bin/env python3
"""Step 1 of the 'verify what matters' plan: extract the LP the CLIENT described from a conversation (dialogue only; no statement, no labels).
Uses the frozen prompt prompts_v2/extract_lp_v1.txt. Output: private/extraction_<model>/<id>.json with the raw reply and the parsed JSON.
  python3 -I -B src/extract_model.py --model gpt-5.5 --ids-file private/ids_missed30.json --src PromptB_openai_output_b2_open_once --max-calls 40
Keys come from the environment only (OPENAI_API_KEY)."""
import argparse, hashlib, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G          # noqa: E402
import generate_chat as GC    # noqa: E402
HERE = G.HERE


def load_prompt():
    raw = (HERE / "prompts_v2" / "extract_lp_v1.txt").read_bytes()
    fr = json.loads((HERE / "prompts_v2" / "prompt_freeze.json").read_text())["sha256"]["extract_lp_v1.txt"]
    if hashlib.sha256(raw).hexdigest() != fr:
        sys.exit("extract_lp_v1.txt does not match its frozen hash; refusing to run")
    t = raw.decode()
    return t.split("=== SYSTEM ===", 1)[1].split("=== USER ===", 1)[0].strip(), t.split("=== USER ===", 1)[1].strip()


def dialogue_text(d):
    return "\n".join(f"{next(iter(m))}: {next(iter(m.values()))}" for m in d)


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"]); ap.add_argument("--model", default="gpt-5.5"); ap.add_argument("--ids-file", required=True)
    ap.add_argument("--src", required=True, help="folder under private/ holding the conversations"); ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    envn = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[a.provider]
    key = os.environ.get(envn)
    if not key: sys.exit(f"set {envn} in your environment first; keys are never read from files or arguments")
    call = {"openai": GC.chat, "gemini": GC.chat_gemini, "anthropic": GC.chat_anthropic}[a.provider]
    if a.max_calls <= 0: sys.exit("--max-calls is required (budget guard)")
    system, user_tpl = load_prompt(); ids = json.load(open(a.ids_file))
    out = HERE / "private" / f"extraction_{a.model}"; out.mkdir(parents=True, exist_ok=True)
    n = {"c": 0}

    def one(cid):
        p = out / f"{cid}.json"
        if p.exists(): return "skip"
        if n["c"] >= a.max_calls: return "cap"
        n["c"] += 1
        d = json.load(open(HERE / "private" / a.src / f"{cid}.json"))["dialogue"]
        try:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user_tpl.replace("{DIALOGUE}", dialogue_text(d))}]
            text = ""
            for _ in range(3):                                   # an empty reply is asked again
                text = call(msgs, a.model, key)[0]
                if text.strip(): break
        except Exception as e:  # noqa: BLE001
            return f"fail: {str(e)[:100]}"
        p.write_text(json.dumps({"conv_id": cid, "model": a.model, "provider": a.provider, "raw": text, "parsed": parse(text)}))
        return "ok"
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, ids))
    print(json.dumps({"requested": len(ids), "ok": res.count("ok"), "skip": res.count("skip"), "other": [r for r in res if r not in ("ok", "skip")][:3], "calls": n["c"]}))


if __name__ == "__main__":
    main()
