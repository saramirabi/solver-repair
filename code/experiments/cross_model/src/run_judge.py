#!/usr/bin/env python3
"""LIVE SIDE. Runs one questioning-agent prompt with one model over the blinded case file, one case per API call.

Keys are read ONLY from environment variables (OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY); they are never
written to disk or logs. Prompts are verified against prompts/prompt_freeze.json before any call.
Reads only inputs/cases_numeric_414.jsonl and the frozen prompt. Never reads evaluation_only/ or labels.

Examples:
  python3 -I -B src/run_judge.py --provider openai --model <exact-version> --prompt A --dry-run
  python3 -I -B src/run_judge.py --provider openai --model <exact-version> --prompt A --limit 5      # smoke test
  python3 -I -B src/run_judge.py --provider openai --model <exact-version> --prompt A --max-calls 414
"""
import argparse, hashlib, json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROMPTS = {"A": "prompt_A_baseline_v1.txt", "B": "prompt_B_robust_v1.txt"}
ENV = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def load_prompt(which):
    p = HERE / "prompts" / PROMPTS[which]
    frozen = json.loads((HERE / "prompts" / "prompt_freeze.json").read_text())["sha256"][PROMPTS[which]]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != frozen:
        sys.exit(f"prompt {PROMPTS[which]} does not match its frozen hash; refusing to run")
    text = p.read_text()
    system = text.split("=== SYSTEM ===", 1)[1].split("=== USER ===", 1)[0].strip()
    user_tpl = text.split("=== USER ===", 1)[1].strip()
    return system, user_tpl, sha


def request_for(provider, model, system, user, temperature, max_tokens):
    if provider == "openai":
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}}
        if temperature is not None:
            body["temperature"] = temperature
        return "https://api.openai.com/v1/chat/completions", {"Authorization": "Bearer {KEY}"}, body
    if provider == "anthropic":
        body = {"model": model, "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}
        if temperature is not None:
            body["temperature"] = temperature
        return "https://api.anthropic.com/v1/messages", {"x-api-key": "{KEY}", "anthropic-version": "2023-06-01"}, body
    if provider == "gemini":
        cfg = {"responseMimeType": "application/json"}
        if temperature is not None:
            cfg["temperature"] = temperature
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": cfg}
        return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", {"x-goog-api-key": "{KEY}"}, body
    raise ValueError(provider)


def extract(provider, resp):
    """Return (text, usage dict, returned model id)."""
    if provider == "openai":
        return resp["choices"][0]["message"]["content"], resp.get("usage", {}), resp.get("model")
    if provider == "anthropic":
        return "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"), resp.get("usage", {}), resp.get("model")
    if provider == "gemini":
        parts = resp["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts), resp.get("usageMetadata", {}), resp.get("modelVersion")
    raise ValueError(provider)


def parse(text, case_id):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    ok = isinstance(d, dict) and d.get("decision") in ("CLARIFY", "ACCEPT") and d.get("case_id") == case_id
    return d, ok


def call(url, headers, body, key, retries=4):
    hdr = {"Content-Type": "application/json"} | {k: v.replace("{KEY}", key) for k, v in headers.items()}
    data = json.dumps(body).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode()), None
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if "insufficient_quota" in msg or "credit_balance" in msg or "billing" in msg.lower():
                return None, f"FATAL_QUOTA HTTP {e.code}: {msg}"          # no point retrying: stop the whole run
            if e.code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                time.sleep(2 ** attempt * 5)
                continue
            return None, f"HTTP {e.code}: {msg}"
        except Exception as e:  # noqa: BLE001
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 5)
                continue
            return None, repr(e)[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=sorted(ENV))
    ap.add_argument("--model", required=True, help="exact, pinned model version")
    ap.add_argument("--prompt", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--cases", default=str(HERE / "inputs" / "cases_numeric_414.jsonl"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (smoke test)")
    ap.add_argument("--max-calls", type=int, default=0, help="hard cap on API calls in this invocation (required unless --dry-run)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-temperature", action="store_true", help="omit temperature for models that reject it")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=str(HERE / "outputs"), help="where the results file is written (default: outputs/)")
    a = ap.parse_args()
    system, user_tpl, psha = load_prompt(a.prompt)
    cases = [json.loads(x) for x in open(a.cases) if x.strip()][: a.limit]
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(a.out_dir) / f"{a.provider}__{a.model.replace('/', '_')}__prompt{a.prompt}.jsonl"
    # a case counts as done only if a previous call returned without an API error (failed calls are retried)
    done = {r["case_id"] for r in (json.loads(x) for x in out.read_text().splitlines() if x.strip()) if r.get("error") is None} if out.exists() else set()
    todo = [c for c in cases if c["case_id"] not in done]
    temp = None if a.no_temperature else a.temperature
    if a.dry_run:
        c = todo[0] if todo else cases[0]
        url, headers, body = request_for(a.provider, a.model, system, user_tpl.replace("{CASE_JSON}", json.dumps(c)), temp, a.max_tokens)
        print(json.dumps({"url": url, "headers": {k: v.replace("{KEY}", "<from env " + ENV[a.provider] + ">") for k, v in headers.items()},
                          "body_preview": json.dumps(body)[:700], "cases_total": len(cases), "already_done": len(done),
                          "would_call": len(todo), "prompt_sha256": psha, "output": str(out)}, indent=1))
        return
    key = os.environ.get(ENV[a.provider])
    if not key:
        sys.exit(f"set {ENV[a.provider]} in your environment first; keys are never read from files or arguments")
    if a.max_calls <= 0:
        sys.exit("--max-calls is required for a real run (budget guard)")
    n = 0
    with open(out, "a") as f:
        for c in todo:
            if n >= a.max_calls:
                break
            user = user_tpl.replace("{CASE_JSON}", json.dumps(c))
            url, headers, body = request_for(a.provider, a.model, system, user, temp, a.max_tokens)
            t0 = time.time()
            resp, err = call(url, headers, body, key)
            n += 1
            rec = {"case_id": c["case_id"], "provider": a.provider, "model_requested": a.model, "prompt": a.prompt, "prompt_sha256": psha,
                   "latency_s": round(time.time() - t0, 2), "error": err}
            if resp is not None:
                text, usage, ret_model = extract(a.provider, resp)
                d, ok = parse(text, c["case_id"])
                rec |= {"model_returned": ret_model, "usage": usage, "raw_text": text, "parsed": d, "valid": ok}
            if err and err.startswith("FATAL_QUOTA"):
                print("STOP: your OpenAI account has no credits. Add credits, then re-run the same command to resume.")
                break                                                      # this failed call is not written, so it is retried later
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(json.dumps({"calls_made": n, "remaining": len(todo) - n, "output": str(out)}))


if __name__ == "__main__":
    main()
