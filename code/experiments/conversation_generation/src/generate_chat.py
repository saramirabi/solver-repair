#!/usr/bin/env python3
"""Chat-format generator (v2). Same frozen prompts (prompts/*.txt, hash-checked), same three phases, same statements.

Difference from generate.py: the dialogue is sent as REAL chat messages instead of one text blob.
  client call : system = frozen client prompt with the (erroneous) statement; chat roles: Agent -> "user", Client -> "assistant"
  agent call  : system = frozen agent prompt;                               chat roles: Client -> "user", Agent -> "assistant"
So the client's "first reply must be Hello! I have a ..." rule applies once (to its first assistant turn), as in the original chat session,
and the agent sees its own earlier turns as its own. No "[Added for stateless API use]" block is needed.
Documented additions: the agent's first call gets the user message "(The conversation starts now.)"; if the last turn is the agent's own,
a user message "(Please continue.)" is appended. Phase 2 (summaries / missing information) is unchanged.
  python3 -I -B src/generate_chat.py --model gpt-4.1-mini --ids G0a0ff247fe7a --out-dir private/conv_chat_one --max-calls 80
Keys come from the environment only.
"""
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402  (reuses load_prompts and constants; generate.py is not modified)

HERE = G.HERE


def chat(messages, model, key):
    body = json.dumps({"model": model, "messages": messages}).encode()
    for attempt in range(4):
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip(), d.get("usage", {}), d.get("model")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if "insufficient_quota" in msg or "credit_balance" in msg:
                raise RuntimeError("FATAL_QUOTA: no credits")
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(2 ** attempt * 5); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
    raise RuntimeError("retries exhausted")


def chat_gemini(messages, model, key):
    """Same conversation, Gemini REST format: system -> systemInstruction, assistant -> model, user -> user; same-role neighbours are merged."""
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        role = "model" if m["role"] == "assistant" else "user"
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n\n" + m["content"]
        else:
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
    if not contents:                                   # phase-2 style single prompt
        contents = [{"role": "user", "parts": [{"text": system}]}]; system = ""
    elif contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "(The conversation starts now.)"}]})
    body = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    data = json.dumps(body).encode()
    for attempt in range(4):
        req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", data=data, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            parts = d["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip(), d.get("usageMetadata", {}), d.get("modelVersion")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if "RESOURCE_EXHAUSTED" in msg and "quota" in msg.lower() and e.code == 429 and ("billing" in msg.lower() or "limit: 0" in msg):
                raise RuntimeError("FATAL_QUOTA: no quota")
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** attempt * 5); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"unexpected Gemini response (blocked or empty): {str(d)[:200]}")
    raise RuntimeError("retries exhausted")


def chat_anthropic(messages, model, key):
    """Same conversation, Anthropic Messages format: system -> system, same-role neighbours merged, first message must be a user turn."""
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    turns = []
    for m in messages:
        if m["role"] == "system":
            continue
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1]["content"] += "\n\n" + m["content"]
        else:
            turns.append({"role": m["role"], "content": m["content"]})
    if not turns:                                      # phase-2 style single prompt
        turns = [{"role": "user", "content": system}]; system = ""
    elif turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": "(The conversation starts now.)"})
    body = {"model": model, "max_tokens": 4096, "messages": turns}   # was 1024 in the first 213 Claude conversations; raised after one conversation returned empty text
    if system:
        body["system"] = system
    data = json.dumps(body).encode()
    for attempt in range(4):
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=data, method="POST",
                                     headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            txt = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text").strip()
            if not txt:
                sys.stderr.write(f"empty text: stop_reason={d.get('stop_reason')} blocks={[b.get('type') for b in d.get('content', [])]} out_tokens={(d.get('usage') or {}).get('output_tokens')}\n")
            return txt, d.get("usage", {}), d.get("model")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if "credit balance" in msg.lower() or "credit_balance" in msg:
                raise RuntimeError("FATAL_QUOTA: no credits")
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(2 ** attempt * 5); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
    raise RuntimeError("retries exhausted")


def mock_chat(messages, model, key):
    sysm = messages[0]["content"]; n = sum(m["role"] == "assistant" for m in messages)
    if "identify any missing information" in sysm: return "Missing information: 1 - cost per unit", {}, "mock"
    if "Problem Description Summary" in sysm: return "Problem Description Summary - x", {}, "mock"
    if "Conversation Summary" in sysm: return "Conversation Summary - x", {}, "mock"
    if "OPTIGEM" in sysm.upper() and "MISSING INFORMATION" not in sysm.upper():
        return ("It was great working with you! Let me know." if n >= 3 else f"Question {n+1}?"), {}, "mock"
    if "IMPERSONATING THE BUSINESS OWNER" in sysm.upper(): return f"Answer {n+1}.", {}, "mock"
    return ("I'll go ahead and start working on your linear programming problems now." if n >= 2 else f"Missing-info question {n+1}?"), {}, "mock"


def roles(D, me):
    out = []
    for m in D:
        who, text = next(iter(m.items()))
        out.append({"role": "assistant" if who == me else "user", "content": text})
    return out


def run(conv_id, statement, P, ask, max_turns):
    D, gen, flags = [], {}, {}
    n_agent = lambda: sum("Agent" in m for m in D)
    agent_sys1 = P["p1_agent_question"].replace("{dialogue_messages}", "[given as the chat messages that follow]")
    client_sys = lambda tpl: tpl.replace("{problem_description}", statement)
    # ---- phase 1
    phase1_done = False
    while n_agent() < max_turns:
        msgs = [{"role": "system", "content": agent_sys1}, {"role": "user", "content": "(The conversation starts now.)"}] + roles(D, "Agent")
        q = ask(msgs)[0]; D.append({"Agent": q})
        if G.FAREWELL1 in q:
            phase1_done = True; break
        a = ask([{"role": "system", "content": client_sys(P["p1_client_answer"])}] + roles(D, "Client"))[0]
        D.append({"Client": a})
    flags["p1_ended_by_agent"] = phase1_done
    if not phase1_done:
        flags["turn_cap_reached"] = True
    else:
        # ---- phase 2 (unchanged)
        one = lambda tpl: ask([{"role": "system", "content": tpl}])[0]
        gen["pd_summary"] = one(P["p2_problem_summary"].replace("{problem_description}", statement))
        gen["summary"] = one(P["p2_conversation_summary"].replace("{dialogue_messages}", str(D)))
        gen["missing"] = one(P["p2_missing_information"].replace("{summary}", gen["summary"]).replace("{pd_summary}", gen["pd_summary"]))
        flags["p3_start"] = len(D)
        # ---- phase 3
        agent_sys3 = P["p3_agent_question"].replace("{missed_information}", gen["missing"])
        while n_agent() < max_turns:
            msgs = [{"role": "system", "content": agent_sys3}] + roles(D, "Agent")
            if msgs[-1]["role"] == "assistant":
                msgs.append({"role": "user", "content": "(Please continue.)"})
            q = ask(msgs)[0]; D.append({"Agent": q})
            if G.FAREWELL3 in q:
                break
            a = ask([{"role": "system", "content": client_sys(P["p3_client_answer"])}] + roles(D, "Client"))[0]
            D.append({"Client": a})
        flags["p3_ended_by_agent"] = any(G.FAREWELL3 in m.get("Agent", "") for m in D)
        if n_agent() >= max_turns and not flags["p3_ended_by_agent"]:
            flags["turn_cap_reached"] = True
    return {"conv_id": conv_id, "dialogue": D, "gen": gen, "flags": flags, "format": "chat_roles_v2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"]); ap.add_argument("--model", default="gpt-4.1-mini"); ap.add_argument("--ids", nargs="+", default=None); ap.add_argument("--ids-file", default=None); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--statements", default=str(HERE / "private" / "statements_erroneous.jsonl"))
    ap.add_argument("--out-dir", required=True); ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    P = G.load_prompts()
    rows = {r["conv_id"]: r["statement"] for r in (json.loads(x) for x in open(a.statements) if x.strip())}
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ids = a.ids or json.load(open(a.ids_file))
    n = {"c": 0}; lk = threading.Lock(); stop = threading.Event()
    if a.mock:
        raw = mock_chat; key = None; cap = 10**9
    else:
        envn = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[a.provider]
        key = os.environ.get(envn)
        if not key: sys.exit(f"set {envn} in your environment first; keys are never read from files or arguments")
        if a.max_calls <= 0: sys.exit("--max-calls is required for a real run (budget guard)")
        raw = {"openai": chat, "gemini": chat_gemini, "anthropic": chat_anthropic}[a.provider]; cap = a.max_calls

    def ask(msgs):
        if stop.is_set(): raise RuntimeError("stopped")
        with lk:
            if n["c"] >= cap: stop.set(); raise RuntimeError("call cap reached")
            n["c"] += 1
        try:
            for _ in range(3):                         # an empty reply must never become a message; ask again (counts as calls)
                out_ = raw(msgs, a.model, key)
                if out_[0].strip():
                    return out_
                with lk: n["c"] += 1
            raise RuntimeError("model returned an empty reply 3 times")
        except RuntimeError as e:
            if "FATAL_QUOTA" in str(e): stop.set()
            raise

    def one(cid):
        if (out / f"{cid}.json").exists(): return ("skip", cid)
        try:
            res = run(cid, rows[cid], P, ask, a.max_turns)
        except Exception as e:  # noqa: BLE001  a failed conversation is not saved, so a re-run retries it
            return ("fail", cid, str(e)[:120])
        res["model"] = a.model; res["provider"] = a.provider
        (out / f"{cid}.json").write_text(json.dumps(res))
        lines = [f"# {cid} ({a.provider}:{a.model}, chat-role format)", f"flags: {res['flags']}", ""]
        for m in res["dialogue"]:
            who, t = next(iter(m.items())); lines.append(f"**{who}:** {t}\n")
        (out / f"{cid}.md").write_text("\n".join(lines))
        return ("ok", cid)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, ids))
    c = {k: sum(r[0] == k for r in res) for k in ("ok", "skip", "fail")}
    print(json.dumps({"requested": len(ids), **c, "calls": n["c"], "stopped": stop.is_set(), "first_errors": [r[2] for r in res if r[0] == "fail"][:3]}))
    sys.exit(0 if c["fail"] == 0 else 1)

if __name__ == "__main__":
    main()
