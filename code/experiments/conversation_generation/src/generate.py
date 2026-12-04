#!/usr/bin/env python3
"""Generates one conversation per erroneous problem statement with the ORIGINAL dataset prompts (prompts/*.txt, verbatim),
reproducing the original three phases:
  P1  Optigem agent <-> statement-driven client until the agent says "It was great working with you!"
  P2  problem-description summary + conversation summary -> list of missing information   (generator messages, kept apart)
  P3  agent asks about the missing information until "...start working on your linear programming problems now."
Deviations from the original (see DEVIATIONS.md): GPT instead of Gemini 1.5 Flash; no behavioural-noise turn (the only error is the injected one);
stateless calls (the original used a chat session), so a context block is appended to the client prompts and to the P3 agent prompt.

LIVE/EVALUATION: reads private/statements_erroneous.jsonl (sealed statement text; never printed). Keys come from the environment only.
  python3 -I -B src/generate.py --provider openai --model gpt-5.5 --limit 3 --max-calls 120          # smoke test
  python3 -I -B src/generate.py --provider openai --model gpt-5.5 --workers 8 --max-calls 12000       # full run (resumable)
  python3 -I -B src/generate.py --mock --limit 4                                                      # offline test, no network
"""
import argparse, hashlib, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FAREWELL1 = "It was great working with you!"
FAREWELL3 = "I'll go ahead and start working on your linear programming problems now."
MAX_TURNS = 10        # hard cap on agent turns (one turn = agent question + client answer) over the whole conversation
ENV = {"openai": "OPENAI_API_KEY"}
PROMPTS = ["p1_agent_question", "p1_client_answer", "p2_problem_summary", "p2_conversation_summary", "p2_missing_information",
           "p3_agent_question", "p3_client_answer"]
lock = threading.Lock()
STOP = threading.Event()
CALLS = {"n": 0, "cap": 0}


def load_prompts():
    frozen = json.loads((HERE / "prompts" / "prompt_freeze.json").read_text())["sha256"]
    out = {}
    for n in PROMPTS:
        t = (HERE / "prompts" / f"{n}.txt").read_text()
        if hashlib.sha256(t.encode()).hexdigest() != frozen[f"{n}.txt"]:
            sys.exit(f"prompt {n} does not match its frozen hash; refusing to run")
        out[n] = t.rstrip("\n")
    return out


def ctx_block(dialogue, question=None):
    s = "\n\n[Added for stateless API use; not part of the original prompt]\nCONVERSATION SO FAR: " + str(dialogue)
    if question:
        s += "\nTHE AGENT'S LAST QUESTION: " + question
    return s + "\nWRITE ONLY YOUR NEXT MESSAGE."


# ---------------------------------------------------------------- LLM
def llm_openai(prompt, model, key, effort):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if effort:
        body["reasoning_effort"] = effort
    data = json.dumps(body).encode()
    for attempt in range(4):
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=data, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip(), d.get("usage", {}), d.get("model")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if "insufficient_quota" in msg or "credit_balance" in msg:
                STOP.set()
                raise RuntimeError("FATAL_QUOTA: no credits")
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(2 ** attempt * 5); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
    raise RuntimeError("retries exhausted")


class Mock:
    """Offline stand-in used only to test the state machine. Returns canned text; no network."""
    def __init__(self):
        self.k = {}

    def __call__(self, prompt, *a):
        if "identify any missing information" in prompt:      # must come first: this prompt quotes the summaries
            return "Missing information: 1 - profit per unit", {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        if "CHATBOT CALLED OPTIGEM" in prompt:
            n = prompt.count("'Agent'")
            return ("It was great working with you! Let me know if you have any other optimization questions in the future." if n >= 3 else f"Question {n+1}?"), {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        if "IMPERSONATING THE BUSINESS OWNER" in prompt:
            return "We can make at most 227 units.", {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        if "Problem Description Summary" in prompt and "PROVIDE PRECISE SUMMARY" in prompt:
            return "====== Problem Description Summary ======= - Goal: x", {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        if "Conversation Summary" in prompt:
            return "====== Conversation Summary ======= - Goal: x", {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        if "identify any missing information" in prompt:
            return "Missing information: 1 - profit per unit", {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        if "IDENTIFY AND PROVIDE MISSING INFORMATION" in prompt:
            n = prompt.count("'Agent'")
            return ("Thanks for your time, I'll go ahead and start working on your linear programming problems now." if n >= 6 else "To help set up, what is the profit per unit?"), {"prompt_tokens": 10, "completion_tokens": 5}, "mock"
        return "ok", {"prompt_tokens": 1, "completion_tokens": 1}, "mock"


# ---------------------------------------------------------------- one conversation
def run_conversation(conv_id, statement, P, ask, ckpt_dir, ask_agent=None):
    ask_agent = ask_agent or ask
    path = ckpt_dir / f"{conv_id}.json"
    st = json.loads(path.read_text()) if path.exists() else {"conv_id": conv_id, "phase": 1, "dialogue": [], "gen": {}, "usage": [], "done": False, "flags": {}, "n_calls": 0}
    if st.get("done"):
        return st

    def call(prompt, role="client"):
        if STOP.is_set():
            raise RuntimeError("stopped")
        with lock:
            if CALLS["n"] >= CALLS["cap"]:
                STOP.set(); raise RuntimeError("call cap reached")
            CALLS["n"] += 1
        text, usage, model = (ask_agent if role == "agent" else ask)(prompt)
        st["usage"].append({"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                            "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), "role": role}); st["model"] = model; st["n_calls"] += 1
        return text

    def save():
        path.write_text(json.dumps(st))

    D = st["dialogue"]
    try:
        # ---- P1
        while st["phase"] == 1:
            n_agent = sum(1 for m in D if "Agent" in m)
            if n_agent >= MAX_TURNS:
                st["flags"]["turn_cap_reached"] = True; st["phase"] = 4; save(); break
            if not D or "Client" in D[-1]:
                q = call(P["p1_agent_question"].replace("{dialogue_messages}", str(D)), "agent")
                D.append({"Agent": q}); save()
                if FAREWELL1 in q:
                    st["phase"] = 2; save(); break
            a = call(P["p1_client_answer"].replace("{problem_description}", statement) + ctx_block(D, D[-1]["Agent"]))
            D.append({"Client": a}); save()
        # ---- P2
        if st["phase"] == 2:
            g = st["gen"]
            if "pd_summary" not in g:
                g["pd_summary"] = call(P["p2_problem_summary"].replace("{problem_description}", statement)); save()
            if "summary" not in g:
                g["summary"] = call(P["p2_conversation_summary"].replace("{dialogue_messages}", str(D))); save()
            if "missing" not in g:
                g["missing"] = call(P["p2_missing_information"].replace("{summary}", g["summary"]).replace("{pd_summary}", g["pd_summary"])); save()
            st["phase"] = 3; save()
        # ---- P3
        n3 = 0
        while st["phase"] == 3:
            st["flags"].setdefault("p3_start", len(D))
            if sum(1 for m in D if "Agent" in m) >= MAX_TURNS:
                st["flags"]["turn_cap_reached"] = True; break
            if "Client" in D[-1]:
                q = call(P["p3_agent_question"].replace("{missed_information}", st["gen"]["missing"]) + ctx_block(D), "agent")
                D.append({"Agent": q}); save()
                if FAREWELL3 in q:
                    break
            a = call(P["p3_client_answer"].replace("{problem_description}", statement) + ctx_block(D, D[-1]["Agent"]))
            D.append({"Client": a}); save()
        st["flags"]["p1_ended_by_agent"] = any(FAREWELL1 in m.get("Agent", "") for m in D)
        st["flags"]["p3_ended_by_agent"] = any(FAREWELL3 in m.get("Agent", "") for m in D)
        st["done"] = True; save()
    except RuntimeError as e:
        st["error"] = str(e)[:200]; save()
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai"); ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--statements", default=str(HERE / "private" / "statements_erroneous.jsonl"))
    ap.add_argument("--out-dir", default=str(HERE / "private" / "conversations_raw"))
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--mock", action="store_true"); ap.add_argument("--agent-model", default=None, help="model for the questioning agent (default: same as --model)")
    a = ap.parse_args()
    P = load_prompts()
    global MAX_TURNS
    MAX_TURNS = a.max_turns
    rows = [json.loads(x) for x in open(a.statements) if x.strip()][: a.limit]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mock:
        ask = Mock(); ask_agent = None; CALLS["cap"] = 10**9
    else:
        key = os.environ.get(ENV[a.provider])
        if not key:
            sys.exit(f"set {ENV[a.provider]} in your environment first; keys are never read from files or arguments")
        if a.max_calls <= 0:
            sys.exit("--max-calls is required for a real run (budget guard)")
        CALLS["cap"] = a.max_calls
        ask = lambda prompt: llm_openai(prompt, a.model, key, a.reasoning_effort)
        ask_agent = (lambda prompt: llm_openai(prompt, a.agent_model, key, a.reasoning_effort)) if a.agent_model else None
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(lambda r: run_conversation(r["conv_id"], r["statement"], P, ask, out, ask_agent), rows))
    done = sum(r.get("done", False) and "error" not in r for r in res)
    print(json.dumps({"conversations": len(rows), "completed": done, "calls_made": CALLS["n"], "seconds": round(time.time() - t0),
                      "stopped_early": STOP.is_set(), "errors": sorted({r["error"] for r in res if r.get("error")})[:3]}))


if __name__ == "__main__":
    main()
