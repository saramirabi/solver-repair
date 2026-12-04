#!/usr/bin/env python3
"""Chat-format generator with the clarification policy of cross_model Prompt B (robust v1) driving the questioning agent.

Same statements, same frozen Optigem prompts, same client, same phases and 10-turn cap as generate_chat.py. One addition:
after EVERY client answer, the frozen Prompt B (cross_model/prompts/prompt_B_robust_v1.txt, hash-checked, used verbatim) judges the
answer (CLARIFY / ACCEPT) from the dialogue only. On CLARIFY, the agent's next message gets one extra block appended to its system prompt:
the module's rationale, triggered checks and numbers plus the instruction to ask ONE specific confirmation question without proposing a value.
On ACCEPT the agent also receives the verdict (accepted; do not re-confirm; continue with the next new question) - v2: the output of Prompt B is fed to the agent every turn. Prompt B never sees the statement or any label.
Judge model = generator model unless --judge-model is given (same provider). Every decision is stored in "policy_log".
  python3 -I -B src/generate_chat_B.py --provider openai --model gpt-4.1-mini --ids G00490a86d10d --out-dir private/PromptB_gpt_output --max-calls 120
Keys come from the environment only.
"""
import argparse, hashlib, json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G          # noqa: E402
import generate_chat as GC    # noqa: E402

HERE = G.HERE
PB = HERE.parent / "cross_model" / "prompts"


def load_prompt_B(which="B"):
    if which == "B2":
        frozen = json.loads((HERE / "prompts_v2" / "prompt_freeze.json").read_text())["sha256"]["prompt_B2_aligned_v1.txt"]
        raw = (HERE / "prompts_v2" / "prompt_B2_aligned_v1.txt").read_bytes()
    else:
        frozen = json.loads((PB / "prompt_freeze.json").read_text())["sha256"]["prompt_B_robust_v1.txt"]
        raw = (PB / "prompt_B_robust_v1.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != frozen:
        sys.exit("Prompt B does not match its frozen hash; refusing to run")
    text = raw.decode()
    system = text.split("=== SYSTEM ===", 1)[1].split("=== USER ===", 1)[0].strip()
    user_tpl = text.split("=== USER ===", 1)[1].strip()
    return system, user_tpl, frozen


def case_json(cid, turn, D):
    """Same fields as cross_model cases: dialogue_so_far, agent_question, user_answer_to_evaluate."""
    pairs, cur = [], {}
    for m in D[:-2]:
        who, t = next(iter(m.items()))
        if who == "Agent":
            cur = {"agent": t}
        else:
            cur["user"] = t; pairs.append(cur); cur = {}
    if cur:
        pairs.append(cur)
    return json.dumps({"case_id": f"{cid}_t{turn}", "dialogue_so_far": str(pairs), "agent_question": D[-2]["Agent"] if len(D) >= 2 and "Agent" in D[-2] else "",
                       "user_answer_to_evaluate": D[-1]["Client"]})


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    return d if isinstance(d, dict) and d.get("decision") in ("CLARIFY", "ACCEPT") else None


def feed_block(d):
    """Prompt B's output is fed to the agent after EVERY answer: ACCEPT -> continue; CLARIFY -> one specific confirmation question."""
    head = "\n\n[Clarification module - added by the experiment]\n"
    why = str(d.get("rationale", "")).strip()
    if d["decision"] == "CLARIFY":
        checks = [k for k, v in (d.get("checks") or {}).items() if v is True]
        nums = "; ".join(f"{x.get('value')} ({x.get('role')}, {x.get('unit')})" for x in (d.get("numbers") or []) if isinstance(x, dict))
        return (head + "A separate module reviewed the user's last answer and decided it needs CONFIRMATION. Reason: " + why +
                (f"\nChecks triggered: {', '.join(checks)}." if checks else "") + (f"\nNumbers it looked at: {nums}." if nums else "") +
                "\nIn this message, ask the user ONE specific question that confirms exactly that information (name the quantity and the value the user gave). "
                "Do not state or suggest what the correct value is, and do not mention this module. Ask the next new question only after the user has answered.")
    return (head + "A separate module reviewed the user's last answer and ACCEPTED it: " + why +
            "\nDo not ask the user to re-confirm it. Continue with your next new question as usual.")


def issue_keys(d):
    """Identity of what a CLARIFY is about: the goal direction (one issue per conversation), or (check, numbers) for value checks."""
    trig = [k for k, v in (d.get("checks") or {}).items() if v is True]
    vals = tuple(sorted(str(x.get("value")) for x in (d.get("numbers") or []) if isinstance(x, dict)))
    keys = {"goal_direction" if k == "goal_direction_conflict" else (k, vals) for k in trig}
    return keys or {("unspecified", vals)}


def run(conv_id, statement, P, ask, ask_judge, PB_sys, PB_user, max_turns, once=False):
    D, gen, flags, log = [], {}, {}, []
    asked = set()                                      # issues the agent has already asked about (--clarify-once)
    n_agent = lambda: sum("Agent" in m for m in D)
    agent_sys1 = P["p1_agent_question"].replace("{dialogue_messages}", "[given as the chat messages that follow]")
    client_sys = lambda tpl: tpl.replace("{problem_description}", statement)

    def policy():
        if not D or "Client" not in D[-1]:
            return ""
        txt = ask_judge([{"role": "system", "content": PB_sys}, {"role": "user", "content": PB_user.replace("{CASE_JSON}", case_json(conv_id, n_agent(), D))}])[0]
        d = parse(txt)
        suppressed = False
        if once and d and d["decision"] == "CLARIFY":
            keys = issue_keys(d)
            if keys <= asked:                           # nothing new: this was already asked and answered -> do not ask again
                suppressed = True
                d = {**d, "decision": "ACCEPT", "rationale": "The user was already asked about this and has answered; do not ask about it again."}
            else:
                asked.update(keys)
        log.append({"after_agent_turn": n_agent(), "decision": ("CLARIFY_SUPPRESSED(repeat)" if suppressed else d["decision"]) if d else "PARSE_ERROR(treated as ACCEPT)",
                    "confidence": (d or {}).get("confidence"), "rationale": (d or {}).get("rationale")})
        return feed_block(d) if d else ""

    phase1_done = False
    while n_agent() < max_turns:
        extra = policy()
        msgs = [{"role": "system", "content": agent_sys1 + extra}, {"role": "user", "content": "(The conversation starts now.)"}] + GC.roles(D, "Agent")
        q = ask(msgs)[0]; D.append({"Agent": q})
        if G.FAREWELL1 in q:
            phase1_done = True; break
        D.append({"Client": ask([{"role": "system", "content": client_sys(P["p1_client_answer"])}] + GC.roles(D, "Client"))[0]})
    flags["p1_ended_by_agent"] = phase1_done
    if not phase1_done:
        flags["turn_cap_reached"] = True
    else:
        one = lambda tpl: ask([{"role": "system", "content": tpl}])[0]
        gen["pd_summary"] = one(P["p2_problem_summary"].replace("{problem_description}", statement))
        gen["summary"] = one(P["p2_conversation_summary"].replace("{dialogue_messages}", str(D)))
        gen["missing"] = one(P["p2_missing_information"].replace("{summary}", gen["summary"]).replace("{pd_summary}", gen["pd_summary"]))
        flags["p3_start"] = len(D)
        agent_sys3 = P["p3_agent_question"].replace("{missed_information}", gen["missing"])
        while n_agent() < max_turns:
            extra = policy()
            msgs = [{"role": "system", "content": agent_sys3 + extra}] + GC.roles(D, "Agent")
            if msgs[-1]["role"] == "assistant":
                msgs.append({"role": "user", "content": "(Please continue.)"})
            q = ask(msgs)[0]; D.append({"Agent": q})
            if G.FAREWELL3 in q:
                break
            D.append({"Client": ask([{"role": "system", "content": client_sys(P["p3_client_answer"])}] + GC.roles(D, "Client"))[0]})
        flags["p3_ended_by_agent"] = any(G.FAREWELL3 in m.get("Agent", "") for m in D)
        if n_agent() >= max_turns and not flags["p3_ended_by_agent"]:
            flags["turn_cap_reached"] = True
    flags["clarify_decisions"] = sum(x["decision"] == "CLARIFY" for x in log); flags["clarify_suppressed"] = sum(x["decision"].startswith("CLARIFY_SUPPRESSED") for x in log)
    return {"conv_id": conv_id, "dialogue": D, "gen": gen, "flags": flags, "policy_log": log, "format": "chat_roles_v2_promptB"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"]); ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--judge-model", default=None); ap.add_argument("--ids", nargs="+", default=None); ap.add_argument("--ids-file", default=None)
    ap.add_argument("--statements", default=str(HERE / "private" / "statements_erroneous.jsonl"))
    ap.add_argument("--out-dir", required=True); ap.add_argument("--max-turns", type=int, default=10); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--policy-prompt", default="B", choices=["B", "B2"], help="B = cross_model Prompt B (verbatim); B2 = prompts_v2/prompt_B2_aligned_v1.txt (extended to the five error families)")
    ap.add_argument("--clarify-once", action="store_true", help="ask about each flagged issue only once; repeated CLARIFY on the same issue is treated as ACCEPT")
    ap.add_argument("--client-open", action="store_true", help="use prompts_v2/p1_client_answer_open.txt (client answers openly after its first message)")
    a = ap.parse_args()
    P = G.load_prompts(); PB_sys, PB_user, psha = load_prompt_B(a.policy_prompt)
    if a.client_open:
        fr = json.loads((HERE / "prompts_v2" / "prompt_freeze.json").read_text())["sha256"]["p1_client_answer_open.txt"]
        t = (HERE / "prompts_v2" / "p1_client_answer_open.txt").read_text()
        if hashlib.sha256(t.encode()).hexdigest() != fr:
            sys.exit("prompts_v2/p1_client_answer_open.txt does not match its frozen hash; refusing to run")
        P["p1_client_answer"] = t.rstrip("\n")
    rows = {r["conv_id"]: r["statement"] for r in (json.loads(x) for x in open(a.statements) if x.strip())}
    ids = a.ids or json.load(open(a.ids_file))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    n = {"c": 0}; lk = threading.Lock(); stop = threading.Event()
    if a.mock:
        def raw(msgs, model, key):
            if "clarification module of a dialogue agent" in msgs[0]["content"]:
                bad = len(msgs[-1]["content"]) % 2
                return json.dumps({"case_id": "x", "decision": "CLARIFY" if bad else "ACCEPT", "confidence": "LOW", "rationale": "mock reason"}), {}, "mock"
            return GC.mock_chat(msgs, model, key)
        key = None; cap = 10**9
    else:
        envn = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[a.provider]
        key = os.environ.get(envn)
        if not key: sys.exit(f"set {envn} in your environment first; keys are never read from files or arguments")
        if a.max_calls <= 0: sys.exit("--max-calls is required for a real run (budget guard)")
        raw = {"openai": GC.chat, "gemini": GC.chat_gemini, "anthropic": GC.chat_anthropic}[a.provider]; cap = a.max_calls

    def make_ask(model):
        def ask(msgs):
            if stop.is_set(): raise RuntimeError("stopped")
            with lk:
                if n["c"] >= cap: stop.set(); raise RuntimeError("call cap reached")
                n["c"] += 1
            try:
                for _ in range(3):
                    o = raw(msgs, model, key)
                    if o[0].strip(): return o
                    with lk: n["c"] += 1
                raise RuntimeError("model returned an empty reply 3 times")
            except RuntimeError as e:
                if "FATAL_QUOTA" in str(e): stop.set()
                raise
        return ask
    ask = make_ask(a.model); ask_judge = make_ask(a.judge_model or a.model)

    def one(cid):
        if (out / f"{cid}.json").exists(): return ("skip", cid)
        try:
            res = run(cid, rows[cid], P, ask, ask_judge, PB_sys, PB_user, a.max_turns, a.clarify_once)
        except Exception as e:  # noqa: BLE001
            return ("fail", cid, str(e)[:120])
        res.update({"model": a.model, "judge_model": a.judge_model or a.model, "provider": a.provider, "prompt_B_sha256": psha, "policy_prompt": a.policy_prompt, "clarify_once": a.clarify_once, "client_prompt": "p1_client_answer_open" if a.client_open else "p1_client_answer"})
        (out / f"{cid}.json").write_text(json.dumps(res))
        lines = [f"# {cid} ({a.provider}:{a.model}, chat-role format, questioning agent driven by Prompt B)", f"flags: {res['flags']}", ""]
        decisions = {x["after_agent_turn"]: x for x in res["policy_log"]}; k = 0
        for m in res["dialogue"]:
            who, t = next(iter(m.items()))
            if who == "Agent":
                k += 1; d = decisions.get(k - 1)
                if d: lines.append(f"> Prompt B after the previous answer: **{d['decision']}** ({d['confidence']}) - {d['rationale']}\n")
            lines.append(f"**{who}:** {t}\n")
        (out / f"{cid}.md").write_text("\n".join(lines))
        return ("ok", cid)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, ids))
    c = {k: sum(r[0] == k for r in res) for k in ("ok", "skip", "fail")}
    print(json.dumps({"requested": len(ids), **c, "calls": n["c"], "stopped": stop.is_set(), "first_errors": [r[2] for r in res if r[0] == "fail"][:3]}))
    sys.exit(0 if c["fail"] == 0 else 1)


if __name__ == "__main__":
    main()
