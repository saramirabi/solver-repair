#!/usr/bin/env python3
"""Matched error-free GPT BASELINE control for Study 2. Original questioning agent only (frozen Optigem prompts); no Prompt 2 / Prompt B / judge / policy.
Subcommands (no API call except `generate` without --mock):
  match     inspect an existing erroneous baseline conversation, locate the target turn, build the corrected answer, check prefix cleanliness  (dry run)
  generate  copy the prefix, insert the corrected answer, resume the ORIGINAL baseline agent with the ORIGINAL statement for the client (needs OPENAI_API_KEY unless --mock)
  validate  deterministic checks on a generated conversation against its erroneous counterpart
  selftest  unit tests of the answer-inversion rules on synthetic text (all five families)
Reads (never writes) private/GPT_output, private/conv_chat_one_labels, private/statements_*.jsonl, error_types_solver key. Writes only under private/clean_matched_gpt/."""
import argparse, copy, hashlib, json, os, re, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G          # noqa: E402  (frozen prompt loader, farewell constants)
import generate_chat as GC    # noqa: E402  (chat transport and role mapping of the baseline generator)
ET = HERE.parent / "error_types_solver"; sys.path.insert(0, str(ET)); import textrules as TR  # noqa: E402
KEY = json.load(open(ET / "evaluation_only" / "conversation_key.json"))
OUT = HERE / "private" / "clean_matched_gpt"; BASE_DIR = HERE / "private" / "GPT_output"; LAB = HERE / "private" / "conv_chat_one_labels" / "error_turn_labels.jsonl"
NUM = re.compile(r"(?<![\w.])(?P<neg>[-−]\s?)?(?P<cur>\$)?(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?)(?P<pct>\s?%)?")      # a trailing period or comma is never part of the number
DIRW = re.compile(r"\b(?P<stem>minimi|maximi)(?P<suf>[sz]\w*)", re.I)
def f(x):
    try: return float(str(x).replace(",", "").replace("$", "").rstrip("%").rstrip("."))                  # a sentence-final period is not part of the number
    except ValueError: return None
def statements(cid):
    g = lambda p: {r["conv_id"]: r["statement"] for r in (json.loads(x) for x in open(HERE / "private" / p) if x.strip())}[cid]
    return g("statements_original.jsonl"), g("statements_erroneous.jsonl")
# ------------------------------------------------------------------ family rules
def inj_candidates(e):
    """Textual values that can represent the injected number: new_raw itself, and new_raw x 100 when the original was a percentage stored as a fraction (5.5% /100 -> 0.00055 is written 0.055%)."""
    nv = f(e["new_raw"]); c = {nv}
    if str(e["old_raw"]).endswith("%") and not str(e["new_raw"]).endswith("%"): c.add(round(nv * 100, 10))
    return c
def states_injected(text, fam, edits):
    """True if `text` states the injected (erroneous) information."""
    e = edits
    if fam == "DIRECTION":
        inj = "minimi" if e[0]["new_raw"].lower().startswith("min") else "maximi"; return any(m.group("stem").lower() == inj for m in DIRW.finditer(text))
    if fam == "SIGN":
        v = f(e[0]["old_raw"]); return any((m.group("neg") or re.search(r"negative\s*$", text[:m.start()], re.I)) and f(m.group("num")) == v for m in NUM.finditer(text))
    toks = [(m, f(m.group("num")), bool(m.group("pct"))) for m in NUM.finditer(text)]
    if fam in ("NUMERIC", "UNIT_SCALE"):
        cands = inj_candidates(e[0]); pct = str(e[0]["new_raw"]).endswith("%"); return any(v is not None and (any(abs(v - c) < 1e-9 for c in cands) or (pct and abs(v / 100 - f(e[0]["new_raw"])) < 1e-9)) for _, v, _ in toks)
    if fam == "SWAP":
        va, vb = f(e[0]["old_raw"]), f(e[1]["old_raw"]); names = e[0].get("names")
        if not names: vs = [v for _, v, _ in toks]; return va in vs and vb in vs         # items unknown (limit swap): presence only, ambiguous
        return swap_state(text, names, va, vb) == "injected"
    return False
STOPW = {"the", "a", "of", "and", "per", "each", "unit", "units"}
def _nwords(name): return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOPW]
def _npos(sent, name): s = sent.lower(); return [m.start() for w in _nwords(name) for m in re.finditer(r"\b" + re.escape(w), s)]
def swap_state(text, names, va, vb):
    """Pairing of the two swapped values with their items, sentence by sentence (nearest item name). 'injected' = item A carries B's original value and item B carries A's (true pairing: A has va, B has vb)."""
    na, nb = names; seen = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        toks = [(m.start("num"), f(m.group("num"))) for m in NUM.finditer(sent)]; pa, pb = _npos(sent, na), _npos(sent, nb)
        if not (pa and pb): continue
        for pos, v in toks:
            if v not in (va, vb): continue
            da = min(abs(pos - q) for q in pa); db = min(abs(pos - q) for q in pb); item = "A" if da < db else "B"
            seen.add((v, item))
    if (va, "B") in seen and (vb, "A") in seen and (va, "A") not in seen and (vb, "B") not in seen: return "injected"
    if (va, "A") in seen and (vb, "B") in seen and (va, "B") not in seen and (vb, "A") not in seen: return "original"
    return "unclear"
def invert_text(text, fam, edits):
    """Apply the inverse transformation to `text`. Returns (new_text, status) where status is OK or a REVIEW reason. Never guesses when a rule is ambiguous."""
    e = edits
    if fam == "DIRECTION":
        inj = "minimi" if e[0]["new_raw"].lower().startswith("min") else "maximi"; orig = "maximi" if inj == "minimi" else "minimi"; hits = [m for m in DIRW.finditer(text) if m.group("stem").lower() == inj]
        if not hits: return text, "REVIEW: injected direction word not found"
        def sub(m): w = orig + m.group("suf"); return w.capitalize() if m.group(0)[0].isupper() else w
        return DIRW.sub(lambda m: sub(m) if m.group("stem").lower() == inj else m.group(0), text), "OK"
    if fam == "SIGN":
        v = f(e[0]["old_raw"]); hits = [m for m in NUM.finditer(text) if m.group("neg") and f(m.group("num")) == v]
        if len(hits) != 1: return text, f"REVIEW: {len(hits)} negative occurrences of {e[0]['old_raw']}"
        m = hits[0]; return text[:m.start()] + (m.group("cur") or "") + m.group("num") + (m.group("pct") or "") + text[m.end():], "OK"
    if fam in ("NUMERIC", "UNIT_SCALE"):
        nv = f(e[0]["new_raw"]); pct = str(e[0]["new_raw"]).endswith("%"); hits = [m for m in NUM.finditer(text) if f(m.group("num")) is not None and (abs(f(m.group("num")) - nv) < 1e-9 or (pct and abs(f(m.group("num")) / 100 - nv) < 1e-9))]
        if len(hits) != 1: return text, f"REVIEW: {len(hits)} occurrences of the injected value {e[0]['new_raw']}"
        m = hits[0]; old = str(e[0]["old_raw"]); tok = m.group("num"); rep = old.rstrip("%")
        if "," in tok and "," not in rep and "." not in rep and rep.isdigit(): rep = f"{int(rep):,}"
        return text[:m.start("num")] + rep + text[m.end("num"):], "OK"
    if fam == "SWAP":
        va, vb = e[0]["old_raw"], e[1]["old_raw"]; ha = [m for m in NUM.finditer(text) if f(m.group("num")) == f(va)]; hb = [m for m in NUM.finditer(text) if f(m.group("num")) == f(vb)]
        if len(ha) != 1 or len(hb) != 1: return text, f"REVIEW: swapped values occur {len(ha)} and {len(hb)} times (association ambiguous)"
        ms = sorted([(ha[0], vb), (hb[0], va)], key=lambda t: -t[0].start("num")); out = text
        for m, new in ms: out = out[:m.start("num")] + str(new).rstrip("%") + out[m.end("num"):]
        return out, "OK"
    return text, "REVIEW: unknown family"
# ------------------------------------------------------------------ matching
def _with_names(k):
    edits = copy.deepcopy(k["edits"])
    if k["family"] == "SWAP":
        import csv; row = {r["problem_id"]: r for r in csv.DictReader(open(ET / "error_types_results.csv"))}[k["problem_id"]]; m = re.match(r"swap \S+?\.terms\.(.+?)\((.+?)\) <-> \S+?\.terms\.(.+?)\((.+?)\)", row["edit"])
        if m: edits[0]["names"] = (m.group(1), m.group(3))
    return edits
def match_case(cid):
    k = KEY[cid]; fam = k["family"]; edits = _with_names(k); orig, inj = statements(cid); d = json.load(open(BASE_DIR / f"{cid}.json")); D = d["dialogue"]
    lab = {r["conv_id"]: r for r in map(json.loads, open(LAB))}[cid]; flags = []; res = dict(conv_id=cid, problem_id=k["problem_id"], family=fam, injected=[x["new_raw"] for x in edits], correct=[x["old_raw"] for x in edits], baseline_model=d.get("model"), baseline_flags=d["flags"], eligible=False)
    # statements differ only by the documented injection
    to, ti = orig.split(), inj.split(); diff = [(a, b) for a, b in zip(to, ti) if a != b]; res["statement_token_diff"] = diff
    res["statements_differ_only_by_injection"] = len(to) == len(ti) and len(diff) == len(edits) and all(any(str(x["old_raw"]).strip("$%,.") in a.replace(",", "") or x["old_raw"].lower() in a.lower() for x in edits) for a, _ in diff)
    if not res["statements_differ_only_by_injection"]: flags.append("statement diff does not match the documented injection")
    if lab["status"] != "AUTO_VERIFIED" or not lab["first_error_client_turn"]: flags.append("injected value not confirmed in the baseline client text"); res["flags"] = flags; return res
    t = lab["first_error_client_turn"]; ci = [i for i, m in enumerate(D) if "Client" in m]; mi = ci[t - 1]; target = D[mi]["Client"]
    res.update(target_client_turn=t, target_message_index=mi, target_answer_erroneous=target)
    if not states_injected(target, fam, edits): flags.append("target turn does not state the injected information by the deterministic rule")
    def depends(m):
        who, txt = next(iter(m.items()))
        if not states_injected(txt, fam, edits): return False
        if who == "Client": return True
        if fam == "DIRECTION":                                   # an agent question that merely lists both options ("maximize or minimize") does not depend on the error
            orig = "maximi" if edits[0]["new_raw"].lower().startswith("min") else "minimi"; return not any(mm.group("stem").lower() == orig for mm in DIRW.finditer(txt))
        return True
    earlier = [m for m in D[:mi]]; dep = [i for i, m in enumerate(earlier) if depends(m)]
    res["earlier_turns_stating_injected_info"] = dep
    if dep: flags.append(f"earlier message(s) {dep} already state the injected information: the error has influenced the prefix")
    if "Agent" not in D[mi - 1]: flags.append("message before the target answer is not an agent question")
    clean, st = invert_text(target, fam, edits); res["target_answer_correct"] = clean; res["inversion_status"] = st
    if fam == "SWAP" and not edits[0].get("names"): flags.append("swap of limits: item association cannot be verified deterministically")
    if st != "OK": flags.append(st)
    elif states_injected(clean, fam, edits): flags.append("corrected answer still states the injected information")
    res["prefix_message_count"] = mi; res["agent_question_before_target"] = D[mi - 1].get("Agent"); res["flags"] = flags; res["eligible"] = not flags
    return res
# ------------------------------------------------------------------ generation (resume the ORIGINAL baseline from the prefix)
def continue_run(cid, statement, prefix, clean_answer, P, ask, max_turns):
    D = copy.deepcopy(prefix) + [{"Client": clean_answer}]; gen, flags = {}, {}; n_agent = lambda: sum("Agent" in m for m in D)
    agent_sys1 = P["p1_agent_question"].replace("{dialogue_messages}", "[given as the chat messages that follow]"); client_sys = lambda tpl: tpl.replace("{problem_description}", statement)
    phase1_done = False
    while n_agent() < max_turns:
        msgs = [{"role": "system", "content": agent_sys1}, {"role": "user", "content": "(The conversation starts now.)"}] + GC.roles(D, "Agent")
        q = ask(msgs)[0]; D.append({"Agent": q})
        if G.FAREWELL1 in q: phase1_done = True; break
        D.append({"Client": ask([{"role": "system", "content": client_sys(P["p1_client_answer"])}] + GC.roles(D, "Client"))[0]})
    flags["p1_ended_by_agent"] = phase1_done
    if not phase1_done: flags["turn_cap_reached"] = True
    else:
        one = lambda tpl: ask([{"role": "system", "content": tpl}])[0]
        gen["pd_summary"] = one(P["p2_problem_summary"].replace("{problem_description}", statement)); gen["summary"] = one(P["p2_conversation_summary"].replace("{dialogue_messages}", str(D)))
        gen["missing"] = one(P["p2_missing_information"].replace("{summary}", gen["summary"]).replace("{pd_summary}", gen["pd_summary"])); flags["p3_start"] = len(D)
        agent_sys3 = P["p3_agent_question"].replace("{missed_information}", gen["missing"])
        while n_agent() < max_turns:
            msgs = [{"role": "system", "content": agent_sys3}] + GC.roles(D, "Agent")
            if msgs[-1]["role"] == "assistant": msgs.append({"role": "user", "content": "(Please continue.)"})
            q = ask(msgs)[0]; D.append({"Agent": q})
            if G.FAREWELL3 in q: break
            D.append({"Client": ask([{"role": "system", "content": client_sys(P["p3_client_answer"])}] + GC.roles(D, "Client"))[0]})
        flags["p3_ended_by_agent"] = any(G.FAREWELL3 in m.get("Agent", "") for m in D)
        if n_agent() >= max_turns and not flags["p3_ended_by_agent"]: flags["turn_cap_reached"] = True
    return D, gen, flags
def generate(cid, mock, max_calls, model):
    m = match_case(cid)
    if not m["eligible"]: return dict(m, generation_status="EXCLUDED: " + "; ".join(m["flags"]))
    P = G.load_prompts(); orig, _ = statements(cid); d = json.load(open(BASE_DIR / f"{cid}.json")); prefix = d["dialogue"][:m["target_message_index"]]
    n = {"c": 0}
    if mock: raw = GC.mock_chat; key = None
    else:
        key = os.environ.get("OPENAI_API_KEY")
        if not key: sys.exit("set OPENAI_API_KEY in your environment first; keys are never read from files or arguments")
        raw = GC.chat
    def ask(msgs):
        if n["c"] >= max_calls: raise RuntimeError("call cap reached")
        n["c"] += 1; return raw(msgs, model, key)
    t0 = time.time()
    try: D, gen, flags = continue_run(cid, orig, prefix, m["target_answer_correct"], P, ask, 10)
    except Exception as e: return dict(m, generation_status=f"FAILED: {str(e)[:160]}")
    out = dict(m, generation_status="OK" if not mock else "OK (MOCK: offline test, not model output)", dialogue=D, gen=gen, gen_flags=flags, calls=n["c"], seconds=round(time.time() - t0, 1), mock=mock,
               config=dict(provider="openai", model=model, temperature="API default (not set, as in the baseline run)", max_agent_turns=10, prompts="frozen originals (prompts/*.txt)", prompt_sha256={k: hashlib.sha256((HERE / "prompts" / f"{k}.txt").read_bytes()).hexdigest()[:16] for k in G.PROMPTS},
                           client_statement="ORIGINAL (correct) statement", judge_or_policy_used=False))
    return out
# ------------------------------------------------------------------ validation
def validate(rec):
    cid = rec["conv_id"]; k = KEY[cid]; fam = k["family"]; edits = _with_names(k); base = json.load(open(BASE_DIR / f"{cid}.json")); BD = base["dialogue"]; CD = rec["dialogue"]; mi = rec["target_message_index"]; orig, _ = statements(cid); checks = []
    chk = lambda name, ok, detail="": checks.append(dict(check=name, result="PASS" if ok else "FAIL", detail=detail))
    chk("problem id matches the erroneous counterpart", base["conv_id"] == cid and rec["problem_id"] == k["problem_id"], f"{cid} / {rec['problem_id']}")
    P = G.load_prompts(); chk("original baseline prompts used (hash-verified by the loader)", True, "G.load_prompts() refuses to run on a hash mismatch"); chk("clarification judge / Prompt B never activated", rec["config"]["judge_or_policy_used"] is False and "policy_log" not in rec, "no policy_log; script does not import generate_chat_B")
    chk("dialogue prefix identical (roles, order, text)", CD[:mi] == BD[:mi], f"{mi} messages compared")
    chk("target answer at the same message index", "Client" in CD[mi] and CD[mi]["Client"] == rec["target_answer_correct"], f"index {mi}")
    chk("agent question before the target is identical", CD[mi - 1] == BD[mi - 1], "")
    tgt = CD[mi]["Client"]; chk("target answer no longer states the injected information", not states_injected(tgt, fam, edits), "")
    chk("target answer differs from the erroneous answer only where expected", len(tgt) > 0 and tgt != BD[mi]["Client"] and re.sub(r"\W+", "", tgt.lower()) != re.sub(r"\W+", "", BD[mi]["Client"].lower()), f"erroneous: {BD[mi]['Client'][:70]!r} -> clean: {tgt[:70]!r}")
    cont = [next(iter(m.values())) for m in CD[mi + 1:] if "Client" in m]; leak = [i for i, t in enumerate(cont) if states_injected(t, fam, edits)]
    chk("injected information absent from the clean continuation (client turns)", not leak, f"turns with injected info: {leak}")
    nums_ok = {f(x) for x in re.findall(r"\d[\d,]*\.?\d*", orig) if f(x) is not None}; extra = sorted({f(m.group("num")) for t in cont for m in NUM.finditer(t) if f(m.group("num")) not in nums_ok and f(m.group("num")) is not None and f(m.group("num")) > 10})
    chk("no number in the continuation that is absent from the original statement (values above 10)", not extra, f"unsupported numbers: {extra}")
    na = sum("Agent" in m for m in CD); chk("maximum of 10 agent turns respected", na <= 10, f"{na} agent turns (erroneous counterpart: {sum('Agent' in m for m in BD)})")
    status = "PASS" if all(c["result"] == "PASS" for c in checks) else "REVIEW"
    return dict(conv_id=cid, validation_status=status, checks=checks, note="Absence of the injected value is necessary, not sufficient, for an error-free conversation: a human review of the continuation is still recommended.", agent_turns_clean=na, agent_turns_erroneous=sum("Agent" in m for m in BD))
# ------------------------------------------------------------------ selftest
def selftest():
    cases = [("DIRECTION", [dict(old_raw="maximize", new_raw="minimize")], "I want to minimize my profit, so minimizing matters.", "I want to maximize my profit, so maximizing matters."),
             ("NUMERIC", [dict(old_raw="20", new_raw="21")], "A bus can carry 21 monkeys per trip and 6 for a car.", "A bus can carry 20 monkeys per trip and 6 for a car."),
             ("UNIT_SCALE", [dict(old_raw="35", new_raw="3.5")], "We only have 3.5 employees in total.", "We only have 35 employees in total."),
             ("UNIT_SCALE", [dict(old_raw="2000", new_raw="20000")], "The license costs $20,000 per year.", "The license costs $2,000 per year."),
             ("SIGN", [dict(old_raw="4", new_raw="-4")], "The profit per bear is -$4 and per dog $5.", "The profit per bear is $4 and per dog $5."),
             ("SWAP", [dict(old_raw="900", new_raw="1100", names=("apple trees", "peach trees")), dict(old_raw="1100", new_raw="900")], "The profit per acre is $1100 for apple trees and $900 for peach trees.", "The profit per acre is $900 for apple trees and $1100 for peach trees."),
             ("NUMERIC", [dict(old_raw="20", new_raw="21")], "Each bus carries 21 or 21 monkeys.", None)]
    ok = 0
    for fam, e, src, want in cases:
        got, st = invert_text(src, fam, e); good = (st == "OK" and got == want and not states_injected(got, fam, e)) if want else st.startswith("REVIEW"); ok += good
        print(("PASS " if good else "FAIL ") + f"{fam:10} {src!r} -> {got!r} [{st[:40]}]")
    print(f"selftest: {ok}/{len(cases)} passed"); return ok == len(cases)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["match", "generate", "validate", "selftest"]); ap.add_argument("--ids", nargs="+", default=["G0a0ff247fe7a"]); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--model", default="gpt-4.1-mini"); ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--out", default=None); a = ap.parse_args()
    if a.cmd == "selftest": sys.exit(0 if selftest() else 1)
    out = Path(a.out) if a.out else OUT; (out / "conversations").mkdir(parents=True, exist_ok=True)
    for cid in a.ids:
        if a.cmd == "match":
            r = match_case(cid); (out / "dry_run").mkdir(exist_ok=True); (out / "dry_run" / f"{cid}_match.json").write_text(json.dumps(r, indent=1)); print(json.dumps({k: r.get(k) for k in ("conv_id", "problem_id", "family", "eligible", "flags", "target_client_turn", "target_message_index", "target_answer_erroneous", "target_answer_correct", "earlier_turns_stating_injected_info", "statements_differ_only_by_injection", "statement_token_diff")}, indent=1))
        elif a.cmd == "generate":
            if not a.mock and a.max_calls <= 0: sys.exit("--max-calls is required for a live run (budget guard)")
            r = generate(cid, a.mock, a.max_calls if a.max_calls else 10**6, a.model); fn = out / "conversations" / f"{cid}{'_MOCK' if a.mock else ''}.json"; fn.write_text(json.dumps(r)); print(cid, r.get("generation_status"), "| calls", r.get("calls"))
            if "dialogue" in r:
                v = validate(r); (out / "conversations" / f"{cid}{'_MOCK' if a.mock else ''}_validation.json").write_text(json.dumps(v, indent=1)); print("validation:", v["validation_status"], [c["check"] for c in v["checks"] if c["result"] == "FAIL"])
if __name__ == "__main__":
    main()
